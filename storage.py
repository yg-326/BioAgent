"""Persistent file references on a shared Compose volume; no file contents in prompts."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
from pathlib import Path, PurePosixPath
from threading import Event
from uuid import uuid4

from langchain_core.documents import Document

from resources import ArtifactReference, DataDefinition, InvalidResource


class _WriteCancelled(InvalidResource):
    """Internal signal: the writing thread must remove its unregistered files."""


def resolve_storage_path(path: Path) -> Path:
    """Canonicalize Windows DOS/UNC spelling after resolving filesystem links.

    During concurrent creation, pathlib can return an extended-length prefix
    for the child and a plain path for its root. These identify the same path
    but PureWindowsPath treats their drives as different. Device namespaces
    other than ordinary DOS/UNC paths are deliberately left unchanged.
    """
    resolved = path.resolve()
    if os.name == "nt":
        text = str(resolved)
        if text[:8].lower() == "\\\\?\\unc\\":
            return Path("\\\\" + text[8:])
        if text.startswith("\\\\?\\") and len(text) >= 7 and text[4].isascii() and text[4].isalpha() and text[5:7] == ":\\":
            return Path(text[4:])
    return resolved


class LocalStorage:
    def __init__(self, root: str | Path, *, max_file_bytes: int | None = 256 * 1024 * 1024):
        self.root = resolve_storage_path(Path(root))
        if max_file_bytes is not None and max_file_bytes < 1:
            raise ValueError("max_file_bytes must be positive")
        self.max_file_bytes = max_file_bytes
        self._pending_cleanup: set[asyncio.Task] = set()

    @staticmethod
    def namespace(owner_id: str):
        return hashlib.sha256(owner_id.encode("utf-8")).hexdigest()

    def path(self, artifact: ArtifactReference, *, owner_id: str):
        key = PurePosixPath(artifact.key)
        if key.is_absolute() or ".." in key.parts or "\\" in artifact.key:
            raise InvalidResource("Invalid artifact key")
        if len(key.parts) < 2 or key.parts[0] != self.namespace(owner_id):
            raise InvalidResource("Artifact belongs to a different owner")
        target = resolve_storage_path(self.root / Path(*key.parts))
        if not target.is_relative_to(self.root):
            raise InvalidResource("Artifact escapes the configured storage root")
        return target

    def _store(self, owner_id: str, filename: str, source: Path | bytes, cancelled: Event | None = None,
               *, cache_key: str | None = None):
        # Windows and POSIX filenames may both arrive through an API.
        filename = filename.replace("\\", "/").rsplit("/", 1)[-1]
        if filename in ("", ".", ".."):
            raise InvalidResource("Invalid filename")
        size = source.stat().st_size if isinstance(source, Path) else len(source)
        if self.max_file_bytes is not None and size > self.max_file_bytes:
            raise InvalidResource("File exceeds the configured storage limit")
        if cache_key is not None and (len(cache_key) != 64
                or any(c not in "0123456789abcdef" for c in cache_key)):
            raise InvalidResource("Cached writes require bytes and a server-generated digest key")
        folder = "report-" + cache_key if cache_key is not None else uuid4().hex
        key = f"{self.namespace(owner_id)}/{folder}/{filename}"
        temporary_ref = ArtifactReference(key=key, filename=filename, size_bytes=size, sha256="0" * 64)
        destination = self.path(temporary_ref, owner_id=owner_id)
        if cache_key is not None and destination.exists():
            if isinstance(source, bytes):
                expected = hashlib.sha256(source).hexdigest()
            else:
                with source.open('rb') as stream:
                    expected = hashlib.file_digest(stream, 'sha256').hexdigest()
            with destination.open("rb") as stream:
                actual = hashlib.file_digest(stream, "sha256").hexdigest()
            if destination.stat().st_size != size or actual != expected:
                raise InvalidResource("Cached report checksum changed")
            return temporary_ref.model_copy(update={"sha256": expected})
        destination.parent.mkdir(parents=True, exist_ok=cache_key is not None)
        suffix = ".partial-" + uuid4().hex if cache_key is not None else ".partial"
        temporary = destination.with_name(destination.name + suffix)
        digest, actual_size = hashlib.sha256(), 0

        def check_cancelled():
            if cancelled is not None and cancelled.is_set():
                raise _WriteCancelled("File registration was cancelled")

        try:
            check_cancelled()
            with temporary.open("xb") as output:
                if isinstance(source, bytes):
                    chunks = [source]
                    for chunk in chunks:
                        output.write(chunk)
                        digest.update(chunk)
                        actual_size += len(chunk)
                        check_cancelled()
                else:
                    with source.open("rb") as input_file:
                        while chunk := input_file.read(1024 * 1024):
                            check_cancelled()
                            actual_size += len(chunk)
                            if self.max_file_bytes is not None and actual_size > self.max_file_bytes:
                                raise InvalidResource("File grew beyond the configured storage limit")
                            output.write(chunk)
                            digest.update(chunk)
                output.flush()
                os.fsync(output.fileno())
            check_cancelled()
            if cache_key is None:
                os.replace(temporary, destination)
            else:
                # Publish once, without replacing a file already open by another
                # downloader. The temporary and destination share one filesystem.
                try:
                    os.link(temporary, destination)
                except FileExistsError:
                    with destination.open("rb") as stream:
                        existing = hashlib.file_digest(stream, "sha256").hexdigest()
                    if existing != digest.hexdigest():
                        raise InvalidResource("Cached report checksum changed") from None
                finally:
                    temporary.unlink(missing_ok=True)
            check_cancelled()
        except BaseException as primary:
            from execution_evidence import record_cleanup_failure
            for path in (temporary, destination) if cache_key is None else (temporary,):
                try:
                    path.unlink(missing_ok=True)
                except Exception as error:
                    record_cleanup_failure(primary, error, source='partial file cleanup')
            try:
                destination.parent.rmdir()
            except OSError as error:
                # A shared immutable cache directory can legitimately be nonempty.
                import errno
                if cache_key is None or error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                    record_cleanup_failure(primary, error, source='partial directory cleanup')
            raise
        return ArtifactReference(
            key=key, filename=filename, size_bytes=actual_size, sha256=digest.hexdigest()
        )

    async def _save(self, owner_id: str, filename: str, source: Path | bytes, *, cache_key=None):
        cancelled = Event()
        options = {"cache_key": cache_key} if cache_key is not None else {}
        write = asyncio.create_task(asyncio.to_thread(self._store, owner_id, filename, source, cancelled, **options))
        try:
            return await asyncio.shield(write)
        except asyncio.CancelledError as primary:
            cancelled.set()

            async def finish(primary=primary):
                try:
                    artifact = await write
                except Exception as error:
                    from execution_evidence import record_cleanup_failure
                    record_cleanup_failure(primary, error, source='cancelled file write')
                    return  # _store removes partial/new files when a write fails.
                # Cancellation can arrive after the thread returned but before delivery.
                # No caller received this reference, so it cannot have reached the DB.
                if cache_key is None:
                    await self.discard_unregistered(artifact, owner_id=owner_id)

            cleanup = asyncio.create_task(finish())
            self._pending_cleanup.add(cleanup)

            def finished(done, primary=primary):
                self._pending_cleanup.discard(done)
                if not done.cancelled() and (error := done.exception()) is not None:
                    from execution_evidence import record_cleanup_failure
                    record_cleanup_failure(primary, error, source='cancelled file write cleanup')

            cleanup.add_done_callback(finished)
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                pass  # Keep a strong reference; repeated cancellation cannot cancel cleanup.
            raise

    async def wait_for_pending_writes(self):
        """Drain cancelled writes during storage-owner/Worker shutdown."""
        while self._pending_cleanup:
            await asyncio.gather(*(asyncio.shield(task) for task in tuple(self._pending_cleanup)))

    async def save_file(self, owner_id: str, path: str | Path, *, filename: str | None = None, cache_key=None):
        source = Path(path)
        if not source.is_file():
            raise InvalidResource("The source file does not exist")
        return await self._save(owner_id, filename or source.name, source, cache_key=cache_key)

    async def save_bytes(self, owner_id: str, filename: str, content: bytes):
        return await self._save(owner_id, filename, content)

    async def save_cached_report(self, owner_id: str, filename: str, content: bytes, *, cache_key: str):
        """Immutable report reuse across API processes; cancellation cannot remove another reader's file."""
        return await self._save(owner_id, filename, content, cache_key=cache_key)

    async def verify(self, artifact: ArtifactReference, *, owner_id: str):
        path = self.path(artifact, owner_id=owner_id)

        def check():
            if not path.is_file() or path.stat().st_size != artifact.size_bytes:
                raise InvalidResource("Artifact is missing or its size changed")
            with path.open("rb") as input_file:
                digest = hashlib.file_digest(input_file, "sha256").hexdigest()
            if digest != artifact.sha256:
                raise InvalidResource("Artifact checksum changed")
            return path

        return await asyncio.to_thread(check)

    async def discard_unregistered(self, artifact: ArtifactReference, *, owner_id: str):
        """Compensate a failed DB insert; registered/history files are never deleted by CRUD."""
        path = self.path(artifact, owner_id=owner_id)

        def discard():
            path.unlink(missing_ok=True)
            if path.parent.exists():
                path.parent.rmdir()

        await asyncio.to_thread(discard)

    async def preview(self, definition: DataDefinition, *, owner_id: str, max_chars: int = 2000):
        if not 1 <= max_chars <= 10000:
            raise ValueError("Preview size must be between 1 and 10000 characters")
        path = await self.verify(definition.artifact, owner_id=owner_id)
        if definition.format in {"pdf", "json"}:
            from document_loading import preview_document

            result = await asyncio.to_thread(preview_document, path, definition.format, max_chars=max_chars)
            return {**result, "filename": definition.artifact.filename, "size_bytes": definition.artifact.size_bytes}
        if definition.format not in {"txt", "md", "csv", "tsv", "json", "fasta", "fa", "r", "py"}:
            return {
                "filename": definition.artifact.filename,
                "size_bytes": definition.artifact.size_bytes,
                "format": definition.format,
                "preview": None,
            }

        def read():
            with path.open(encoding=definition.encoding, errors="replace") as input_file:
                text = input_file.read(max_chars + 1)
            return {
                "preview": text[:max_chars],
                "truncated": len(text) > max_chars,
                "filename": definition.artifact.filename,
                "size_bytes": definition.artifact.size_bytes,
            }

        return await asyncio.to_thread(read)

    async def load_documents(self, definition: DataDefinition, *, owner_id: str) -> list[Document]:
        if definition.purpose not in {"knowledge", "both"}:
            raise InvalidResource("Analysis files are not implicitly converted to knowledge documents")
        path = await self.verify(definition.artifact, owner_id=owner_id)
        from document_loading import KNOWLEDGE_FORMATS

        if definition.format not in KNOWLEDGE_FORMATS:
            raise InvalidResource("知识解析支持 TXT、Markdown、CSV、TSV、JSON 和 PDF。")

        def load():
            if definition.format == "pdf":
                from document_loading import load_pdf

                documents = load_pdf(path)
            elif definition.format == "json":
                from document_loading import load_json

                documents = load_json(path)
            elif definition.format in {"csv", "tsv"}:
                from langchain_community.document_loaders import CSVLoader

                loader = CSVLoader(
                    str(path),
                    encoding=definition.encoding,
                    csv_args={"delimiter": "\t" if definition.format == "tsv" else ","},
                )
                documents = loader.load()
            else:
                from langchain_community.document_loaders import TextLoader

                loader = TextLoader(str(path), encoding=definition.encoding)
                documents = loader.load()
            for document in documents:
                document.metadata.update(
                    artifact_key=definition.artifact.key, filename=definition.artifact.filename
                )
            return documents

        return await asyncio.to_thread(load)
