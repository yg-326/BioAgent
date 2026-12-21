"""Scoped artifact registration. Originals stay immutable; previews are separate files."""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import mimetypes
from pathlib import Path

from agent_types import RunArtifact
from artifact_quality import CONTENT_ISSUE_PREFIX, inspect_raster, is_raster
from resources import ArtifactReference, InvalidResource
from storage import LocalStorage


class ArtifactManager:
    def __init__(self, storage: LocalStorage):
        self.storage = storage

    async def _inspect(self, artifact: RunArtifact) -> RunArtifact:
        if not is_raster(artifact.original.filename, artifact.media_type):
            return artifact
        checked = await asyncio.to_thread(inspect_raster,
            self.storage.path(artifact.original, owner_id=artifact.owner_id), media_type=artifact.media_type,
            **({"max_pixels": None, "max_bytes": None} if self.storage.max_file_bytes is None else {}))
        notes = artifact.notes + (() if checked.valid else (CONTENT_ISSUE_PREFIX + checked.reason,))
        return artifact.model_copy(update={"width": checked.width, "height": checked.height, "notes": notes})

    async def verify(
        self,
        artifact: RunArtifact,
        *,
        owner_id: str,
        task_id: str,
        run_id: str,
        require_preview: bool = False,
    ):
        if (artifact.owner_id, artifact.task_id, artifact.run_id) != (owner_id, task_id, run_id):
            raise InvalidResource("Artifact belongs to another owner or run")
        await self.storage.verify(artifact.original, owner_id=owner_id)
        if require_preview and artifact.preview is not None:
            await self.storage.verify(artifact.preview, owner_id=owner_id)

    async def save_bytes(
        self,
        content: bytes,
        *,
        owner_id: str,
        task_id: str,
        run_id: str,
        filename: str,
        media_type: str | None = None,
        cache_key=None,
        **metadata,
    ) -> RunArtifact:
        draft = RunArtifact(
            owner_id=owner_id,
            task_id=task_id,
            run_id=run_id,
            original=ArtifactReference(
                key="pending", filename=filename, size_bytes=len(content), sha256="0" * 64
            ),
            media_type=media_type or mimetypes.guess_type(filename)[0] or "application/octet-stream",
            **metadata,
        )
        reference = (await self.storage.save_cached_report(owner_id, filename, content, cache_key=cache_key)
            if cache_key else await self.storage.save_bytes(owner_id, filename, content))
        return await self._inspect(draft.model_copy(update={"original": reference}))

    async def save_file(
        self, path: Path, *, allowed_directory: Path, owner_id: str, task_id: str, run_id: str, cache_key=None, **metadata
    ) -> RunArtifact:
        """Directory is supplied by the trusted executor, never by a model-generated path."""
        root, source = allowed_directory.resolve(), path.resolve()
        if not source.is_relative_to(root) or not source.is_file() or path.is_symlink():
            raise InvalidResource("Produced file is outside the execution directory")
        reference = await self.storage.save_file(owner_id, source, **({'cache_key': cache_key} if cache_key else {}))
        return await self._inspect(RunArtifact(
            owner_id=owner_id,
            task_id=task_id,
            run_id=run_id,
            original=reference,
            media_type=mimetypes.guess_type(source.name)[0] or "application/octet-stream",
            **metadata,
        ))

    async def collect_directory(
        self,
        directory: Path,
        *,
        allowed_root: Path,
        owner_id: str,
        task_id: str,
        run_id: str,
        execution_id: str,
        max_files: int = 100,
    ):
        """Fallback for a new per-execution output directory, not an entire user workspace.

        Call only once execution has stopped writing. Explicit registrations are
        preferred. This does not inspect global matplotlib state or old run folders.
        """
        root, directory = allowed_root.resolve(), directory.resolve()
        if directory == root or not directory.is_relative_to(root) or not directory.is_dir():
            raise InvalidResource("Expected a dedicated execution output directory")
        if self.storage.max_file_bytes is None:
            max_files = None
        if max_files is not None and not 1 <= max_files <= 1000:
            raise ValueError("max_files must be 1..1000")

        def files():
            found = []
            for path in directory.rglob("*"):
                if path.is_symlink() or not path.resolve().is_relative_to(directory):
                    raise InvalidResource("Output directories cannot contain links outside the execution")
                if path.is_file():
                    found.append(path)
                    if max_files is not None and len(found) > max_files:
                        raise InvalidResource("Output file count exceeds the collection limit")
            return sorted(found)

        paths = await asyncio.to_thread(files)
        return tuple(
            [
                await self.save_file(
                    path,
                    allowed_directory=directory,
                    owner_id=owner_id,
                    task_id=task_id,
                    run_id=run_id,
                    execution_id=execution_id,
                )
                for path in paths
            ]
        )

    async def attach_preview(
        self,
        artifact: RunArtifact,
        content: bytes,
        *,
        media_type: str,
        owner_id: str,
        task_id: str,
        run_id: str,
    ) -> RunArtifact:
        await self.verify(artifact, owner_id=owner_id, task_id=task_id, run_id=run_id)
        if media_type not in {"image/png", "image/jpeg", "image/webp"}:
            raise InvalidResource("Preview must be a passive raster image")
        matches = {
            "image/png": content.startswith(b"\x89PNG\r\n\x1a\n"),
            "image/jpeg": content.startswith(b"\xff\xd8\xff"),
            "image/webp": content.startswith(b"RIFF") and content[8:12] == b"WEBP",
        }
        if not matches[media_type]:
            raise InvalidResource("Preview header does not match its declared raster format")
        extension = {"image/png": "png", "image/jpeg": "jpg", "image/webp": "webp"}[media_type]
        preview = await self.storage.save_bytes(owner_id, f"{artifact.id}-preview.{extension}", content)
        checked = await asyncio.to_thread(inspect_raster, self.storage.path(preview, owner_id=owner_id),
                                          media_type=media_type)
        if not checked.valid:
            await self.storage.discard_unregistered(preview, owner_id=owner_id)
            raise InvalidResource("Preview content check failed: " + checked.reason)
        return artifact.model_copy(
            update={"preview": preview, "preview_media_type": media_type, "preview_status": "ready"}
        )

    async def register_mcp_result(
        self, payload: dict, *, owner_id: str, task_id: str, run_id: str, execution_id: str | None = None
    ) -> tuple[RunArtifact, ...]:
        """Store the whole normalized MCP payload, then extract embedded images/resources.

        Resource links remain in the raw result; registration does not fetch remote
        URIs. Structured content, isError and all content blocks remain recoverable.
        Invalid media is recorded on the raw result instead of losing other blocks.
        """
        raw_bytes = await asyncio.to_thread(
            lambda: json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        )
        raw = await self.save_bytes(
            raw_bytes,
            owner_id=owner_id,
            task_id=task_id,
            run_id=run_id,
            execution_id=execution_id,
            filename="mcp-result.json",
            media_type="application/json",
            role="raw",
            source="mcp",
        )
        artifacts, notes = [raw], []
        for index, block in enumerate(payload.get("content") or []):
            if not isinstance(block, dict):
                notes.append(f"Block {index}: unsupported content representation")
                continue
            kind = block.get("type")
            content, mime = None, None
            try:
                if kind == "image":
                    mime = block.get("mimeType", "application/octet-stream")
                    content = await asyncio.to_thread(base64.b64decode, block["data"], validate=True)
                elif kind == "resource" and isinstance(block.get("resource"), dict):
                    resource = block["resource"]
                    mime = resource.get("mimeType", "application/octet-stream")
                    if "blob" in resource:
                        content = await asyncio.to_thread(base64.b64decode, resource["blob"], validate=True)
                    elif "text" in resource:
                        if not isinstance(resource["text"], str):
                            raise ValueError("Embedded text resource must contain a string")
                        content = await asyncio.to_thread(resource["text"].encode, "utf-8")
                if content is not None:
                    extension = mimetypes.guess_extension(mime) or ".bin"
                    artifacts.append(
                        await self.save_bytes(
                            content,
                            owner_id=owner_id,
                            task_id=task_id,
                            run_id=run_id,
                            execution_id=execution_id,
                            filename=f"mcp-{index}{extension}",
                            media_type=mime,
                            source="mcp",
                            related_ids=(raw.id,),
                        )
                    )
            except (KeyError, TypeError, ValueError, binascii.Error, InvalidResource) as error:
                notes.append(f"Block {index}: {type(error).__name__}; original retained in {raw.id}")
        artifacts[0] = raw.model_copy(update={"notes": tuple(notes)})
        return tuple(artifacts)


def artifact_prompt_metadata(artifact: RunArtifact) -> dict:
    """No bytes, base64, local paths or automatic vision inputs enter the model context."""
    return {
        "id": artifact.id,
        "filename": artifact.original.filename,
        "media_type": artifact.media_type,
        "role": artifact.role,
        "source": artifact.source,
        "title": artifact.title,
        "caption": artifact.caption,
        "preview_status": artifact.preview_status,
        "execution_id": artifact.execution_id,
        "related_ids": artifact.related_ids,
        "notes": artifact.notes,
    }
