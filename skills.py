"""Agent Skills import/activation using the existing resource CRUD and LocalStorage.

Never imports Python or executes uploaded scripts. Bodies activate explicitly;
references are read on demand. A Skill declaration does not grant tool permissions.
"""

from __future__ import annotations

import asyncio
import io
import re
import stat
import zipfile
import json
from pathlib import Path, PurePosixPath

import yaml
from langchain_core.documents import Document
from pydantic import ValidationError

from agent_types import PlanDraft
from parameter_contracts import ContractIssue, ContractViolation, actual_type
from resources import ConcurrentUpdate, InvalidResource, ResourceKind, SkillDefinition
from skill_types import SkillActivation, SkillPackage
from tool_adapter import schema_validator

MAX_PACKAGE_BYTES = 64 * 1024 * 1024
MAX_FILE_BYTES = 16 * 1024 * 1024
MAX_FILES = 1000


def operation_reference_error(error):
    """Only locally identified model references enter control correction."""
    issues = getattr(error, 'issues', ())
    return bool(issues) and all(isinstance(issue, dict) and issue.get('code') in {
        'invalid_operation_skill', 'invalid_skill_reference'} for issue in issues)


def package_files(content: bytes) -> dict[str, bytes]:
    if len(content) > MAX_PACKAGE_BYTES:
        raise InvalidResource("Skill archive exceeds its byte budget")
    files, seen, total = {}, set(), 0
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            entries = archive.infolist()
            if len(entries) > MAX_FILES:
                raise InvalidResource("Skill contains too many files")
            for entry in entries:
                path = PurePosixPath(entry.filename)
                if (path.is_absolute() or ".." in path.parts or "\\" in entry.filename
                        or not path.parts or ":" in entry.filename or "\x00" in entry.filename
                        or stat.S_ISLNK(entry.external_attr >> 16)):
                    raise InvalidResource("Skill archive contains an unsafe path or symlink")
                if entry.is_dir():
                    continue
                name = path.as_posix()
                if name.casefold() in seen:
                    raise InvalidResource("Skill archive has duplicate file paths")
                seen.add(name.casefold())
                if entry.file_size > MAX_FILE_BYTES:
                    raise InvalidResource("Skill file exceeds its byte budget")
                data = archive.read(entry)
                total += len(data)
                if total > MAX_PACKAGE_BYTES:
                    raise InvalidResource("Uncompressed Skill exceeds its byte budget")
                files[name] = data
    except (zipfile.BadZipFile, RuntimeError, UnicodeError) as error:
        raise InvalidResource("Skill package is not a readable ZIP") from error
    if "SKILL.md" not in files:
        roots = {PurePosixPath(name).parts[0] for name in files}
        if len(roots) == 1 and f"{next(iter(roots))}/SKILL.md" in files:
            root = next(iter(roots)) + "/"
            files = {name[len(root):]: data for name, data in files.items()}
        else:
            raise InvalidResource("Skill package requires SKILL.md")
    return files


async def approved_skill_files(repository, storage, context, references):
    """Resolve assets from the exact Skill packages approved for this step."""
    from capability_contracts import ResourceRef

    result = {}
    for ref in references:
        record = await repository.get(context, ref.id, revision=ref.revision)
        if record.kind != ResourceKind.SKILL or ResourceRef.from_record(record) != ref:
            raise InvalidResource('Skill package differs from SQL approval')
        path = await storage.verify(record.definition.artifact, owner_id=record.owner_id)
        files = await asyncio.to_thread(lambda: package_files(path.read_bytes()))
        attachments = {name: data for name, data in files.items() if name.startswith(('references/', 'assets/', 'scripts/'))}
        if attachments:
            result[record.definition.name] = attachments
    return result


def parse_package(content: bytes) -> SkillPackage:
    files = package_files(content)
    try:
        text = files["SKILL.md"].decode("utf-8-sig")
        match = re.match(r"\A---\r?\n(.*?)\r?\n---(?:\r?\n|\Z)(.*)\Z", text, re.S)
        if not match or len(match[1]) > 16000 or len(match[2]) > 60000:
            raise InvalidResource("SKILL.md requires bounded YAML frontmatter and an instruction body")
        front = yaml.safe_load(match[1])
        if not isinstance(front, dict):
            raise InvalidResource("Skill frontmatter must be a mapping")
        name, description = front.get("name"), front.get("description")
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", name) or len(name) > 64:
            raise InvalidResource("Skill name must use lowercase letters/digits and single hyphens")
        if not isinstance(description, str) or not 1 <= len(description.strip()) <= 1024:
            raise InvalidResource("Skill description must contain 1–1024 characters")
        extension = front.get("bioagent", {})
        if not isinstance(extension, dict) or extension.keys() - {
            "tool_refs", "environment_ids", "parameter_schema", "plan_template"
        }:
            raise InvalidResource("Unknown or malformed bioagent Skill extension")
        metadata = front.get("metadata", {})
        if not isinstance(metadata, dict) or any(type(k) is not str or type(v) is not str for k, v in metadata.items()):
            raise InvalidResource("Skill metadata must map strings to strings")
        declared = front.get("allowed-tools", "")
        if not isinstance(declared, str):
            raise InvalidResource("allowed-tools must be a space-delimited string")
        schema = extension.get("parameter_schema")
        if schema is not None:
            schema_validator(schema)
        plan = extension.get("plan_template")
        template = None
        if plan is not None:
            try:
                template = PlanDraft.model_validate(plan)
            except ValidationError as error:
                issues = tuple(ContractIssue(stage="skill.import", component="SkillPackage",
                    field_path=("bioagent", "plan_template", *item["loc"]), error_code=item["type"],
                    expected={"schema": "PlanDraft"}, actual_type="missing" if item["type"] == "missing" else actual_type(item.get("input")),
                    operation_state="not_started", side_effects_possible=False)
                    for item in error.errors(include_url=False))
                raise ContractViolation(issues) from error
        return SkillPackage(
            name=name, description=description, instructions=match[2].strip(), metadata=metadata,
            compatibility=front.get("compatibility", ""), declared_tools=tuple(declared.split()),
            tool_refs=extension.get("tool_refs", ()), environment_ids=extension.get("environment_ids", ()),
            parameter_schema=schema, plan_template=template,
            files=tuple(sorted(files)),
        )
    except (UnicodeError, yaml.YAMLError, ValueError, TypeError) as error:
        raise InvalidResource("Invalid Skill package metadata") from error


def archive_directory(path: Path) -> bytes:
    path = path.resolve(strict=True)
    buffer = io.BytesIO()
    count, total = 0, 0
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for source in sorted(path.rglob("*")):
            if source.is_symlink() or not source.resolve().is_relative_to(path):
                raise InvalidResource("Skill source cannot contain symlinks")
            if not source.is_file():
                continue
            count += 1
            total += source.stat().st_size
            if count > MAX_FILES or total > MAX_PACKAGE_BYTES or source.stat().st_size > MAX_FILE_BYTES:
                raise InvalidResource("Skill source exceeds package limits")
            archive.write(source, source.relative_to(path).as_posix())
    return buffer.getvalue()


class SkillService:
    def __init__(self, agent):
        self.agent = agent

    async def operation_catalog(self, role):
        """Instruction-only system Skills are discoverable without granting tools."""
        result = []
        if not callable(getattr(getattr(self.agent, 'repository', None), 'catalog', None)):
            return result
        for record in await self.agent.repository.catalog(self.agent.context, kind=ResourceKind.SKILL):
            if record.owner_id != '@system' or not record.enabled:
                continue
            package = await self.package(record)
            path = await self.agent.storage.verify(record.definition.artifact, owner_id=record.owner_id)
            files = await asyncio.to_thread(lambda: package_files(path.read_bytes()))
            provenance = json.loads(files.get('UPSTREAM.json', b'{}'))
            if (provenance.get('kind') != 'upstream-operation' or role not in provenance.get('roles', ())
                    or package.tool_refs or package.environment_ids or package.plan_template):
                continue
            result.append((record, package))
        return result

    async def activate_operation(self, task_id, name, role):
        matches = [(r, p) for r, p in await self.operation_catalog(role) if p.name == name]
        if len(matches) != 1:
            raise InvalidResource('Choose a system operation Skill from the supplied role catalog')
        record, _ = matches[0]
        return (await self.activate(task_id, (record.id,), records=[record]))[0]

    async def validate_operation_requests(self, names, references, role, *, catalog=None, active=()):
        """Preflight model references only; authority/IO failures must propagate."""
        catalog = await self.operation_catalog(role) if catalog is None else catalog
        packages = {}
        for record, package in catalog:
            packages.setdefault(package.name, []).append(package)
        requested = set(names) | set(references)
        if any(name in requested and len(values) != 1 for name, values in packages.items()):
            raise ConcurrentUpdate('Operation Skill name is ambiguous in the role catalog')
        missing = requested - packages.keys()
        repository = getattr(self.agent, 'repository', None)
        if callable(getattr(repository, 'get', None)):
            from capability_contracts import ResourceRef
            for record, package in catalog:
                if package.name in requested:
                    head = await repository.get(self.agent.context, record.id)
                    if not head.enabled or ResourceRef.from_record(head) != ResourceRef.from_record(record):
                        raise ConcurrentUpdate('Operation Skill directory identity changed during selection')
        if missing:
            # A previously registered but disabled identity is a lifecycle fact,
            # not a typo that a model may repair by selecting another resource.
            if callable(getattr(repository, 'catalog', None)):
                known = await repository.catalog(self.agent.context, kind=ResourceKind.SKILL, enabled=None)
                if any(r.owner_id == '@system' and not r.enabled and r.definition.name in missing for r in known):
                    raise ConcurrentUpdate('Requested operation Skill was disabled')
        issues, causes = [], []
        for index, name in enumerate(names):
            if name in active:
                continue
            if len(packages.get(name, ())) != 1:
                issues.append(dict(code='invalid_operation_skill', field_path=['skill_requests', index],
                    actual=name, allowed=sorted(packages), reason='Choose one exact role-scoped operation Skill name'))
        for name, path in references.items():
            choices = packages.get(name, ())
            if len(choices) != 1:
                issues.append(dict(code='invalid_operation_skill', field_path=['skill_references', name],
                    actual=name, allowed=sorted(packages), reason='Reference requires an available role-scoped Skill'))
            elif path not in choices[0].files or path == 'SKILL.md':
                issues.append(dict(code='invalid_skill_reference', field_path=['skill_references', name],
                    actual=path, allowed=sorted(p for p in choices[0].files if p != 'SKILL.md'),
                    reason='Read a declared reference or asset from this exact Skill package'))
        if issues:
            for issue in issues:
                cause = InvalidResource(issue['reason'])
                cause.issues = [issue]
                causes.append(cause)
            error = InvalidResource('Operation Skill references invalid')
            error.issues = issues
            error.validation_checks = {'operation_skills': {'status': 'checked'}}
            raise error from ExceptionGroup('Independent operation Skill reference failures', causes)

    async def install_operations(self):
        root = Path(__file__).parent / 'bioagent_knowledge' / 'operating_skills'
        known = {r.definition.name for r in await self.agent.repository.catalog(self.agent.context, kind=ResourceKind.SKILL, enabled=None)
                 if r.owner_id == '@system'}
        for path in sorted(root.glob('*/SKILL.md')):
            if path.parent.name not in known:
                await self.import_package(path.parent, system=True)

    async def import_package(self, path: str | Path, *, system: bool = False):
        source = Path(path)
        content = await asyncio.to_thread(archive_directory, source) if source.is_dir() else await asyncio.to_thread(source.read_bytes)
        return await self.import_bytes(content, system=system)

    async def import_bytes(self, content: bytes, *, system: bool = False):
        if self.agent.storage.max_file_bytes is not None and len(content) > self.agent.storage.max_file_bytes:
            raise InvalidResource("Skill package exceeds the configured file limit")
        package = await asyncio.to_thread(parse_package, content)
        files = package_files(content)
        provenance = json.loads(files.get('UPSTREAM.json', b'{}'))
        if provenance:
            import hashlib
            for entry in provenance.get('files', ()):
                if entry['path'] not in files or hashlib.sha256(files[entry['path']]).hexdigest() != entry['sha256']:
                    raise InvalidResource('Upstream Skill file differs from its pinned provenance')
        owner = self.agent._owner(system)
        artifact = await self.agent.storage.save_bytes(owner, f"{package.name}.zip", content)
        try:
            definition = SkillDefinition(name=package.name, description=package.description,
                version=provenance.get('commit', package.metadata.get("version", "1")),
                source=(provenance['repository']+'@'+provenance['commit']) if system and provenance else "system" if system else "user",
                artifact=artifact, compatibility=package.compatibility, tool_refs=package.tool_refs,
                environment_ids=package.environment_ids)
        except BaseException as primary:
            try:
                await self.agent.storage.discard_unregistered(artifact, owner_id=owner)
            except Exception as error:
                from execution_evidence import record_cleanup_failure
                record_cleanup_failure(primary, error, source='Skill import artifact cleanup')
            raise
        return await self.agent._register(definition, system=system)

    async def package(self, record) -> SkillPackage:
        if not isinstance(record.definition, SkillDefinition):
            raise InvalidResource("Resource is not a Skill")
        await self.agent.storage.verify(record.definition.artifact, owner_id=record.owner_id)
        path = self.agent.storage.path(record.definition.artifact, owner_id=record.owner_id)
        return await asyncio.to_thread(lambda: parse_package(path.read_bytes()))

    async def activate(self, task_id: str, skill_ids: tuple[str, ...], *, records=None,
                       defer_tool_choices=False) -> tuple[SkillActivation, ...]:
        records = await self.agent.task_resources(task_id) if records is None else records
        by_id = {record.id: record for record in records}
        tools = {record.definition.name: record for record in records if record.kind == ResourceKind.TOOL}
        result = []
        for resource_id in dict.fromkeys(skill_ids):
            record = by_id.get(resource_id)
            if record is None or record.kind != ResourceKind.SKILL:
                raise InvalidResource("Skill must be an enabled task-pinned resource")
            package = await self.package(record)
            if not set(package.environment_ids) <= set(self.agent.config.environment_ids):
                raise InvalidResource("Skill requires an unavailable execution environment")
            pinned = {}
            for reference in package.tool_refs:
                alternatives = [item for item in records if item.kind == ResourceKind.TOOL and item.definition.name == reference]
                if len(alternatives) > 1 and reference not in by_id:
                    if defer_tool_choices:
                        continue
                    raise InvalidResource(f"Resolve this Skill's tool conflict with the plan: {reference}")
                tool = by_id.get(reference) or tools.get(reference)
                if tool is None or tool.kind != ResourceKind.TOOL:
                    raise InvalidResource(f"Skill requires an unbound tool: {reference}")
                pinned[tool.id] = tool.revision
            if package.plan_template is not None:
                def resolve(reference):
                    if reference in by_id:
                        return reference
                    matches = [item.id for item in records if item.definition.name == reference]
                    if len(matches) > 1 and defer_tool_choices:
                        # A displayed recommendation only. Runtime still pauses
                        # at the plan gate until this capability is resolved.
                        return sorted(matches)[0]
                    if len(matches) != 1:
                        raise InvalidResource(f"Skill template requires an unambiguous resource: {reference}")
                    return matches[0]
                steps, preceding = [], set()
                for step in package.plan_template.steps:
                    steps.append(step.model_copy(update={"resource_ids": tuple(resolve(ref) for ref in step.resource_ids),
                        "inputs": tuple(ref if ref in preceding else resolve(ref) for ref in step.inputs),
                        "skill_ids": (record.id,)}))
                    preceding.add(step.id)
                package = package.model_copy(update={"plan_template": package.plan_template.model_copy(update={"steps": tuple(steps)})})
            result.append(SkillActivation(resource_id=record.id, revision=record.revision, owner_id=record.owner_id,
                artifact=record.definition.artifact, package=package, tool_revisions=pinned))
        return tuple(result)

    async def read_reference(self, activation: SkillActivation, relative_path: str) -> Document:
        current = await self.agent.repository.get(self.agent.context, activation.resource_id)
        record = await self.agent.repository.get(self.agent.context, activation.resource_id, revision=activation.revision)
        if (not current.enabled or record.kind != ResourceKind.SKILL or not record.enabled
                or record.owner_id != activation.owner_id or record.definition.artifact != activation.artifact):
            raise InvalidResource("Skill activation is stale or inaccessible")
        if relative_path not in activation.package.files or relative_path == 'SKILL.md':
            raise InvalidResource("Requested reference is not a declared Skill reference or asset")
        await self.agent.storage.verify(activation.artifact, owner_id=activation.owner_id)
        path = self.agent.storage.path(activation.artifact, owner_id=activation.owner_id)
        files = await asyncio.to_thread(lambda: package_files(path.read_bytes()))
        try:
            text = files[relative_path].decode("utf-8")
        except UnicodeError as error:
            invalid = InvalidResource("Binary Skill assets must be consumed as artifacts")
            invalid.issues = [dict(code='invalid_skill_reference', field_path=['skill_reference'],
                actual=relative_path, allowed=[], reason=str(invalid))]
            raise invalid from error
        return Document(page_content=text, metadata={"skill_id": activation.resource_id,
            "revision": activation.revision, "relative_path": relative_path})
