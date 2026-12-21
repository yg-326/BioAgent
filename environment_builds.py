"""Exact environment material and post-build verification; no independent build planner."""

from __future__ import annotations


from environment_contracts import (
    EnvironmentError,
    EnvironmentLockfile,
    EnvironmentManifest,
    FailureKind,
    Template,
    checked,
    digest,
)


def material_evidence_digest(lock: EnvironmentLockfile) -> str:
    records = [
        (p.key, p.artifact.sha256, p.artifact.metadata_sha256)
        for p in (*lock.packages, *lock.build_requirements)
        if p.artifact
    ]
    records += [
        ("debian:" + p.name, p.artifact.sha256, p.artifact.metadata_sha256) for p in lock.system_packages
    ]
    return digest(sorted(records))


def verify_manifest(lock: EnvironmentLockfile, template: Template, manifest: EnvironmentManifest) -> None:
    lock = checked(EnvironmentLockfile, lock)
    manifest = checked(EnvironmentManifest, manifest)
    template = checked(Template, template) if template is not None else None
    if (
        manifest.lock_digest != lock.digest
        or manifest.template_digest != lock.template_digest
        or manifest.runtimes != lock.runtimes
        or (
            template is not None
            and (manifest.template_digest != template.digest or lock.runtimes != template.runtimes)
        )
    ):
        raise EnvironmentError(
            FailureKind.BINDING, "Manifest changed lock/template/interpreter/kernel identity"
        )
    if manifest.external_commands.keys() != lock.external_commands.keys():
        raise EnvironmentError(FailureKind.BINDING, "External command evidence differs from lock")
    observed = {p.key: p for p in manifest.packages}
    expected = {p.key: p for p in lock.packages}
    if len(observed) != len(manifest.packages) or set(observed) != set(expected):
        raise EnvironmentError(
            FailureKind.BINDING, "Manifest inventory is incomplete, duplicated or has extra packages"
        )
    for key, package in expected.items():
        actual = observed[key]
        artifact_sha = package.artifact.sha256 if package.artifact else None
        if (actual.version, actual.manager, actual.build, actual.artifact_sha256) != (
            package.version,
            package.manager,
            package.build,
            artifact_sha,
        ):
            raise EnvironmentError(FailureKind.BINDING, "Installed package differs from lock: " + key)
    if (
        manifest.system_inventory_digest != lock.expected_system_inventory_digest
        or manifest.source_evidence_digest != material_evidence_digest(lock)
    ):
        raise EnvironmentError(FailureKind.BINDING, "System inventory or material evidence differs from lock")
    if (
        any(p.artifact and p.artifact.kind.endswith("source") for p in lock.packages)
        and not manifest.build_output_digests
    ):
        raise EnvironmentError(FailureKind.METADATA, "Source compilation has no immutable output evidence")
