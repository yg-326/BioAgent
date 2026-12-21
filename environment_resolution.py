"""Mature solver adapters; commands execute only through the controlled preparation port.

The injected port must run in the existing controlled preparation domain and return
the named report from that domain. A report alone never authorizes preparation.
"""

from __future__ import annotations

import json
import re
from typing import Literal, Protocol
from urllib.parse import unquote, urlsplit

from packaging.requirements import Requirement as PythonRequirement
from packaging.specifiers import SpecifierSet
from packaging.utils import parse_wheel_filename
from pydantic import Field, ValidationError

from environment_contracts import (
    Artifact,
    Contract,
    EnvironmentError,
    EnvironmentLockfile,
    EnvironmentSpec,
    Failure,
    FailureKind,
    LockedPackage,
    Template,
    checked,
    digest,
    package_key,
)
from environment_selection import fixed_package_keys, installed_solution, logical_package_name, manager_package_name, verify_solution


class NamedInput(Contract):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")
    text: str


class SolverRequest(Contract):
    strategy: Literal["pip", "micromamba", "pak"]
    template_digest: str
    executable_sha256: str
    argv: tuple[str, ...]
    files: tuple[NamedInput, ...] = ()
    report_name: str
    environment: tuple[tuple[str, str], ...] = ()


class SolverResponse(Contract):
    request_digest: str
    tool_version: str
    metadata_snapshot_digest: str = Field(pattern=r"^[a-f0-9]{64}$")
    report_json: str | None = None
    failure: Failure | None = None


class SolverPort(Protocol):
    async def resolve(self, request: SolverRequest) -> SolverResponse: ...


class DisabledSolverPort:
    async def resolve(self, request: SolverRequest) -> SolverResponse:
        raise EnvironmentError(
            FailureKind.DISABLED, "Draft resolver is disconnected; no command was executed"
        )


def _hard_packages(spec, ecosystem):
    return [r for r in spec.requirements if r.ecosystem == ecosystem and r.strength == "hard"]


def _runtime(template, language):
    value = next((r for r in template.runtimes if r.language == language), None)
    if value is None:
        raise EnvironmentError(FailureKind.UNSUPPORTED, "Template lacks " + language)
    return value


def _channel(spec, name):
    urls = {"pypi": "https://pypi.org/simple", "cran": "https://cloud.r-project.org"}
    if name not in spec.source_policy.allowed_channels:
        raise EnvironmentError(FailureKind.POLICY, "Required source channel is not approved: " + name)
    return urls[name]


def _base_merge(template, packages):
    result = {p.key: p for p in packages}
    if len(result) != len(packages):
        raise EnvironmentError(FailureKind.METADATA, "Solver returned duplicate package identities")
    fixed = fixed_package_keys(template)
    for base in template.base_packages:
        actual = result.get(base.key)
        same = actual is not None and (actual.version, actual.build, actual.manager) == (base.version, base.build, base.manager)
        if actual and not same and base.key in fixed:
            raise EnvironmentError(FailureKind.UNSAT, "Solver would replace a fixed base package: " + base.key)
        if actual is None or same:
            result[base.key] = base
    return tuple(result[key] for key in sorted(result))


def _artifact(url, checksum, channel, official, kind, metadata):
    if not isinstance(checksum, str) or not re.fullmatch(r"[a-f0-9]{64}", checksum):
        raise EnvironmentError(FailureKind.METADATA, "Solver material lacks an exact SHA256")
    return Artifact(
        filename=unquote(urlsplit(url).path.rsplit("/", 1)[-1]),
        url=url,
        sha256=checksum,
        channel=channel,
        official=official,
        kind=kind,
        metadata_sha256=digest(metadata),
    )


class ResolverAdapter:
    def __init__(self, port: SolverPort | None = None):
        self.port = port or DisabledSolverPort()

    def request(self, spec: EnvironmentSpec, template: Template) -> SolverRequest:
        raise NotImplementedError

    def packages(self, report: dict, spec: EnvironmentSpec, template: Template) -> tuple[LockedPackage, ...]:
        raise NotImplementedError

    async def resolve(self, spec: EnvironmentSpec, template: Template) -> EnvironmentLockfile:
        spec, template = checked(EnvironmentSpec, spec), checked(Template, template)
        request = self.request(spec, template)
        response = checked(SolverResponse, await self.port.resolve(request))
        if response.request_digest != request.digest or response.tool_version != template.solver_version:
            raise EnvironmentError(
                FailureKind.BINDING, "Solver response belongs to another request/tool version"
            )
        if response.failure:
            f = response.failure
            raise EnvironmentError(f.kind, f.message, sources=f.sources, retryable=f.retryable)
        if response.report_json is None:
            raise EnvironmentError(FailureKind.METADATA, "Solver returned no report")
        try:
            report = json.loads(response.report_json)
            packages = _base_merge(template, self.packages(report, spec, template))
            lock = EnvironmentLockfile(
                template_digest=template.digest,
                source_policy_digest=spec.source_policy.digest,
                base=template.image,
                runtimes=template.runtimes,
                packages=packages,
                native_solver_digest=digest({"request": request.digest, "report": report}),
                metadata_snapshot_digest=response.metadata_snapshot_digest,
                expected_system_inventory_digest=template.system_inventory_digest,
                complete=True,
            )
        except EnvironmentError:
            raise
        except (KeyError, TypeError, ValueError, ValidationError) as error:
            raise EnvironmentError(
                FailureKind.METADATA, "Incomplete or unsupported solver report: " + str(error)[:200]
            ) from error
        verify_solution(spec, template, lock)
        return lock


class PipResolver(ResolverAdapter):
    async def resolve(self, spec, template):
        existing = installed_solution(spec,template)
        if existing is not None:
            return existing
        return await super().resolve(spec, template)

    def request(self, spec, template):
        runtime = _runtime(template, "python")
        if template.family != "python":
            raise EnvironmentError(
                FailureKind.UNSUPPORTED, "Pip draft supports the Python-owned template only"
            )
        requirements = [
            r.name + (r.constraint.render() if r.strength == "hard" else "")
            for r in spec.requirements
            if r.ecosystem == "python" and (r.strength == "hard" or r.steps)
        ]
        requested = {r.key for r in spec.requirements if r.strength == 'hard' or r.steps}
        requirements += [p.name for p in template.base_packages if p.ecosystem == 'python' and p.key not in requested]
        for package in template.base_packages:
            if package.key in fixed_package_keys(template):
                requirements += [d.key.split(':',1)[1]+d.constraint for d in package.dependency_constraints
                                 if d.key.startswith('python:')]
        # Retain all installed packages and let pip check reverse constraints.
        constraints = (
            "\n".join(p.name + "==" + p.version for p in template.base_packages if p.ecosystem == "python" and p.key in fixed_package_keys(template))
            + "\n"
        )
        if any(r.ecosystem != "python" for r in spec.requirements if r.strength == "hard" or r.steps):
            raise EnvironmentError(FailureKind.UNSUPPORTED, "Pip cannot solve another package ecosystem")
        return SolverRequest(
            strategy="pip",
            template_digest=template.digest,
            executable_sha256=runtime.executable_sha256,
            argv=(
                runtime.executable,
                "-I",
                "-m",
                "pip",
                "--isolated",
                "install",
                "--dry-run",
                "--only-binary=:all:",
                "--no-input",
                "--no-cache-dir",
                "--disable-pip-version-check",
                "--report",
                "/build/pip-report.json",
                "--index-url",
                _channel(spec, "pypi"),
                "--constraint",
                "/control/base-constraints.txt",
                *requirements,
            ),
            report_name="pip-report.json",
            files=(NamedInput(name="base-constraints.txt", text=constraints),),
        )

    def packages(self, report, spec, template):
        if report.get("version") != "1" or report.get("pip_version") != template.solver_version:
            raise EnvironmentError(FailureKind.METADATA, "Unsupported pip report version")
        runtime = _runtime(template, "python")
        environment = report["environment"]
        marker_fields = {
            "implementation_name",
            "implementation_version",
            "os_name",
            "platform_machine",
            "platform_release",
            "platform_system",
            "platform_version",
            "python_full_version",
            "platform_python_implementation",
            "python_version",
            "sys_platform",
        }
        if not marker_fields <= environment.keys():
            raise EnvironmentError(FailureKind.METADATA, "Complete target PEP 508 marker context is required")
        if (
            environment.get("python_full_version") != runtime.version
            or environment.get("sys_platform") != "linux"
            or environment.get("python_version") != ".".join(runtime.version.split(".")[:2])
            or environment.get("os_name") != "posix"
            or environment.get("platform_system") != "Linux"
            or environment.get("implementation_name") != "cpython"
            or environment.get("platform_machine")
            != {"amd64": "x86_64", "arm64": "aarch64"}[spec.architecture]
        ):
            raise EnvironmentError(FailureKind.UNSUPPORTED, "Pip report target interpreter/platform differs")
        records = report["install"]
        by_key = {package_key("python", r["metadata"]["name"]): r for r in records}
        base = {p.key: p for p in template.base_packages}
        result = []
        for record in records:
            if record.get("is_yanked") or record.get("is_direct"):
                raise EnvironmentError(
                    FailureKind.POLICY, "Yanked/direct-URL requirements are outside the draft policy"
                )
            meta, download = record["metadata"], record["download_info"]
            if meta.get("requires_python") and not SpecifierSet(meta["requires_python"]).contains(
                runtime.version, prereleases=True
            ):
                raise EnvironmentError(
                    FailureKind.UNSUPPORTED, "Wheel Requires-Python differs from pinned interpreter"
                )
            url = download["url"]
            filename = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
            if not filename.endswith(".whl"):
                raise EnvironmentError(
                    FailureKind.METADATA,
                    "Pip binary pass did not return a wheel; source fallback needs a separately closed build lock",
                )
            _, _, _, tags = parse_wheel_filename(filename)
            if not {str(tag) for tag in tags}.intersection(template.wheel_tags):
                raise EnvironmentError(
                    FailureKind.UNSUPPORTED, "Wheel tags are incompatible with selected template"
                )
            deps = []
            constraints = []
            from environment_contracts import PackageDependency
            for raw in meta.get("requires_dist", ()):
                dep = PythonRequirement(raw)
                if dep.marker and not dep.marker.evaluate({**environment, "extra": ""}):
                    continue
                if dep.extras or dep.url:
                    raise EnvironmentError(
                        FailureKind.UNSUPPORTED, "Transitive extras/direct URLs need explicit policy"
                    )
                key = package_key("python", dep.name)
                found = by_key.get(key)
                version = (
                    found["metadata"]["version"] if found else base[key].version if key in base else None
                )
                if version is None:
                    raise EnvironmentError(FailureKind.METADATA, "Missing transitive wheel: " + dep.name)
                if dep.specifier and not dep.specifier.contains(version, prereleases=True):
                    raise EnvironmentError(FailureKind.UNSAT, "Transitive wheel constraint violated: " + raw)
                deps.append(key)
                constraints.append(PackageDependency(key=key,constraint=str(dep.specifier)))
            artifact = _artifact(
                url, download["archive_info"]["hashes"].get("sha256"), "user-upload" if url.startswith("material:") else "pypi",
                urlsplit(url).hostname in {"files.pythonhosted.org", "pypi.org"}, "wheel", meta
            )
            result.append(
                LockedPackage(
                    ecosystem="python",
                    name=meta["name"],
                    version=meta["version"],
                    manager="pip",
                    artifact=artifact,
                    dependencies=tuple(sorted(set(deps))),
                    dependency_constraints=tuple(constraints),
                )
            )
        return tuple(result)


def conda_matchspecs(spec, template):
    requirements = [
        manager_package_name(template, r) + (r.constraint.render() if r.strength == "hard" else "")
        for r in spec.requirements
        if r.strength == "hard" or r.steps
    ]
    requirements += [
        ("r-base" if r.language == "r" else "python") + "==" + r.version for r in template.runtimes
    ]
    for p in template.base_packages:
        name = next(
            (a.manager_name for a in template.aliases if (a.ecosystem, a.name) == (p.ecosystem, p.name)),
            p.name,
        )
        if not p.build:
            raise EnvironmentError(FailureKind.METADATA, "Conda template lacks an exact package build")
        requirements.append(name + "==" + p.version + "=" + p.build if p.key in fixed_package_keys(template) else name)
    return sorted(set(requirements))


class MicromambaResolver(ResolverAdapter):
    def request(self, spec, template):
        if template.family != "conda":
            raise EnvironmentError(FailureKind.UNSUPPORTED, "Micromamba requires Conda-owned template")
        channels = tuple(c for c in ("conda-forge", "bioconda") if c in spec.source_policy.allowed_channels)
        if not channels or channels[0] != "conda-forge":
            raise EnvironmentError(FailureKind.POLICY, "Conda-forge must be the highest-priority channel")
        args = []
        for channel in channels:
            args += ["--channel", "https://conda.anaconda.org/" + channel]
        requirements = conda_matchspecs(spec, template)
        return SolverRequest(
            strategy="micromamba",
            template_digest=template.digest,
            executable_sha256=template.solver_sha256,
            argv=(
                template.solver_executable,
                "--no-rc",
                "--root-prefix",
                "/build/mamba-root",
                "create",
                "--dry-run",
                "--json",
                "--override-channels",
                "--strict-channel-priority",
                "--platform",
                "linux-64" if spec.architecture == "amd64" else "linux-aarch64",
                "--prefix",
                template.prefix,
                *args,
                *requirements,
            ),
            report_name="micromamba-report.json",
        )

    def packages(self, report, spec, template):
        if report.get("success") is not True:
            # The port must distinguish a documented UNSAT from HTTP/metadata failures.
            raise EnvironmentError(FailureKind.METADATA, "Unclassified micromamba failure; not assumed UNSAT")
        records = report.get('actions',{}).get('LINK',[])
        removed = {r['name'] for r in report.get('actions',{}).get('UNLINK',[])}
        names = {r['name']:r for r in report.get('installed',[]) if r['name'] not in removed}
        names.update({r["name"]: r for r in records})
        result = []
        for record in records:
            ecosystem, name = logical_package_name(template, record["name"])
            deps = []
            for raw in record.get("depends", ()):
                parts = raw.split(maxsplit=1)
                if parts[0].startswith("__"):
                    # Host virtual packages must be sealed by the trusted metadata port.
                    if parts[0] not in report.get("verified_virtual_packages", {}):
                        raise EnvironmentError(
                            FailureKind.METADATA, "Unverified Conda virtual package: " + parts[0]
                        )
                    continue
                if parts[0] not in names:
                    raise EnvironmentError(FailureKind.METADATA, "Incomplete Conda closure")
                de, dn = logical_package_name(template, parts[0])
                deps.append(package_key(de, dn))
            channel = record["channel"].rstrip("/").split("/")[-1]
            artifact = _artifact(record["url"], record.get("sha256"), channel, False, "conda", record)
            result.append(
                LockedPackage(
                    ecosystem=ecosystem,
                    name=name,
                    version=record["version"],
                    manager="conda",
                    build=record.get("build_string", record.get("build")),
                    artifact=artifact,
                    dependencies=tuple(sorted(set(deps))),
                )
            )
        for runtime in template.runtimes:
            name = "r-base" if runtime.language == "r" else "python"
            if name not in names or names[name]["version"] != runtime.version:
                raise EnvironmentError(FailureKind.UNSAT, "Conda changed the pinned interpreter")
        return tuple(result)


