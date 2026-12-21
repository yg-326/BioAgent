"""One authoritative set of data contracts; none of these objects grant authority."""

from __future__ import annotations

import re
from enum import Enum
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version
from pydantic import BaseModel, ConfigDict, Field, model_validator

Sha = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Name = Annotated[str, Field(pattern=r"^[A-Za-z_][A-Za-z0-9_.-]{0,127}$")]
Ecosystem = Literal["python", "r", "conda", "cli"]
Manager = Literal["pip", "native-r", "conda", "debian"]


def digest(value: Any) -> str:
    # Share the original canonical digest; delayed import avoids a model cycle.
    from capability_contracts import digest as original_digest

    return original_digest(value)


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    @property
    def digest(self) -> str:
        return digest(self)


def checked(cls, value):
    """Revalidate even model_copy/model_construct values at every trust boundary."""
    return cls.model_validate(value.model_dump(mode="json") if isinstance(value, BaseModel) else value)


class FailureKind(str, Enum):
    UNSAT = "constraint_unsatisfiable"
    UNSUPPORTED = "unsupported_template_or_platform"
    SOURCE = "source_unavailable"
    METADATA = "metadata_incomplete"
    POLICY = "policy_denied"
    BUILD = "build_failed"
    CAPACITY = "capacity_exhausted"
    BINDING = "environment_binding_changed"
    DISABLED = "draft_not_enabled"


class Failure(Contract):
    kind: FailureKind
    message: str = Field(min_length=1, max_length=4000)
    sources: tuple[str, ...] = ()
    retryable: bool = False


class EnvironmentError(Exception):
    @property
    def public_code(self):
        return 'environment_' + self.failure.kind.value

    def __init__(self, kind: FailureKind, message: str, *, sources=(), retryable=False):
        self.failure = Failure(kind=kind, message=message, sources=tuple(sources), retryable=retryable)
        super().__init__(message)


class Bound(Contract):
    op: Literal["==", ">=", ">", "<=", "<", "!="]
    version: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9.!+_-]{0,63}$")


class VersionConstraint(Contract):
    terms: tuple[Bound, ...] = ()

    def matches(self, actual: str, ecosystem: str = "python") -> bool:
        for term in self.terms:
            if ecosystem in {"conda", "cli"}:
                if term.op in {"==", "!="}:
                    if (actual == term.version) != (term.op == "=="):
                        return False
                    continue
                if not all(re.fullmatch(r"\d+(?:\.\d+)*", v) for v in (actual, term.version)):
                    raise EnvironmentError(
                        FailureKind.UNSUPPORTED,
                        "Non-numeric Conda/CLI ordering requires a native version provider",
                    )
                left, right = tuple(map(int, actual.split("."))), tuple(map(int, term.version.split(".")))
                width = max(len(left), len(right))
                left += (0,) * (width - len(left))
                right += (0,) * (width - len(right))
            elif ecosystem == "r":
                if not all(re.fullmatch(r"\d+(?:[.-]\d+)*", v) for v in (actual, term.version)):
                    raise EnvironmentError(FailureKind.UNSUPPORTED, "Unsupported R version syntax")
                left = tuple(int(v) for v in re.split(r"[.-]", actual))
                right = tuple(int(v) for v in re.split(r"[.-]", term.version))
                width = max(len(left), len(right))
                left += (0,) * (width - len(left))
                right += (0,) * (width - len(right))
            else:
                try:
                    left, right = Version(actual), Version(term.version)
                except InvalidVersion as error:
                    # Do not silently implement Conda's distinct version ordering.
                    if ecosystem in {"conda", "cli"} and term.op in {"==", "!="}:
                        left, right = actual, term.version
                    else:
                        raise EnvironmentError(
                            FailureKind.UNSUPPORTED, "Version ordering needs an ecosystem-specific provider"
                        ) from error
            comparison = (left > right) - (left < right)
            if not {
                "==": comparison == 0,
                "!=": comparison != 0,
                ">": comparison > 0,
                ">=": comparison >= 0,
                "<": comparison < 0,
                "<=": comparison <= 0,
            }[term.op]:
                return False
        return True

    def render(self) -> str:
        return ",".join(term.op + term.version for term in self.terms)


class Origin(Contract):
    kind: Literal["user", "document", "model", "resource"]
    reference: str = Field(min_length=1, max_length=256)
    source_digest: Sha


class Requirement(Contract):
    ecosystem: Ecosystem
    name: Name
    constraint: VersionConstraint = Field(default_factory=VersionConstraint)
    origin: Origin
    strength: Literal["hard", "soft"] = "hard"
    steps: tuple[Name, ...] = ()
    channels: tuple[str, ...] = ()

    @model_validator(mode="after")
    def model_is_soft(self):
        if self.origin.kind == "model" and self.strength != "soft":
            raise ValueError("Model suggestions cannot claim hard-constraint authority")
        return self

    @property
    def key(self) -> str:
        return package_key(self.ecosystem, self.name)


def package_key(ecosystem: str, name: str) -> str:
    # R package names are case-sensitive; PyPI normalized spelling is not.
    return ecosystem + ":" + (canonicalize_name(name) if ecosystem == "python" else name)


class RuntimeRequirement(Contract):
    language: Literal["python", "r", "bash"]
    constraint: VersionConstraint = Field(default_factory=VersionConstraint)
    origin: Origin
    strength: Literal["hard", "soft"] = "hard"

    @model_validator(mode="after")
    def model_is_soft(self):
        if self.origin.kind == "model" and self.strength != "soft":
            raise ValueError("A model runtime suggestion is not a user pin")
        return self


class SourcePolicy(Contract):
    id: Name
    allowed_hosts: tuple[str, ...] = ()
    allowed_channels: tuple[str, ...] = ()
    official_only: bool = False
    allow_source: bool = False

    def permits(self, url: str, channel: str, official: bool) -> bool:
        if url.startswith('material:sha256:'):
            return bool(channel == 'user-upload' and channel in self.allowed_channels
                        and not self.official_only and not official
                        and re.fullmatch(r'material:sha256:[a-f0-9]{64}/[A-Za-z0-9_][A-Za-z0-9_.+-]{0,255}', url))
        try:
            parsed = urlsplit(url)
            port = parsed.port
        except ValueError:
            return False
        return bool(
            parsed.scheme == "https"
            and parsed.hostname in self.allowed_hosts
            and not parsed.username
            and not parsed.password
            and not parsed.fragment
            and not parsed.query
            and port in (None, 443)
            and channel in self.allowed_channels
            and (official or not self.official_only)
        )


class ModelPackageNeed(Contract):
    ecosystem: Ecosystem
    name: Name
    constraint: VersionConstraint = Field(default_factory=VersionConstraint)
    steps: tuple[Name, ...] = ()
    channels: tuple[str, ...] = ()


class ModelEnvironmentNeed(Contract):
    """Semantic needs only; provenance, policies and bindings are backend fields."""
    languages: tuple[Literal['python', 'r', 'bash'], ...] = ()
    packages: tuple[ModelPackageNeed, ...] = ()
    source_policy_id: Name | None = None


class EnvironmentSpec(Contract):
    protocol: Literal["environment-spec/v1"] = "environment-spec/v1"
    group: Literal["run"] = "run"
    os: Literal["linux"] = "linux"
    architecture: Literal["amd64", "arm64"] = "amd64"
    runtimes: tuple[RuntimeRequirement, ...] = ()
    requirements: tuple[Requirement, ...] = ()
    bioconductor: str | None = Field(default=None, pattern=r"^3\.\d+$")
    source_policy: SourcePolicy
    default_policy_digest: Sha


class Runtime(Contract):
    language: Literal["python", "r", "bash"]
    version: str = Field(min_length=1, max_length=64)
    executable: str = Field(pattern=r"^/(?:[A-Za-z0-9_.+-]+/)*[A-Za-z0-9_.+-]+$")
    executable_sha256: Sha
    abi: str = Field(min_length=1, max_length=256)
    kernel_argv: tuple[str, ...] = Field(min_length=1)
    kernel_spec_sha256: Sha

    @model_validator(mode="after")
    def exact_kernel(self):
        if self.kernel_argv[0] != self.executable:
            raise ValueError("Kernel must use the exact verified interpreter path")
        return self


class Artifact(Contract):
    filename: str = Field(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.+-]{0,255}$")
    url: str
    sha256: Sha
    channel: str = Field(min_length=1, max_length=128)
    official: bool = False
    kind: Literal["wheel", "r-binary", "conda", "python-source", "r-source", "deb"]
    metadata_sha256: Sha


class PackageDependency(Contract):
    key: str = Field(pattern=r"^(python|r|conda|cli):[A-Za-z_][A-Za-z0-9_.-]{0,127}$")
    constraint: str = ""


class PackagePolicy(Contract):
    protocol: Literal["environment-package-policy/v1"] = "environment-package-policy/v1"
    fixed_packages: tuple[str, ...]


class LockedPackage(Contract):
    ecosystem: Ecosystem
    name: Name
    version: str = Field(min_length=1, max_length=64)
    manager: Manager
    build: str | None = None
    artifact: Artifact | None = None
    dependencies: tuple[str, ...] = ()
    dependency_constraints: tuple[PackageDependency, ...] = Field(default=(), exclude_if=lambda value: not value)
    base: bool = False

    @property
    def key(self):
        return package_key(self.ecosystem, self.name)

    @model_validator(mode="after")
    def material_required(self):
        if (self.artifact is None) != self.base:
            raise ValueError("Only verified base packages may omit an artifact")
        if self.manager == "conda" and not self.base and not self.build:
            raise ValueError("Conda package build identity is required")
        if self.manager == "pip" and self.ecosystem != "python":
            raise ValueError("Pip cannot own an R/Conda/CLI package")
        if self.manager == "native-r" and self.ecosystem != "r":
            raise ValueError("Native R cannot own another ecosystem")
        if self.artifact:
            allowed_kinds = {
                "pip": {"wheel", "python-source"},
                "native-r": {"r-binary", "r-source"},
                "conda": {"conda"},
                "debian": {"deb"},
            }
            if self.artifact.kind not in allowed_kinds[self.manager]:
                raise ValueError("Artifact type does not belong to package manager")
        return self


class SystemPackage(Contract):
    name: Name
    version: str = Field(min_length=1, max_length=128)
    architecture: Literal["amd64", "arm64", "all"]
    artifact: Artifact
    replaces_base: bool = False

    @model_validator(mode="after")
    def deb_only(self):
        if self.artifact.kind != "deb":
            raise ValueError("System package requires a Debian artifact")
        return self


class ImageIdentity(Contract):
    image_id: str = Field(pattern=r"^sha256:[a-f0-9]{64}$")
    registry_digest: str | None = Field(default=None, pattern=r"^sha256:[a-f0-9]{64}$")
    os: Literal["linux"] = "linux"
    architecture: Literal["amd64", "arm64"]


class PackageAlias(Contract):
    ecosystem: Ecosystem
    name: Name
    manager_name: Name


class Template(Contract):
    runtime_contract: Literal['isolated-runtime/v3'] | None = Field(default=None, exclude_if=lambda value: value is None)
    id: Name
    owner_id: str | None = Field(default=None,min_length=1,max_length=256,exclude_if=lambda value: value is None)
    family: Literal["python", "native-bioc", "conda"]
    external_conda_recipe: Sha | None = Field(default=None, exclude_if=lambda value: value is None)
    image: ImageIdentity
    runtimes: tuple[Runtime, ...] = Field(min_length=1)
    base_packages: tuple[LockedPackage, ...] = ()
    package_policy: PackagePolicy | None = Field(default=None, exclude_if=lambda value: value is None)
    aliases: tuple[PackageAlias, ...] = ()
    system_inventory_digest: Sha
    bioconductor: str | None = None
    parser_sha256: Sha | None = None
    recipe_sha256: Sha
    default_rank: int = Field(default=0, ge=0)
    prefix: Literal["/opt/bioagent/env"] = "/opt/bioagent/env"
    solver_executable: str = Field(pattern=r"^/(?:[A-Za-z0-9_.+-]+/)*[A-Za-z0-9_.+-]+$")
    solver_version: str = Field(min_length=1, max_length=128)
    solver_sha256: Sha
    wheel_tags: tuple[str, ...] = ()

    @model_validator(mode="after")
    def ownership(self):
        if self.external_conda_recipe is not None and self.family != "native-bioc":
            raise ValueError("An external Conda prefix requires a native mixed template")
        if len({r.language for r in self.runtimes}) != len(self.runtimes):
            raise ValueError("A template has exactly one interpreter per language")
        keys = {p.key for p in self.base_packages}
        if len(keys) != len(self.base_packages):
            raise ValueError("Template inventory contains duplicate effective packages")
        if self.package_policy and (len(set(self.package_policy.fixed_packages)) != len(self.package_policy.fixed_packages)
                or not set(self.package_policy.fixed_packages) <= keys):
            raise ValueError("Fixed package policy must identify unique installed packages")
        if any(not p.base for p in self.base_packages):
            raise ValueError("Template inventory must be a verified base inventory")
        if self.family == "conda" and any(p.manager in {"pip", "native-r"} for p in self.base_packages):
            raise ValueError("Conda template cannot share ownership with native package managers")
        if self.family != "conda" and any(p.manager == "conda" for p in self.base_packages):
            raise ValueError("Native template cannot contain a Conda-owned prefix")
        if self.runtime_contract is None and "r" in {r.language for r in self.runtimes} and not self.parser_sha256:
            raise ValueError("R template requires a pinned parser adapter")
        if self.runtime_contract is not None and self.parser_sha256 is not None:
            raise ValueError('Runtime v3 cannot bind a retired static parser')
        if len({(a.ecosystem, a.name) for a in self.aliases}) != len(self.aliases):
            raise ValueError("Ambiguous package alias")
        if len({a.manager_name for a in self.aliases}) != len(self.aliases):
            raise ValueError("A manager package cannot impersonate multiple logical packages")
        return self


class EnvironmentLockfile(Contract):
    protocol: Literal["environment-lock/v1"] = "environment-lock/v1"
    template_digest: Sha
    source_policy_digest: Sha
    base: ImageIdentity
    runtimes: tuple[Runtime, ...]
    packages: tuple[LockedPackage, ...]
    system_packages: tuple[SystemPackage, ...] = ()
    build_requirements: tuple[LockedPackage, ...] = ()
    native_solver_digest: Sha
    metadata_snapshot_digest: Sha
    expected_system_inventory_digest: Sha
    complete: Literal[True]
    external_commands: dict[Name, str] = Field(default_factory=dict, exclude_if=lambda value: not value)
    external_solver_digest: Sha | None = Field(default=None, exclude_if=lambda value: value is None)

    @model_validator(mode="after")
    def closed_graph(self):
        keys = [p.key for p in self.packages]
        command_packages = {p.key for p in self.packages if p.manager == "conda"}
        if bool(self.external_commands) != bool(self.external_solver_digest):
            raise ValueError("External command lock requires sealed solver evidence")
        if not set(self.external_commands.values()) <= command_packages:
            raise ValueError("External commands require an owning Conda package in the lock")
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate package or competing package-manager ownership")
        for package in self.packages:
            if any(d.key not in package.dependencies for d in package.dependency_constraints):
                raise ValueError("Versioned dependency is absent from the closure")
            if not set(package.dependencies) <= set(keys):
                raise ValueError("Dependency closure is incomplete")
        if len({p.name for p in self.system_packages}) != len(self.system_packages):
            raise ValueError("Duplicate system package")
        build_keys = [p.key for p in self.build_requirements]
        if len(set(build_keys)) != len(build_keys) or any(
            not set(p.dependencies) <= set(build_keys + keys) for p in self.build_requirements
        ):
            raise ValueError("Build dependency closure is incomplete or duplicated")
        return self


class ObservedPackage(Contract):
    ecosystem: Ecosystem
    name: Name
    version: str
    manager: Manager
    build: str | None = None
    artifact_sha256: Sha | None = None

    @property
    def key(self):
        return package_key(self.ecosystem, self.name)


class EnvironmentManifest(Contract):
    protocol: Literal["environment-manifest/v1"] = "environment-manifest/v1"
    lock_digest: Sha
    template_digest: Sha
    runtimes: tuple[Runtime, ...]
    packages: tuple[ObservedPackage, ...]
    system_inventory_digest: Sha
    build_output_digests: tuple[Sha, ...] = ()
    source_evidence_digest: Sha
    validation_evidence_digest: Sha
    abi_verified: Literal[True]
    kernels_verified: Literal[True]
    build_stopped: Literal[True]
    isolation_verified: Literal[True]
    external_commands: dict[Name, Sha] = Field(default_factory=dict, exclude_if=lambda value: not value)


class EnvironmentBinding(Contract):
    runtime_contract: Literal['isolated-runtime/v3'] | None = Field(default=None, exclude_if=lambda value: value is None)
    spec_digest: Sha
    lock_digest: Sha
    manifest_digest: Sha
    template_digest: Sha
    image: ImageIdentity
    recipe_digest: Sha
    parser_sha256: Sha | None = None

    @model_validator(mode='after')
    def versioned_runtime_binding(self):
        if self.runtime_contract is not None and self.parser_sha256 is not None:
            raise ValueError('Runtime v3 cannot reuse a legacy parser Binding')
        return self


class EnvironmentIntent(Contract):
    spec_digest: Sha
    template_digest: Sha
    lock_digest: Sha


class EnvironmentAdmission(Contract):
    protocol: Literal["environment-admission/v1"] = "environment-admission/v1"
    binding_digest: Sha
    scope_digest: Sha
    code_digest: Sha
    base_admission_digest: Sha
