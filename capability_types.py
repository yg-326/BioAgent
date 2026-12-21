"""Serializable document selection, scoped capabilities and managed dependencies."""


from pydantic import Field, ValidationError, model_validator

from agent_types import AgentError, FrozenModel
from capability_contracts import PackageRequirement
from resources import InvalidResource


class KnowledgeContextTooLarge(InvalidResource):
    public_code = "knowledge_context_too_large"

    def __init__(self, characters, limit):
        super().__init__(f"筛选资料全文共 {characters:,} 字符，超过本次 {limit:,} 字符上限；请排除部分资料后重新确认。")


class InvalidCapabilitySelection(InvalidResource):
    """Untrusted model references remain rejected after one bounded correction."""

    def __init__(self, invalid_ids):
        self.invalid_ids = tuple(sorted(invalid_ids))
        super().__init__("Capability selector returned an inaccessible resource handle after correction")


class DocumentSelection(FrozenModel):
    rewritten_query: str = Field(min_length=1)
    document_ids: tuple[str, ...] = Field(default=(), max_length=50)


class CapabilitySelection(FrozenModel):
    resource_ids: tuple[str, ...] = Field(default=(), max_length=200)
    requirements: tuple[PackageRequirement, ...] = Field(default=(), max_length=100)
    reason: str = Field(default="", max_length=4000)

    @model_validator(mode="after")
    def unique(self):
        if len(set(self.resource_ids)) != len(self.resource_ids):
            raise ValueError("Capability selection contains duplicate resource IDs")
        names = [(item.ecosystem, item.name.casefold()) for item in self.requirements]
        if len(set(names)) != len(names):
            raise ValueError("Specify one version of each required package")
        return self


class ModelCapabilitySelection(FrozenModel):
    """Model suggestions use logical handles; saved backend selections retain IDs."""
    resource_handles: tuple[str, ...] = Field(default=(), max_length=200)
    requirements: tuple[PackageRequirement, ...] = Field(default=(), max_length=100)
    reason: str = Field(default="", max_length=4000)

    @model_validator(mode="after")
    def unique(self):
        if len(set(self.resource_handles)) != len(self.resource_handles):
            raise ValueError("Capability selection contains duplicate resource handles")
        CapabilitySelection(requirements=self.requirements)
        return self


class DependencyPreparationBlocked(AgentError):
    """A dependency could not be prepared; keep the approved run resumable."""

    public_code = "dependency_preparation_required"


def validate_package_requirements(requirements):
    """Revalidate persisted data and copied models before any installer side effect."""
    checked = []
    for index, item in enumerate(requirements):
        try:
            # Pydantic normally trusts existing model instances, including ones
            # created with model_construct/model_copy(update=...). Recheck data.
            checked.append(PackageRequirement.model_validate(item.model_dump() if isinstance(item, PackageRequirement) else item))
        except ValidationError as error:
            problem = error.errors(include_url=False, include_input=False)[0]
            location = ".".join(map(str, problem["loc"])) or "requirement"
            record = item.model_dump() if isinstance(item, PackageRequirement) else item
            package = str(record.get("name", ""))[:128] if isinstance(record, dict) else ""
            raise DependencyPreparationBlocked(f"Invalid dependency specification (entry {index + 1}, {package}, {location}): {problem['msg']}"[:800]) from error
    return tuple(checked)


PYPI_OFFICIAL = "https://pypi.org/simple"
PYPI_TSINGHUA = "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"
CRAN_OFFICIAL = "https://cloud.r-project.org"
CRAN_TSINGHUA = "https://mirrors.tuna.tsinghua.edu.cn/CRAN"
BIOCONDUCTOR_OFFICIAL = "https://bioconductor.org"
BIOCONDUCTOR_TSINGHUA = "https://mirrors.tuna.tsinghua.edu.cn/bioconductor"
BIOCONDUCTOR_WESTLAKE = "https://mirrors.westlake.edu.cn/bioconductor"


class EnvironmentPolicy(FrozenModel):
    required_r_version: str | None = Field(default=None, pattern=r"^[0-9]+\.[0-9]+\.[0-9]+$")
    bioconductor_version: str | None = Field(default=None, pattern=r"^3\.[0-9]+$")
    r_official_sources_only: bool = False
    enforce_limits: bool = True
    allow_install: bool = False
    allow_unlisted_packages: bool = False
    connection_timeout_seconds: int = Field(default=30, ge=1)
    index_timeout_seconds: int = Field(default=60, ge=1)
    download_timeout_seconds: int = Field(default=180, ge=1, description="Network idle timeout, not a total download deadline")
    download_attempts: int = Field(default=4, ge=1, description="First attempt plus three retries per source")
    bioconductor_mirrors: tuple[str, ...] = ("https://bioconductor.org",)
    timeout_seconds: float = Field(default=900, gt=0, le=3600)
    max_environment_bytes: int = Field(default=2 * 1024**3, ge=1024)
    max_log_bytes: int | None = Field(default=2 * 1024**2, ge=1024)
    cran_repository: str = "https://cloud.r-project.org"
    cran_fallback_repositories: tuple[str, ...] = ()
    python_repository: str = PYPI_TSINGHUA
    python_fallback_repositories: tuple[str, ...] = (PYPI_OFFICIAL,)
    allowed_r_packages: tuple[str, ...] = ()
    allowed_python_packages: tuple[str, ...] = ()


    @model_validator(mode="after")
    def trusted_repositories(self):
        cran = (self.cran_repository, *self.cran_fallback_repositories)
        approved_cran = {"https://cloud.r-project.org", "https://mirrors.tuna.tsinghua.edu.cn/CRAN"}
        if len(set(cran)) != len(cran) or any(m not in approved_cran for m in cran):
            raise ValueError("Choose distinct HTTPS CRAN repositories from the approved official and Tsinghua sources")
        python = (self.python_repository, *self.python_fallback_repositories)
        approved_python = {"https://pypi.org/simple", "https://pypi.tuna.tsinghua.edu.cn/simple",
                           "https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple"}
        if len(set(python)) != len(python) or any(m not in approved_python for m in python):
            raise ValueError("Choose distinct HTTPS PyPI repositories from the approved official and Tsinghua sources")
        approved = {BIOCONDUCTOR_OFFICIAL, "https://bioconductor.posit.co", "https://bioconductor.riken.jp",
                    BIOCONDUCTOR_TSINGHUA, BIOCONDUCTOR_WESTLAKE}
        if not self.bioconductor_mirrors or len(set(self.bioconductor_mirrors)) != len(self.bioconductor_mirrors) or any(m not in approved for m in self.bioconductor_mirrors):
            raise ValueError("Choose distinct HTTPS mirrors from the official Bioconductor mirror catalog")
        if self.r_official_sources_only and (self.cran_repository != "https://cloud.r-project.org"
                or self.cran_fallback_repositories or self.bioconductor_mirrors != ("https://bioconductor.org",)):
            raise ValueError("Official-only R preparation requires the official CRAN and Bioconductor sources")
        return self


def native_execution_requirement(requirement, executor):
    """Resolve only real configured Python/R execution, without inventing tools."""
    aliases = {"code_interpreter": {"python", "r"}, "python_interpreter": {"python"},
               "python_script_executor": {"python"}, "r_interpreter": {"r"}, "r_script_executor": {"r"},
               "file_reader_csv": {"python", "r"}, "csv_reader": {"python", "r"}, "tabular_file_inspector": {"python", "r"}}
    languages = set(getattr(executor, "languages", ()))
    return (requirement.ecosystem == "tool" and callable(getattr(executor, "execute", None))
            and bool(getattr(executor, "arbitrary_code", False))
            and bool(aliases.get(requirement.name.casefold(), set()) & languages))
