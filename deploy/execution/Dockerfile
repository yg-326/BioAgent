# Build on the cloud host. Supply a digest-pinned Python base in controlled deployments.
ARG PYTHON_BASE=python:3.12-slim-bookworm
FROM ${PYTHON_BASE}
ARG BIOAGENT_UID=10001
ARG BIOAGENT_GID=10001

ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg HOME=/tmp OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash r-base-core r-cran-irkernel r-cran-jsonlite ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/bioagent
COPY pyproject.toml *.py /opt/bioagent/
COPY LICENSE LICENSE.biomni NOTICE THIRD_PARTY_NOTICES.md /opt/bioagent/
COPY bioagent_knowledge /opt/bioagent/bioagent_knowledge
COPY scripts /opt/bioagent/scripts
RUN --mount=type=cache,target=/root/.cache/pip python -m pip install '.[execution]' \
    && python -c "import shutil,tornado,pathlib; shutil.rmtree(pathlib.Path(tornado.__file__).parent/'test',ignore_errors=True)" \
    && Rscript -e 'IRkernel::installspec(user = FALSE)' \
    && python -c "import ipykernel, jupyter_client, execution_bindings" \
    && Rscript -e 'stopifnot(requireNamespace("IRkernel"), requireNamespace("jsonlite"))' \
    && groupadd --gid ${BIOAGENT_GID} bioagent \
    && useradd --uid ${BIOAGENT_UID} --gid ${BIOAGENT_GID} --create-home bioagent

LABEL org.bioagent.execution.languages="python,r,bash" org.bioagent.execution.protocol="step-sessions-v1"
USER ${BIOAGENT_UID}:${BIOAGENT_GID}
WORKDIR /workspace
CMD ["sleep", "infinity"]
