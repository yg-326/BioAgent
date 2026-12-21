ARG PYTHON_IMAGE=python:3.12-slim-bookworm
ARG DOCKER_CLI_IMAGE=docker:29-cli
FROM ${DOCKER_CLI_IMAGE} AS docker_cli
FROM ${PYTHON_IMAGE} AS application
ARG BIOAGENT_EXTRAS=api,website,models,background,execution,documents
ARG BIOAGENT_UID=10001
ARG BIOAGENT_GID=10001
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml LICENSE LICENSE.biomni NOTICE THIRD_PARTY_NOTICES.md /app/
COPY *.py /app/
COPY bioagent_knowledge/ /app/bioagent_knowledge/
COPY scripts/ /app/scripts/
RUN --mount=type=cache,target=/root/.cache/pip pip install ".[${BIOAGENT_EXTRAS}]" \
    && python -c "import shutil,tornado,pathlib; shutil.rmtree(pathlib.Path(tornado.__file__).parent/'test',ignore_errors=True)" \
    && groupadd --gid ${BIOAGENT_GID} bioagent \
    && useradd --uid ${BIOAGENT_UID} --gid ${BIOAGENT_GID} --no-create-home bioagent \
    && mkdir -p /state /data/files /data/execution \
    && chown -R ${BIOAGENT_UID}:${BIOAGENT_GID} /state /data
COPY deploy/container_admin.py deploy/product_admin.py deploy/cloud_admin.py deploy/egress_admin.py /app/deploy/
COPY deploy/cloud.env.example /app/deploy/cloud.env.example
COPY deploy/execution/environments.example.json /app/deploy/execution/environments.example.json
COPY deploy/egress/public-acl.sh /app/deploy/egress/public-acl.sh
USER ${BIOAGENT_UID}:${BIOAGENT_GID}
ENV PYTHONPATH=/app
LABEL org.opencontainers.image.licenses="Apache-2.0"
CMD ["python", "-m", "api_server", "serve", "--host", "0.0.0.0"]

# Only trusted API/compute controllers use this target. No daemon runs here.
FROM application AS control
USER 0:0
COPY --from=docker_cli /usr/local/bin/docker /usr/local/bin/docker
USER ${BIOAGENT_UID}:${BIOAGENT_GID}

# Preserve the lightweight default used by the stage-5/6 fragment and models.
FROM application AS api
