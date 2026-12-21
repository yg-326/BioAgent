# Reuse the same source runtime and dependency installation.
ARG CONTROL_IMAGE=bioagent-local-control:0.1.0
FROM ${CONTROL_IMAGE}
USER 0:0
RUN --mount=type=cache,target=/root/.cache/pip pip install --index-url https://download.pytorch.org/whl/cpu 'torch>=2.6,<3' \
    && pip install 'FlagEmbedding>=1.3.5,<2' 'transformers>=4.44.2,<5' \
    && python -c "import torch; assert torch.version.cuda is None"
USER 10001:10001
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 BIOAGENT_INFERENCE_DEVICE=cpu
CMD ["python", "-m", "inference_http"]
