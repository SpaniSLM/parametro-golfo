# Imagen base reproducible para entrenamiento y evaluacion con GPU NVIDIA.
# Permite cambiar CUDA_IMAGE y TORCH_INDEX_URL con build args para otros drivers.
ARG CUDA_IMAGE=nvidia/cuda:13.2.0-devel-ubuntu24.04
FROM ${CUDA_IMAGE}

ARG TORCH_VERSION=2.16.0
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cu132

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    VIRTUAL_ENV=/opt/venv \
    PATH="/opt/venv/bin:${PATH}" \
    HF_HOME=/workspace/.cache/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.12 \
    python3.12-venv \
    python3.12-dev \
    build-essential \
    git \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN python3.12 -m venv "${VIRTUAL_ENV}" && pip install --no-cache-dir --upgrade pip

WORKDIR /workspace

COPY requirements.txt /workspace/requirements.txt

RUN pip install --no-cache-dir "torch==${TORCH_VERSION}" --index-url "${TORCH_INDEX_URL}" \
    && pip install --no-cache-dir -r /workspace/requirements.txt

COPY . /workspace

RUN if ! id -u 1000 >/dev/null 2>&1; then \
        useradd -m -u 1000 -s /bin/bash runner; \
    fi \
    && mkdir -p /workspace/resultados /workspace/.cache/huggingface \
    && chown -R 1000:1000 /workspace

USER 1000:1000

RUN python tokenizer/spanislm-16k-baseline/verify.py \
    && python evals/bpb_heldout/tools/verify_bpb_heldout.py

CMD ["bash"]
