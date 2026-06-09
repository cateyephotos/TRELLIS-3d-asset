ARG BASE_IMAGE=pytorch/pytorch:2.4.0-cuda11.8-cudnn9-devel
FROM ${BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    FORCE_CUDA=1 \
    MAX_JOBS=1 \
    TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9" \
    HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch \
    PIP_CACHE_DIR=/cache/pip \
    ATTN_BACKEND=xformers \
    SPARSE_ATTN_BACKEND=xformers \
    SPARSE_BACKEND=spconv \
    SPCONV_ALGO=native \
    GRADIO_SERVER_NAME=0.0.0.0 \
    GRADIO_SERVER_PORT=7860

WORKDIR /workspace/TRELLIS

RUN apt-get update && apt-get install -y --no-install-recommends \
    bash \
    ca-certificates \
    cmake \
    curl \
    ffmpeg \
    git \
    git-lfs \
    libegl1 \
    libgl1 \
    libglib2.0-0 \
    libjpeg-dev \
    libsm6 \
    libxext6 \
    libxrender1 \
    ninja-build \
    sudo \
    wget \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN python -m pip install --upgrade pip setuptools wheel packaging

COPY setup.sh README.md ./
RUN sed -i 's/\r$//' setup.sh
RUN bash -lc ". ./setup.sh --basic --xformers --diffoctreerast --spconv --mipgaussian --kaolin --nvdiffrast --demo" \
    && python -m pip install watchfiles huggingface_hub

COPY . .

RUN sed -i 's/\r$//' docker/entrypoint-dev.sh \
    && python -m pip install fastapi==0.112.4 starlette==0.38.6 \
    && chmod +x docker/entrypoint-dev.sh \
    && git config --global --add safe.directory /workspace/TRELLIS \
    && TRELLIS_PREFLIGHT_REQUIRE_CUDA=0 python scripts/preflight.py

ENTRYPOINT ["docker/entrypoint-dev.sh"]
CMD ["bash"]
