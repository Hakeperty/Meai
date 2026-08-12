# meai — fully local Swedish meeting transcription and Q&A
#
# Two stages. The first compiles llama.cpp with CUDA, because llama.cpp ships
# **no prebuilt Linux CUDA binaries** — only Windows ones. The second is a
# runtime image without the CUDA toolchain, which keeps it ~3 GB smaller.
#
# Build (from the repo root, not from docker/):
#   docker build -f docker/Dockerfile -t meai:latest .
#
# Faster build if you only care about one GPU generation:
#   docker build -f docker/Dockerfile --build-arg CUDA_ARCHS=75 -t meai:latest .
#
# CUDA_ARCHS defaults cover Turing (75, the GTX 1660 Super target) through
# Blackwell (120, RTX 50xx). Each architecture adds several minutes.

ARG CUDA_VERSION=12.8.1
ARG UBUNTU_VERSION=24.04

# --------------------------------------------------------------------------
# Stage 1 — compile llama.cpp against CUDA
# --------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS llama-builder

ARG LLAMA_BUILD=b10375
ARG CUDA_ARCHS="75;86;89;120"

RUN apt-get update && apt-get install -y --no-install-recommends \
        git cmake build-essential libcurl4-openssl-dev ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --branch ${LLAMA_BUILD} \
        https://github.com/ggml-org/llama.cpp /src

RUN cmake -S /src -B /build \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_CUDA=ON \
        -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHS}" \
        -DLLAMA_CURL=OFF \
        -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF \
    && cmake --build /build --config Release -j "$(nproc)" \
        --target llama-server llama-mtmd-cli

# --------------------------------------------------------------------------
# Stage 2 — runtime
# --------------------------------------------------------------------------
FROM nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION}

LABEL org.opencontainers.image.title="meai" \
      org.opencontainers.image.description="Local Swedish meeting transcription, diarization and Q&A" \
      org.opencontainers.image.source="https://github.com/Hakeperty/Meai"

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONUTF8=1 \
    PYTHONIOENCODING=utf-8 \
    MEAI_ROOT=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv python3-dev \
        ffmpeg libsndfile1 libgomp1 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# uv manages the virtualenv, exactly as on the host.
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /app

# Dependencies first, so a source edit does not re-download torch.
COPY pyproject.toml README.md ./
COPY src/meai/__init__.py src/meai/paths.py ./src/meai/
ENV UV_PROJECT_ENVIRONMENT=/app/.venv \
    UV_CACHE_DIR=/tmp/uv-cache \
    UV_LINK_MODE=copy
RUN uv sync --extra dev --no-install-project && rm -rf /tmp/uv-cache

COPY . /app
RUN uv sync --extra dev && rm -rf /tmp/uv-cache

# CTranslate2 (faster-whisper) dlopens cuDNN and cuBLAS at runtime. They arrive
# as pip wheels inside the venv, which the loader does not search by default.
# The exact site-packages path depends on the interpreter uv picked, so
# entrypoint.sh discovers it rather than hard-coding a Python version.
ENV PATH=/app/.venv/bin:${PATH}

COPY --from=llama-builder /build/bin/llama-server /app/vendor/llama.cpp/
COPY --from=llama-builder /build/bin/llama-mtmd-cli /app/vendor/llama.cpp/
COPY --from=llama-builder /build/bin/*.so* /app/vendor/llama.cpp/
RUN chmod +x /app/vendor/llama.cpp/llama-server /app/vendor/llama.cpp/llama-mtmd-cli

# llama.cpp's own shared libraries live beside the binaries.
ENV LD_LIBRARY_PATH=/app/vendor/llama.cpp:${LD_LIBRARY_PATH}

# Model weights and pipeline output are volumes, not image layers: baking in
# 8 GB of GGUF would make the image unpullable and unversionable.
VOLUME ["/app/models", "/app/data"]

COPY docker/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh

HEALTHCHECK --interval=60s --timeout=30s --start-period=10s --retries=2 \
    CMD meai doctor >/dev/null 2>&1 || exit 1

ENTRYPOINT ["/usr/local/bin/entrypoint.sh"]
CMD ["doctor"]
