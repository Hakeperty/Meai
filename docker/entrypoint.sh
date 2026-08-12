#!/usr/bin/env bash
# Container entrypoint.
#
# Two jobs before handing over to the CLI: make sure the mounted volumes are
# usable, and fail *loudly* on the two misconfigurations that otherwise produce
# baffling symptoms — no GPU visible, and a memory limit too small for the
# profile (which shows up as exit 137 with no message).

set -euo pipefail

MEAI_ROOT="${MEAI_ROOT:-/app}"
cd "$MEAI_ROOT"

# CTranslate2 dlopens libcudnn/libcublas from the pip wheels in the venv, and
# llama-server needs its own shared objects. Discover the site-packages path
# instead of hard-coding a Python minor version.
NVIDIA_LIBS="$(find "$MEAI_ROOT/.venv" -maxdepth 5 -type d -path '*/nvidia/*/lib' 2>/dev/null | tr '\n' ':')"
export LD_LIBRARY_PATH="${NVIDIA_LIBS}${MEAI_ROOT}/vendor/llama.cpp:${LD_LIBRARY_PATH:-}"

if [ ! -w "$MEAI_ROOT/data" ]; then
    echo "ERROR: $MEAI_ROOT/data is not writable." >&2
    echo "  The container writes transcripts and the index there. Mount it with" >&2
    echo "  matching ownership, e.g.  -v \$(pwd)/data:/app/data --user \$(id -u):\$(id -g)" >&2
    exit 1
fi
mkdir -p data/work data/logs data/index data/cache models/llm models/hf vendor/piper-voices

if ! command -v nvidia-smi >/dev/null 2>&1; then
    cat >&2 <<'EOF'
WARNING: no NVIDIA runtime visible inside the container.

Every GPU stage will fail. Start the container with GPU access:

    docker run --gpus all ...

and make sure the NVIDIA Container Toolkit is installed on the host:
    https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/

EOF
fi

# Surface the cgroup memory limit up front. llama.cpp keeps the non-offloaded
# layers in system RAM, so a small container limit is a hard failure, not slow.
LIMIT_FILE=/sys/fs/cgroup/memory.max
[ -f "$LIMIT_FILE" ] || LIMIT_FILE=/sys/fs/cgroup/memory/memory.limit_in_bytes
if [ -f "$LIMIT_FILE" ]; then
    LIMIT=$(cat "$LIMIT_FILE" 2>/dev/null || echo max)
    if [ "$LIMIT" != "max" ] && [ "$LIMIT" -lt 4611686018427387904 ] 2>/dev/null; then
        LIMIT_GB=$((LIMIT / 1024 / 1024 / 1024))
        echo "meai: container memory limit ${LIMIT_GB} GB"
        if [ "$LIMIT_GB" -lt 8 ]; then
            echo "  WARNING: the default profile needs ~6 GB of system RAM for the" >&2
            echo "  chat stage. Under 8 GB, expect an OOM kill (exit 137). Either" >&2
            echo "  raise the limit or raise chat.llm.n_gpu_layers so more of the" >&2
            echo "  model sits in VRAM. See INSTRUCTIONS.md 'Memory requirements'." >&2
        fi
    fi
fi

# Bare `docker run meai chat` should work, but so should passing a raw command.
case "${1:-}" in
    bash|sh|python|python3|pytest|uv) exec "$@" ;;
    *) exec meai "$@" ;;
esac
