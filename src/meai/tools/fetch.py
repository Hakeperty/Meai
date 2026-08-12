"""Download everything the pipeline needs, into the repo.

Nothing lands outside this folder: GGUF weights in ``models/llm``, HF weights in
``models/hf``, llama.cpp binaries in ``vendor/llama.cpp``, piper voices in
``vendor/piper-voices``. Delete the folder and it is all gone.

    python -m meai.tools.fetch all          # everything except the VLM
    python -m meai.tools.fetch llama llm    # just those
    python -m meai.tools.fetch --list
"""

from __future__ import annotations

import argparse
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

from .. import paths
from ..config import load as load_config
from ..paths import LLAMA_DIR, LLM_DIR, PIPER_VOICES, VLM_DIR, rel

# Pinned so a reviewer gets the same build we tested against. Bump deliberately.
LLAMA_BUILD = "b10375"
# CUDA 12.4 keeps Turing (sm_75, the GTX 1660 Super) and modern cards working
# from one binary. CUDA 13 builds drop older architectures.
LLAMA_ASSETS = (
    f"llama-{LLAMA_BUILD}-bin-win-cuda-12.4-x64.zip",
    "cudart-llama-bin-win-cuda-12.4-x64.zip",
)
LLAMA_URL = "https://github.com/ggml-org/llama.cpp/releases/download/{build}/{asset}"

LLM_REPO = "Qwen/Qwen3-8B-GGUF"
LLM_FILE = "Qwen3-8B-Q4_K_M.gguf"

VLM_REPO = "ggml-org/Qwen2-VL-2B-Instruct-GGUF"
VLM_FILES = ("Qwen2-VL-2B-Instruct-Q4_K_M.gguf", "mmproj-Qwen2-VL-2B-Instruct-f16.gguf")

PIPER_VOICE_URL = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0/sv/sv_SE/"
    "{voice}/medium/sv_SE-{voice}-medium.onnx"
)
# Only two Swedish piper voices exist; the fixture builder derives a third
# speaker by pitch-shifting one of them.
PIPER_VOICE_NAMES = ("nst", "lisa")


def _human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} GB"


def _download(url: str, dest: Path, desc: str = "") -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  = {desc or dest.name} already present ({_human(dest.stat().st_size)})")
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  ↓ {desc or dest.name}\n    {url}")
    with urllib.request.urlopen(url) as response, tmp.open("wb") as fh:
        total = int(response.headers.get("Content-Length") or 0)
        read = 0
        while True:
            block = response.read(1024 * 512)
            if not block:
                break
            fh.write(block)
            read += len(block)
            if total:
                pct = read * 100 / total
                print(f"\r    {_human(read)} / {_human(total)} ({pct:.0f}%)", end="", flush=True)
            else:
                print(f"\r    {_human(read)}", end="", flush=True)
    print()
    tmp.replace(dest)
    return dest


# --------------------------------------------------------------------------


def fetch_llama(force: bool = False) -> None:
    """llama.cpp CUDA binaries + the CUDA runtime DLLs they need."""
    print("llama.cpp binaries")
    server = LLAMA_DIR / ("llama-server.exe" if sys.platform == "win32" else "llama-server")
    if server.exists() and not force:
        print(f"  = {rel(server)} already present")
        return
    if sys.platform != "win32":
        # llama.cpp publishes CUDA binaries for Windows only; the Linux release
        # assets are CPU/ROCm/Vulkan/SYCL. A CUDA build has to be compiled.
        print(
            "  ! llama.cpp ships no prebuilt Linux CUDA binaries, so there is\n"
            "    nothing to download. Either use the container, which compiles it:\n"
            "        docker build -f docker/Dockerfile -t meai:latest .\n"
            "    or build it here:\n"
            "        git clone --depth 1 -b " + LLAMA_BUILD + " https://github.com/ggml-org/llama.cpp /tmp/llama.cpp\n"
            "        cmake -S /tmp/llama.cpp -B /tmp/llama-build -DGGML_CUDA=ON \\\n"
            "              -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release\n"
            "        cmake --build /tmp/llama-build -j --target llama-server llama-mtmd-cli\n"
            f"        cp /tmp/llama-build/bin/llama-server {rel(LLAMA_DIR)}/\n"
            "    (75 = Turing/GTX 1660 Super; use 86 Ampere, 89 Ada, 120 Blackwell)"
        )
        return

    LLAMA_DIR.mkdir(parents=True, exist_ok=True)
    staging = LLAMA_DIR.parent / "_llama_zips"
    staging.mkdir(parents=True, exist_ok=True)
    for asset in LLAMA_ASSETS:
        zip_path = _download(LLAMA_URL.format(build=LLAMA_BUILD, asset=asset), staging / asset)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(LLAMA_DIR)
        print(f"    extracted -> {rel(LLAMA_DIR)}")
    shutil.rmtree(staging, ignore_errors=True)

    # Some builds nest everything one level deep; flatten it.
    if not server.exists():
        for candidate in LLAMA_DIR.rglob("llama-server.exe"):
            for item in candidate.parent.iterdir():
                target = LLAMA_DIR / item.name
                if not target.exists():
                    shutil.move(str(item), str(target))
            break
    print(f"  ✓ {rel(server)}" if server.exists() else "  ! llama-server.exe not found after extract")


def _hf_download(repo: str, filename: str, dest_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download

    dest = dest_dir / filename
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  = {filename} already present ({_human(dest.stat().st_size)})")
        return dest
    print(f"  ↓ {repo}/{filename}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    # local_dir downloads straight into the destination. Going through the HF
    # cache and copying would keep two copies of a 5 GB file in a folder whose
    # whole point is being zippable.
    hf_hub_download(repo_id=repo, filename=filename, local_dir=str(dest_dir))
    print(f"  ✓ {rel(dest)} ({_human(dest.stat().st_size)})")
    return dest


def fetch_llm(force: bool = False) -> None:
    """The 8B GGUF used for both the correction pass and chat."""
    print(f"chat/correction model — {LLM_REPO}")
    _hf_download(LLM_REPO, LLM_FILE, LLM_DIR)


def fetch_vlm(force: bool = False) -> None:
    """Optional vision model for captioning charts with no underlying data."""
    print(f"vision model (optional) — {VLM_REPO}")
    for name in VLM_FILES:
        _hf_download(VLM_REPO, name, VLM_DIR)


def fetch_whisper(force: bool = False) -> None:
    """KB-Whisper, in CTranslate2 form, via faster-whisper's own loader."""
    cfg = load_config()
    model_id = cfg.transcribe.model
    print(f"transcription model — {model_id}")
    from huggingface_hub import snapshot_download

    path = snapshot_download(
        repo_id=model_id,
        cache_dir=str(paths.HF_CACHE / "hub"),
        # KB-Whisper ships four formats in one repo. faster-whisper needs the
        # CTranslate2 one (model.bin) and the tokenizer; the ggml/whisper.cpp
        # and safetensors copies are another ~2.5 GB we would never load.
        allow_patterns=["*.json", "*.txt", "model.bin"],
        ignore_patterns=["ggml-*", "*.safetensors", "*.h5", "*.msgpack", "onnx/*"],
    )
    print(f"  ✓ {path}")


def fetch_embed(force: bool = False) -> None:
    """Multilingual embedding model used to index the documents (CPU)."""
    print("embedding model")
    cfg = load_config()
    from sentence_transformers import SentenceTransformer

    SentenceTransformer(cfg.index.embed_model, device="cpu", cache_folder=str(paths.HF_CACHE))
    print(f"  ✓ {cfg.index.embed_model}")


def fetch_voices(force: bool = False) -> None:
    """Swedish piper voices, for generating the test fixture audio."""
    print("piper Swedish voices (test fixtures only)")
    for voice in PIPER_VOICE_NAMES:
        base = PIPER_VOICE_URL.format(voice=voice)
        _download(base, PIPER_VOICES / f"sv_SE-{voice}-medium.onnx", f"sv_SE-{voice}-medium.onnx")
        _download(
            base + ".json",
            PIPER_VOICES / f"sv_SE-{voice}-medium.onnx.json",
            f"sv_SE-{voice}-medium.onnx.json",
        )


TARGETS = {
    "llama": fetch_llama,
    "llm": fetch_llm,
    "whisper": fetch_whisper,
    "embed": fetch_embed,
    "voices": fetch_voices,
    "vlm": fetch_vlm,
}
DEFAULT_TARGETS = ("llama", "llm", "whisper", "embed", "voices")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch models and binaries into the repo")
    ap.add_argument(
        "targets", nargs="*", default=["all"],
        help=f"any of: {', '.join(TARGETS)}, or 'all' ({', '.join(DEFAULT_TARGETS)})",
    )
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true", help="show targets and exit")
    args = ap.parse_args(argv)

    if args.list:
        for name, fn in TARGETS.items():
            doc = (fn.__doc__ or "").strip().splitlines()
            print(f"{name:8s} {doc[0] if doc else ''}")
        return 0

    paths.ensure_dirs()
    targets = DEFAULT_TARGETS if "all" in args.targets else args.targets
    unknown = [t for t in targets if t not in TARGETS]
    if unknown:
        ap.error(f"unknown target(s): {unknown}. Valid: {sorted(TARGETS)}")

    for name in targets:
        TARGETS[name](force=args.force)
        print()
    print("Done. Everything lives under ./models and ./vendor.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
