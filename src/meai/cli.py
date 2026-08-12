"""``meai`` — one entry point for every stage plus the orchestrator.

    meai run <audio> --docs <folder>   # all six stages, end to end
    meai transcribe <audio>            # one stage at a time
    meai chat                          # talk to the finished meeting
    meai doctor                        # is this machine set up correctly?
    meai fixtures                      # regenerate the test material

The orchestrator runs each stage as a **separate process**. That is not
tidiness: CUDA does not hand VRAM back to the driver until the owning process
exits, so on a 6 GB card the only reliable way to unload a model is to end the
process holding it. Importing the stages and calling them in sequence would
work fine on a 16 GB dev card and then run out of memory on the target.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

from . import paths
from .config import DEFAULT_PROFILE, load as load_config
from .paths import FIXTURES, INDEX_DIR, WORK, rel

STAGE_MODULES = {
    "transcribe": "meai.stages.transcribe",
    "diarize": "meai.stages.diarize",
    "correct": "meai.stages.correct",
    "ingest": "meai.stages.ingest",
    "index": "meai.stages.index",
    "chat": "meai.stages.chat",
}


def _run_stage(module: str, args: list[str], profile: str | None, simulate: bool) -> int:
    """Run one stage in a fresh interpreter so its VRAM is released on exit."""
    cmd = [sys.executable, "-m", module, *args]
    if profile:
        cmd += ["--profile", profile]
    if simulate:
        cmd += ["--simulate-6gb"]
    print(f"\n$ {' '.join(str(c) for c in cmd[2:])}", flush=True)
    return subprocess.run(cmd, cwd=str(paths.ROOT)).returncode


# --------------------------------------------------------------------------
# Orchestrator
# --------------------------------------------------------------------------


def cmd_run(args: argparse.Namespace) -> int:
    audio = Path(args.audio).resolve()
    if not audio.exists():
        print(f"Audio file not found: {audio}")
        return 1

    profile = args.profile or DEFAULT_PROFILE
    started = time.perf_counter()
    print(f"=== meai pipeline — profile {profile} ===")
    print(f"    audio: {rel(audio)}")
    if args.docs:
        print(f"    docs : {rel(Path(args.docs))}")

    steps: list[tuple[str, str, list[str]]] = [
        ("transcribe", STAGE_MODULES["transcribe"], [str(audio)]),
    ]
    if not args.skip_diarize:
        steps.append(("diarize", STAGE_MODULES["diarize"], [str(WORK / "raw_transcript.json")]))
    if not args.skip_correct:
        source = WORK / ("diarized.json" if not args.skip_diarize else "raw_transcript.json")
        steps.append(("correct", STAGE_MODULES["correct"], [str(source)]))
    if args.docs:
        steps.append(("ingest", STAGE_MODULES["ingest"], [str(Path(args.docs).resolve())]))
        steps.append(("index", STAGE_MODULES["index"], [str(WORK / "documents.json")]))

    for name, module, stage_args in steps:
        code = _run_stage(module, stage_args, args.profile, args.simulate_6gb)
        if code != 0:
            print(f"\n!! stage {name!r} failed (exit {code}). Stopping.")
            if name == "diarize" and code == 2:
                print("   Set HF_TOKEN, or re-run with --skip-diarize to continue "
                      "without speaker labels.")
            return code

    elapsed = time.perf_counter() - started
    print(f"\n=== done in {elapsed / 60:.1f} min ===")
    transcript = _ensure_transcript_markdown()
    print(f"    transcript: {rel(transcript)}")
    if args.docs:
        print(f"    index     : {rel(INDEX_DIR / 'documents.db')}")
    print(f"\nNow talk to it:\n    meai chat" + (f" --profile {args.profile}" if args.profile else ""))
    return 0


def _ensure_transcript_markdown() -> Path:
    """Guarantee stage 6 has something to read.

    With both --skip-diarize and --skip-correct, stages 2 and 3 never write
    their markdown, so `meai chat` would fail with "no transcript" after an
    apparently successful run. Fall back to rendering stage 1's output.
    """
    for name in ("transcript_final.md", "transcript_diarized.md"):
        candidate = WORK / name
        if candidate.exists():
            return candidate

    raw_path = WORK / "raw_transcript.json"
    if not raw_path.exists():
        return WORK / "transcript_final.md"

    from .schema import RawTranscript, timestamp

    raw = RawTranscript.load(raw_path)
    lines = ["# Mötestranskript (utan talaridentifiering)", ""]
    lines += [
        f"**Talare** [{timestamp(s.start)}]: {s.text.strip()}\n"
        for s in raw.segments if s.text.strip()
    ]
    out = WORK / "transcript_final.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"    (no diarization or correction ran — wrote {rel(out)} from stage 1)")
    return out


# --------------------------------------------------------------------------
# Doctor
# --------------------------------------------------------------------------


def cmd_doctor(args: argparse.Namespace) -> int:
    from .llama.server import which_llama_server
    from .stages.diarize import hf_token
    from .vram import device_name, device_total_mb

    cfg = load_config(args.profile)
    ok = True

    def check(label: str, passed: bool, detail: str = "") -> None:
        nonlocal ok
        mark = "PASS" if passed else "FAIL"
        print(f"  [{mark}] {label}" + (f" — {detail}" if detail else ""))
        ok = ok and passed

    print(f"=== meai doctor — profile {cfg.name} ===\n")
    print("Environment")
    print(f"  python      {sys.version.split()[0]}")
    print(f"  repo root   {paths.ROOT}")

    try:
        import torch

        cuda = torch.cuda.is_available()
        check("CUDA available", cuda,
              f"{device_name(cfg.cuda_device)}, {device_total_mb(cfg.cuda_device):.0f} MB"
              if cuda else "torch cannot see a GPU")
        if cuda:
            archs = torch.cuda.get_arch_list()
            check("Turing (sm_75) kernels present", "sm_75" in archs,
                  "the GTX 1660 Super target needs these")
            total = device_total_mb(cfg.cuda_device)
            if total and total > cfg.vram_budget_mb * 1.5:
                print(f"  [note] this card has {total:.0f} MB — more than the "
                      f"{cfg.vram_budget_mb} MB target. Use --simulate-6gb to "
                      f"enforce the real ceiling.")
    except ImportError:
        check("torch installed", False, "run scripts/setup.ps1")

    try:
        import ctranslate2

        check("CTranslate2 CUDA support", "cuda" in str(ctranslate2.get_supported_compute_types("cuda")).lower()
              or bool(ctranslate2.get_cuda_device_count()),
              f"{ctranslate2.get_cuda_device_count()} CUDA device(s)")
    except Exception as exc:
        check("CTranslate2 usable", False, str(exc))

    print("\nModels and binaries")
    server = which_llama_server()
    check("llama-server", server is not None, rel(server) if server else "python -m meai.tools.fetch llama")
    for label, target in (
        ("chat/correction GGUF", cfg.resolve(cfg.chat.llm.model_file)),
        ("index database", INDEX_DIR / "documents.db"),
    ):
        check(label, target.exists(), rel(target))
    whisper_dir = paths.HF_CACHE / "hub" / f"models--{cfg.transcribe.model.replace('/', '--')}"
    check("KB-Whisper weights", whisper_dir.exists(),
          rel(whisper_dir) if whisper_dir.exists() else "python -m meai.tools.fetch whisper")
    if cfg.ingest.vlm.enabled:
        check("VLM weights", cfg.resolve(cfg.ingest.vlm.model_file).exists(),
              "python -m meai.tools.fetch vlm")

    print("\nSystem RAM")
    from .sysinfo import estimate_host_ram_mb, memory_report, model_file_mb, recommend_n_gpu_layers

    memory = memory_report()
    print(f"  {memory.summary()}")
    gguf = cfg.resolve(cfg.chat.llm.model_file)
    model_mb = model_file_mb(gguf)
    if model_mb:
        for label, llm in (("correct", cfg.correct.llm), ("chat", cfg.chat.llm)):
            needed = estimate_host_ram_mb(
                model_mb, llm.n_gpu_layers, llm.ctx_size,
                kv_quantised=llm.cache_type_k.startswith("q"),
            )
            fits = needed <= memory.usable_mb
            check(
                f"RAM for stage '{label}' (ngl={llm.n_gpu_layers}, ctx={llm.ctx_size})",
                fits,
                f"needs ~{needed / 1024:.1f} GB of the {memory.usable_mb / 1024:.1f} GB usable",
            )
            if not fits:
                suggestion = recommend_n_gpu_layers(
                    model_mb, cfg.vram_budget_mb, memory.usable_mb, llm.ctx_size,
                    kv_quantised=llm.cache_type_k.startswith("q"),
                )
                print(f"         -> raise n_gpu_layers to {suggestion} (moves weight "
                      f"off the CPU), or give the container more memory")
        if memory.in_container:
            print("  [note] running under a cgroup memory limit. llama.cpp is "
                  "OOM-killed with exit 137 and no message when it runs out — "
                  "see INSTRUCTIONS.md 'Memory requirements'.")

    print("\nOptional")
    token = hf_token()
    print(f"  [{'PASS' if token else 'SKIP'}] HF_TOKEN "
          f"{'set — diarization available' if token else 'not set — stage 2 will not run'}")

    print("\nDisk")
    for label, target in (("models/", paths.MODELS), ("vendor/", paths.VENDOR), ("data/", paths.DATA)):
        size = _dir_size(target)
        print(f"  {label:9s} {size / 1024**3:6.2f} GB")

    print("\n" + ("All required checks passed." if ok else "Some checks failed — see above."))
    return 0 if ok else 1


def _dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


# --------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------


def cmd_fixtures(args: argparse.Namespace) -> int:
    from .fixtures import make_audio, make_diarized, make_docs

    paths.ensure_dirs()
    if not args.docs_only:
        make_audio.build(FIXTURES, repeat=1)
        make_diarized.build(with_errors=False)
        make_diarized.build(with_errors=True)
    if not args.audio_only:
        make_docs.build()
    print("\nFixtures ready in " + rel(FIXTURES))
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    from .tools import fetch

    argv = list(args.targets)
    if args.force:
        argv.append("--force")
    if args.list:
        argv.append("--list")
    return fetch.main(argv)


def cmd_clean(args: argparse.Namespace) -> int:
    targets: list[Path] = [WORK, INDEX_DIR, paths.LOGS, paths.SLOT_CACHE]
    if args.all:
        targets += [paths.MODELS, paths.VENDOR, FIXTURES]
    total = sum(_dir_size(t) for t in targets)
    print("Will delete:")
    for target in targets:
        if target.exists():
            print(f"  {rel(target):20s} {_dir_size(target) / 1024**3:6.2f} GB")
    print(f"  {'total':20s} {total / 1024**3:6.2f} GB")
    if not args.yes:
        reply = input("\nProceed? [y/N] ").strip().lower()
        if reply != "y":
            print("Nothing deleted.")
            return 1
    for target in targets:
        shutil.rmtree(target, ignore_errors=True)
    paths.ensure_dirs()
    print("Done.")
    return 0


# --------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="meai",
        description="Fully local Swedish meeting transcription and Q&A",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--profile", default=None,
                    help=f"hardware profile (default: {DEFAULT_PROFILE})")
    sub = ap.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the whole pipeline")
    run.add_argument("audio", type=Path)
    run.add_argument("--docs", type=Path, default=None, help="folder of supporting documents")
    run.add_argument("--skip-diarize", action="store_true", help="no speaker labels (no HF token needed)")
    run.add_argument("--skip-correct", action="store_true", help="skip the LLM correction pass")
    run.add_argument("--simulate-6gb", action="store_true")
    run.set_defaults(func=cmd_run)

    doctor = sub.add_parser("doctor", help="check this machine's setup")
    doctor.set_defaults(func=cmd_doctor)

    fetch = sub.add_parser("fetch", help="download models and binaries into ./models and ./vendor")
    fetch.add_argument("targets", nargs="*", default=["all"])
    fetch.add_argument("--force", action="store_true")
    fetch.add_argument("--list", action="store_true")
    fetch.set_defaults(func=cmd_fetch)

    fixtures = sub.add_parser("fixtures", help="regenerate the test material")
    fixtures.add_argument("--audio-only", action="store_true")
    fixtures.add_argument("--docs-only", action="store_true")
    fixtures.set_defaults(func=cmd_fixtures)

    clean = sub.add_parser("clean", help="delete generated data (and models with --all)")
    clean.add_argument("--all", action="store_true", help="also delete models/ and vendor/")
    clean.add_argument("--yes", "-y", action="store_true")
    clean.set_defaults(func=cmd_clean)

    # Every stage is also a subcommand, forwarding to its own module.
    for name, module in STAGE_MODULES.items():
        parser = sub.add_parser(name, help=f"stage: {name}", add_help=False)
        parser.set_defaults(stage_module=module)

    args, extra = ap.parse_known_args(argv)
    paths.ensure_dirs()

    if getattr(args, "stage_module", None):
        forward = list(extra)
        if args.profile and "--profile" not in forward:
            forward += ["--profile", args.profile]
        return subprocess.run(
            [sys.executable, "-m", args.stage_module, *forward], cwd=str(paths.ROOT)
        ).returncode

    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
