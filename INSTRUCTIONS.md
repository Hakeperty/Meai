# meai — operator instructions

Everything needed to install, run, containerise and judge this system.
For the design rationale see [README.md](README.md);
for measured model quality see [docs/quality.md](docs/quality.md);
for the VRAM arithmetic see [docs/vram.md](docs/vram.md).

**Contents**

1. [What it does](#1-what-it-does)
2. [Requirements](#2-requirements)
3. [Memory requirements](#3-memory-requirements) ← read this before running in Docker
4. [Install natively (Windows)](#4-install-natively-windows)
5. [Install natively (Linux)](#5-install-natively-linux)
6. [Docker](#6-docker)
7. [Running the pipeline](#7-running-the-pipeline)
8. [Chatting with the meeting](#8-chatting-with-the-meeting)
9. [Configuration reference](#9-configuration-reference)
10. [Test results and timings](#10-test-results-and-timings)
11. [Limits](#11-limits)
12. [Troubleshooting](#12-troubleshooting)
13. [Disk usage and cleanup](#13-disk-usage-and-cleanup)

---

## 1. What it does

Audio of a Swedish meeting in, searchable cited answers out. Six stages, each a
separate OS process:

```
audio.wav
  ↓ [1] transcribe   KB-Whisper medium int8 (faster-whisper)   → raw_transcript.json
  ↓ [2] diarize      pyannote 3.1, word-level alignment        → diarized.json
  ↓ [3] correct      Qwen3-8B Q4, validated line rewrites      → transcript_final.md
  ↓ [4] ingest       PyMuPDF / pandas, optional VLM            → documents.json
  ↓ [5] index        multilingual-e5-base → sqlite-vec         → documents.db
  ↓ [6] chat         persistent llama-server, transcript cached → Q&A
```

Nothing leaves the machine at inference time. The only network access is a
one-time model download.

Stages are separate processes on purpose: CUDA does not return VRAM to the
driver until the owning process exits, so on a 6 GB card the only reliable way
to unload a model is to end the process holding it.

---

## 2. Requirements

### Minimum (the target this was built for)

| | |
|---|---|
| GPU | NVIDIA, 6 GB VRAM, compute capability ≥ 7.5 (GTX 1660 Super, RTX 20xx or newer) |
| System RAM | **8 GB free** for the process — see [§3](#3-memory-requirements) |
| Disk | 12 GB (8 GB models, 1.5 GB llama.cpp build, rest working space) |
| Driver | NVIDIA ≥ 550 (CUDA 12.4) — ≥ 570 if you build against CUDA 12.8 |
| OS | Windows 10/11, or Linux with an NVIDIA driver |
| Software | [uv](https://docs.astral.sh/uv/), ffmpeg (only for non-WAV audio) |

Compute capability 7.5 is a hard floor: CTranslate2's int8 path and llama.cpp's
CUDA kernels both need it. Turing (7.5) has **no Tensor Cores** on the TU116 die
used by the 1660 Super — everything still works, on CUDA cores, more slowly.

### Recommended

12 GB system RAM, 8 GB+ VRAM, an SSD. More VRAM mainly buys throughput: you can
raise `n_gpu_layers` and stop paying for the CPU↔GPU split.

### Optional

* **HuggingFace token** — only for stage 2 (speaker diarization). Everything
  else runs without one.
* **Vision model** — only for charts whose numbers appear nowhere as text.
  Off by default; it is the heaviest optional thing on a 6 GB card.

---

## 3. Memory requirements

**This is the section that matters for a Docker server.**

An 8B model does not fit in 6 GB of VRAM. It runs because `n_gpu_layers` splits
it: some layers on the GPU, the rest in **system RAM**. A layer living in system
RAM keeps its KV cache there too. So system RAM is not incidental here — it is
load-bearing, and in a container it is whatever the cgroup allows, not what
`free -g` on the host reports.

### What each stage needs

Measured/derived for the default `target_1660s` profile with
`Qwen3-8B-Q4_K_M` (4.7 GB of weights, 36 layers):

| Stage | VRAM (measured) | System RAM (estimated) | Notes |
|---|---|---|---|
| 1 transcribe | 1 389 MB | ~2.5 GB | flat in recording length |
| 2 diarize | ~2 GB | ~3 GB | needs HF token |
| 3 correct (ngl=20) | 2 222 MB | **~3.8 GB** | 16 of 36 layers on CPU |
| 4 ingest (no VLM) | 0 | ~1 GB | |
| 5 index | 0 | ~1.5 GB | embeddings run on CPU |
| 6 chat (ngl=14, 32k ctx) | 2 340 MB | **~5.7 GB** | 22 of 36 layers on CPU |

Stages never run concurrently, so the requirement is the **maximum**, not the
sum: **~6 GB of usable RAM**, plus headroom. Hence the 8 GB floor.

`meai doctor` computes this for your actual profile, detects a cgroup limit, and
tells you what to change:

```
System RAM
  12.0 GB usable (container limit; host has 64.0 GB)
  [PASS] RAM for stage 'correct' (ngl=20, ctx=8192) — needs ~3.8 GB of the 12.0 GB usable
  [PASS] RAM for stage 'chat' (ngl=14, ctx=32768) — needs ~5.7 GB of the 12.0 GB usable
```

### If the container has less RAM

The trade is direct: **push layers onto the GPU to spend less RAM**, until you
run out of VRAM instead.

| Container RAM | `chat.llm.n_gpu_layers` | `ctx_size` | RAM used | VRAM used |
|---|---|---|---|---|
| 6 GB | 22 | 32768 | ~4.2 GB | ~4.0 GB |
| **8 GB (floor)** | **14** | **32768** | ~5.7 GB | ~2.3 GB (measured) |
| 12 GB (recommended) | 14 | 32768 | ~5.7 GB | ~2.3 GB |
| 16 GB+ | 8 | 65536 | ~9 GB | ~2.5 GB |
| < 6 GB | — | — | not viable; raise the limit | |

Two things to note. First, the shipped default (`n_gpu_layers: 14`) is
deliberately conservative: it measured at 2 340 MB on a 5 600 MB budget, so
there is real headroom to raise it on a 6 GB card for more speed — the cost of
being wrong here is an OOM on someone else's machine, so the default errs low.
Second, dropping `ctx_size` to 16384 halves the KV cache in both RAM and VRAM,
at the cost of only holding roughly a 2-hour meeting in context.

`meai doctor` computes the best split for *your* actual limits and prints a
concrete suggestion when the configured one does not fit.

### The failure mode to recognise

A container that runs out of memory does **not** print an error. The kernel OOM
killer terminates llama-server and you see:

```
llama-server exited with code 137 during startup
```

Exit **137** = SIGKILL = out of memory. It is never a CUDA problem, never a
model problem. Raise the memory limit or raise `n_gpu_layers`.

`docker/entrypoint.sh` warns at startup if the limit is under 8 GB, so you get
told before it happens rather than after.

---

## 4. Install natively (Windows)

```powershell
# 1. uv, if you do not have it
powershell -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. everything else — venv, dependencies, ~8 GB of models, test fixtures
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1

# 3. verify
.\.venv\Scripts\meai.exe doctor
```

Expect 15–40 minutes, almost all of it downloading. Everything lands inside the
project folder — no writes to `%LOCALAPPDATA%` or `~/.cache`.

Optional flags: `-NoModels` (code only), `-NoFixtures`, `-WithVlm`.

---

## 5. Install natively (Linux)

There is no `setup.sh`; the steps are short enough to run directly.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh

cd /path/to/meai
export UV_CACHE_DIR="$PWD/vendor/uv-cache"
export UV_PYTHON_INSTALL_DIR="$PWD/vendor/python"
uv sync --extra fixtures --extra dev

# CTranslate2 dlopens cuDNN/cuBLAS from the wheels in the venv
export LD_LIBRARY_PATH="$(find "$PWD/.venv" -maxdepth 5 -type d -path '*/nvidia/*/lib' | tr '\n' ':')$LD_LIBRARY_PATH"

.venv/bin/meai fetch llm whisper embed voices
```

**llama.cpp must be compiled.** Upstream publishes CUDA binaries for Windows
only; the Linux release assets are CPU, ROCm, Vulkan and SYCL. Either use the
container (§6), which does this for you, or:

```bash
git clone --depth 1 -b b10375 https://github.com/ggml-org/llama.cpp /tmp/llama.cpp
cmake -S /tmp/llama.cpp -B /tmp/llama-build \
      -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/llama-build -j --target llama-server llama-mtmd-cli
cp /tmp/llama-build/bin/llama-server /tmp/llama-build/bin/llama-mtmd-cli vendor/llama.cpp/
```

`CMAKE_CUDA_ARCHITECTURES`: 75 Turing (GTX 1660 Super, RTX 20xx), 86 Ampere
(RTX 30xx), 89 Ada (RTX 40xx), 120 Blackwell (RTX 50xx). Listing one is much
faster to build than listing four.

---

## 6. Docker

### 6.1 Host prerequisites

1. Docker Engine (or Docker Desktop).
2. **NVIDIA Container Toolkit** — without it the container has no GPU and every
   GPU stage fails: <https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/>
3. Host NVIDIA driver ≥ 570 (the image builds against CUDA 12.8). The container
   brings its own CUDA runtime; only the driver comes from the host.

Verify the host is ready:

```bash
docker run --rm --gpus all nvidia/cuda:12.8.1-base-ubuntu24.04 nvidia-smi
```

If that prints your GPU, you are ready. If it does not, no amount of meai
configuration will help.

### 6.2 Build

```bash
git clone https://github.com/Hakeperty/Meai.git
cd Meai
docker build -f docker/Dockerfile -t meai:latest .
```

The build compiles llama.cpp with CUDA (stage 1) and installs the Python
environment (stage 2). **Expect 20–45 minutes**, dominated by compiling CUDA
kernels for four GPU architectures. Narrow it to your own card to cut that
sharply:

```bash
docker build -f docker/Dockerfile --build-arg CUDA_ARCHS=75 -t meai:latest .
```

Resulting image: **~8 GB** (CUDA runtime ~2.5 GB, torch ~4 GB, the rest app and
llama.cpp). Model weights are **not** in the image — 8 GB of GGUF in a layer
makes an image that nobody can pull and that re-versions on every weight change.

Other build args: `CUDA_VERSION` (default 12.8.1), `UBUNTU_VERSION` (24.04),
`LLAMA_BUILD` (the pinned llama.cpp tag, b10375).

### 6.3 First run — download the models

Weights live on the host in `./models` and are mounted in, so they survive image
rebuilds and are downloaded once:

```bash
mkdir -p models data
docker run --rm --gpus all \
  -v "$PWD/models:/app/models" -v "$PWD/data:/app/data" \
  meai:latest fetch all
```

~8 GB. `fetch llama` is a no-op in the container — llama.cpp is already compiled
into the image.

### 6.4 Check the setup

```bash
docker run --rm --gpus all --memory 12g \
  -v "$PWD/models:/app/models" -v "$PWD/data:/app/data" \
  meai:latest doctor
```

This is the command that tells you whether the container has enough memory,
whether the GPU is visible, and whether Turing kernels are present.

### 6.5 Run the pipeline

```bash
mkdir -p data/incoming
cp /path/to/meeting.wav data/incoming/
cp -r /path/to/documents data/incoming/docs

docker run --rm --gpus all --memory 12g \
  -v "$PWD/models:/app/models" -v "$PWD/data:/app/data" \
  -e HF_TOKEN="$HF_TOKEN" \
  meai:latest run /app/data/incoming/meeting.wav --docs /app/data/incoming/docs
```

Then chat (interactive, so `-it`):

```bash
docker run --rm -it --gpus all --memory 12g \
  -v "$PWD/models:/app/models" -v "$PWD/data:/app/data" \
  meai:latest chat
```

### 6.6 With compose

`docker-compose.yml` encodes all of the above:

```bash
docker compose build
docker compose run --rm meai fetch all
docker compose run --rm meai doctor
docker compose run --rm meai run /app/data/incoming/meeting.wav --docs /app/data/incoming/docs
docker compose run --rm -it meai chat
```

Put `HF_TOKEN=hf_...` in a `.env` file beside `docker-compose.yml` for stage 2.
Never commit it.

### 6.7 Container specifics worth knowing

* **`--memory` is system RAM, not VRAM.** See [§3](#3-memory-requirements).
  Setting it too low produces exit 137 with no message.
* **File ownership.** The container writes to `/app/data` as root by default.
  Add `--user $(id -u):$(id -g)` to keep host files owned by you.
* **`--gpus all` is required** even on a single-GPU box; without it the CUDA
  device simply is not there.
* **`--shm-size`** does not need raising — this pipeline uses no torch
  DataLoader workers.
* **Not a network service.** The image runs the CLI. `llama-server` binds
  `127.0.0.1` *inside* the container and is not exposed; the chat REPL talks to
  it over loopback. There is deliberately no exposed port — this is a local
  tool, and publishing an unauthenticated LLM server would be a poor default.
  If you want an HTTP API, wrap `meai.stages.chat.MeetingChat` behind your own
  authenticated service.
* **Rebuilds are cheap for source changes.** Dependencies install in an earlier
  layer, so editing `src/` does not re-download torch.

---

## 7. Running the pipeline

One command:

```bash
meai run recording.wav --docs ./documents
```

Useful flags:

| Flag | Effect |
|---|---|
| `--skip-diarize` | no speaker labels; no HF token needed |
| `--skip-correct` | skip the LLM correction pass (saves most of the runtime) |
| `--profile dev_5070ti` | more layers on the GPU; **not** a validation of the 6 GB target |
| `--simulate-6gb` | enforce the 6 GB ceiling on a bigger card |

Or stage by stage — each reads the previous stage's JSON, so any stage can be
re-run alone:

```bash
meai transcribe recording.wav
meai diarize
meai correct
meai ingest ./documents
meai index
meai chat
```

Outputs land in `data/`:

| File | Contents |
|---|---|
| `data/work/raw_transcript.json` | segments + word timestamps |
| `data/work/diarized.json` | speaker-attributed blocks |
| `data/work/transcript_final.md` | the readable transcript |
| `data/work/corrections.md` | every change the correction pass made or rejected, with reasons |
| `data/work/docs/*.txt` | extracted document text |
| `data/index/documents.db` | the vector index |
| `data/logs/vram.jsonl` | peak VRAM per stage |

---

## 8. Chatting with the meeting

```
> Vilket beslut fattades om lanseringen?
Lanseringen flyttades till tredje kvartalet. (Källa: möte, talare 1, 00:02:02)

> Hur många aktiva kunder hade vi vid utgången av fjärde kvartalet?
Vid utgången av fjärde kvartalet hade vi 1 240 aktiva kunder.
(Källa: kvartalsrapport_q4.pdf, s. 3)

> Vad kostade flygbiljetterna till Tokyo?
Det framgår inte av materialet.
```

Commands: `/debug` (show retrieved chunks and distances), `/reset`, `/stats`,
`/quit`.

The **whole transcript is always in context**; **documents are retrieved**. The
transcript is prefilled into the KV cache once, so the first answer after
startup is slow and every later one is fast. `/stats` shows how many prompt
tokens were actually processed — after the first turn it should be a small
fraction of the total.

One-shot, scriptable:

```bash
meai chat --ask "Vad beslutades om budgeten?" --json
```

---

## 9. Configuration reference

Two profiles in `profiles/`. `target_1660s` is the default for every command and
every test; you have to go out of your way to use the other one.

Settings you are most likely to touch:

| Key | Default | Meaning |
|---|---|---|
| `vram_budget_mb` | 5600 | the ceiling stages are asserted against |
| `enforce_vram_ceiling` | true | fail a stage that exceeds its budget |
| `transcribe.model` | `KBLab/kb-whisper-medium` | `-large` needs > 6 GB |
| `transcribe.compute_type` | `int8` | `float16` is faster on Tensor-Core cards |
| `correct.llm.n_gpu_layers` | 20 | VRAM↔RAM split for stage 3 |
| `correct.chunk_chars` | 3000 | lines per correction request |
| `chat.llm.n_gpu_layers` | 14 | VRAM↔RAM split for stage 6 |
| `chat.llm.ctx_size` | 32768 | how much meeting fits in context |
| `chat.llm.cache_type_k/v` | `q8_0` | KV quantisation; fp16 doubles the cache |
| `index.top_k` | 6 | document chunks retrieved per question |
| `index.embed_device` | `cpu` | keeps stage 5 at zero VRAM |
| `ingest.vlm.enabled` | false | vision captioning for charts |
| `chat.debug_retrieval` | false | log every retrieved chunk |

Unknown keys are a hard error — a typo in `n_gpu_layers` would otherwise
silently fall back to CPU and just look slow.

---

## 10. Test results and timings

All measured on this repo's own fixtures: a generated 4 m 26 s three-speaker
Swedish meeting plus four supporting documents.

**Hardware:** RTX 5070 Ti (16 GB, Blackwell), profile `target_1660s`
— same models, same quantisation, same context sizes as the 6 GB target; only
`n_gpu_layers` differs on the dev profile, which was not used here.

### Suite result

```
59 passed, 4 skipped, 1 xfailed in 598.79s (9m59s)
```

The 4 skips are the two diarization tests (no `HF_TOKEN` in this environment)
and two VRAM-budget tests that skip when no measurements have been recorded yet.
The xfail is the documented doubled-consonant blind spot ([docs/quality.md](docs/quality.md)).

### Stage timings and VRAM

| Stage | Wall time | Peak VRAM | Budget | Notes |
|---|---|---|---|---|
| 1 transcribe | 16–17 s | **1 389 MB** | 3 400 MB | 15.4–16.3× realtime |
| 2 diarize | not measured | — | 2 600 MB | needs HF token |
| 3 correct | 142–197 s | **2 222–2 310 MB** | 5 200 MB | the slow stage |
| 4 ingest (no VLM) | ~1 s | 0 | — | CPU only |
| 5 index | 10–17 s | **0–8 MB** | 0 | CPU embeddings |
| 6 chat — startup + prefill | 1.6 s / 2 146 tokens | **2 340 MB** | 5 400 MB | once per session |
| 6 chat — per answer | 2.3–22.7 s | (same server) | | 12–17 tok/s at ngl=14 |

**End-to-end** (`meai run`, transcribe → correct → ingest → index, each its own
process): **3.8 minutes** for a 4 m 26 s meeting plus 4 documents.

Every stage lands well under the 6 GB budget, so there is headroom to raise
`n_gpu_layers` for speed on the target card.

### Quality results

| Measurement | Result |
|---|---|
| Transcription WER vs ground truth | **9.7 %** (threshold 15 %) |
| WER after correction pass | **8.7 %** (−1.0 point, 6 substitutions fixed) |
| Corrections rejected by the validator | **0** — no bad correction got through |
| Figures altered by correction | **0** |
| Retrieval: correct document ranked #1 | **2 of 2** document questions |
| Document answers correct **and** cited | **2 of 2** |
| Transcript answers with speaker+timestamp citation | **3 of 3** |
| Unanswerable questions refused | **3 of 3**, no invented figures |
| Prompt cache: transcript re-processed after first turn | **no** |

Retrieval distances for the document questions: 0.127 (`kvartalsrapport_q4.pdf`
s. 3) and 0.157 (`budget_2026.xlsx`, blad Budget 2026) — both a clear margin
ahead of the runner-up.

### Reproduce

```bash
meai fixtures
pytest -q                 # everything available (~10 min)
pytest -q -m "not slow"   # fast logic only (~0.2 s, 38 tests)
cat data/logs/vram.jsonl
```

Slow tests **skip** rather than fail when a prerequisite is genuinely missing,
so "not set up yet" and "broken" look different.

### Projected for the GTX 1660 Super

Not measured — I do not have the card. Stated as projections with their basis,
because a table that mixes measurements and guesses silently is worse than none.

| Stage | Expectation | Basis |
|---|---|---|
| 1 transcribe | ~3–5× realtime, VRAM unchanged | same int8 weights; TU116 has no Tensor Cores, so int8 GEMM runs on CUDA cores |
| 3 correct | 4–8× slower than above | 16 of 36 layers on CPU, slower memory bandwidth |
| 6 prefill | ~2–5 min for a 20k-token meeting, **once** | RAM-resident layers dominate |
| 6 answers | 10–40 s each | cached prefix; only new tokens processed |

VRAM figures should carry over almost exactly; throughput will not.

---

## 11. Limits

### Hard limits

* **Compute capability 7.5 minimum.** Pascal (GTX 10xx) and older will not run
  the int8 or CUDA paths.
* **Meeting length is bounded by context.** ~4 hours ≈ 35–45k tokens. At the
  default 32k, `meai chat` **refuses to start** and prints the options rather
  than silently truncating your meeting. Raise `ctx_size` (and lower
  `n_gpu_layers`), or split the recording.
* **Diarization needs a HuggingFace token.** No token, no speaker labels.

### Quality limits

* **Diarization degrades with crosstalk and past ~6 speakers.** The pipeline
  warns above six. Overlapping speech is attributed to whoever dominates.
* **No speaker names.** v1 emits `Speaker 1`, `Speaker 2`. Supply
  `data/work/speaker_names.json` (`{"SPEAKER_00": "Anna"}`) and every downstream
  stage and citation uses the names; deriving them from voice enrollment is not
  implemented.
* **The correction pass is blind to doubled-consonant errors** and has 0–60 %
  recall on injected Swedish spelling errors generally. It improves real ASR
  output (9.7 % → 8.7 % WER) and never corrupts meaning, but it is not a
  substitute for proofreading. Measured in detail, with the fix I would
  recommend, in [docs/quality.md](docs/quality.md).
* **Multi-document synthesis is weak.** An 8B model answers "what does document
  X say about Y" well, and "reconcile these four documents" poorly.
* **Arithmetic over retrieved text is unreliable.** Quoting a figure is fine;
  totalling a column is not.
* **A citation means the model named that source**, not that it read it
  correctly. `/debug` shows what was actually retrieved.

### Operational limits

* **Correction is expensive.** ~2.5 minutes of GPU time per 4½ minutes of audio,
  for about 1 WER point. On a 3-hour meeting on a 1660 Super that is hours. Use
  `--skip-correct` when the transcript is only going to be fed to stage 6.
* **VRAM attribution on Windows is approximate.** NVML usually cannot report
  per-process VRAM under WDDM, so measurements fall back to device-delta. Close
  other GPU applications before trusting a budget number.
* **One model at a time.** Two stages must never run concurrently on a 6 GB
  card. The orchestrator enforces this by using separate processes; the test
  suite enforces it too (`assert_no_model_loaded`).
* **Not multi-tenant.** One meeting is loaded at a time, `llama-server` runs
  with `--parallel 1`, and there is no request queue or auth.

---

## 12. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `llama-server exited with code 137` | out of system RAM (OOM killer) | raise `--memory`, or raise `n_gpu_layers` — see [§3](#3-memory-requirements) |
| `no NVIDIA runtime visible` | container started without `--gpus all`, or no Container Toolkit | see [§6.1](#61-host-prerequisites) |
| `CUDA out of memory` in stage 1 or 2 | another GPU process, or a raised setting | close other GPU apps; check `data/logs/vram.jsonl` |
| `Could not load library libcudnn_ops.so` | CTranslate2 cannot find the wheel-provided cuDNN | set `LD_LIBRARY_PATH` as in [§5](#5-install-natively-linux); the container does it for you |
| pyannote returns `None` / 401 | token set but conditions not accepted | accept on **both** model pages, then retry |
| `unknown config key` | typo in a profile | the loader lists the valid keys |
| `Index was built with ... but the profile says ...` | embedding model changed | `meai index` to rebuild |
| Chat refuses to start, "transcript needs N tokens" | meeting longer than the context | raise `ctx_size`, lower `n_gpu_layers`, or split the recording |
| `UnicodeEncodeError` on Windows | console code page | already handled in `paths.py`; report it if you still see it |
| Answers cite nothing | retrieval found nothing relevant | `/debug` to see distances; check the document was ingested |
| Every answer is "framgår inte av materialet" | index empty or wrong | `meai doctor`, check the chunk count |

---

## 13. Disk usage and cleanup

Everything is inside the project folder. Nothing is written to `~/.cache` or
`%LOCALAPPDATA%`.

| Path | Size | Reclaimable |
|---|---|---|
| `models/` | ~7.7 GB | yes, re-downloadable |
| `vendor/llama.cpp/` | ~1.1 GB | yes, rebuildable |
| `vendor/uv-cache/` | ~6 GB | **yes, safe to delete any time** |
| `.venv/` | ~7 GB | yes, `uv sync` rebuilds |
| `data/` | ~0.3 GB | your transcripts and index |

```powershell
powershell -ExecutionPolicy Bypass -File scripts\clean.ps1            # pipeline output
powershell -ExecutionPolicy Bypass -File scripts\clean.ps1 -Cache     # + wheel cache (~6 GB)
powershell -ExecutionPolicy Bypass -File scripts\clean.ps1 -All -Force # back to source only
```

Or just delete the folder — that is the point of keeping it self-contained.

### Sending it to someone

```powershell
powershell -ExecutionPolicy Bypass -File scripts\package.ps1            # ~8.8 GB, models included
powershell -ExecutionPolicy Bypass -File scripts\package.ps1 -NoModels  # ~10 MB, code only
```

The virtualenv is deliberately excluded — it hard-codes absolute paths and would
not work elsewhere. The recipient runs `scripts/setup.ps1`, which finds the
models already present and only builds the environment.
