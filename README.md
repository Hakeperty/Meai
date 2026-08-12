# meai — local Swedish meeting transcription and Q&A

Takes an audio recording of a Swedish meeting (1–4 hours), produces a
speaker-separated corrected transcript, ingests the supporting documents, and
then lets you have a conversation with a local LLM about the meeting and those
documents.

**Nothing leaves the machine.** No cloud APIs at inference time. The only
network access is downloading model weights once, into this folder.

This is a batch tool. It runs after the meeting, not during it. Slow is fine;
wrong is not.

> **[INSTRUCTIONS.md](INSTRUCTIONS.md)** — full operator guide: requirements,
> memory limits, Docker, measured test results and timings, troubleshooting.
> **[docs/quality.md](docs/quality.md)** — where the local model tops out, measured.
> **[docs/vram.md](docs/vram.md)** — the arithmetic behind fitting this in 6 GB.

---

## The constraint that shapes everything

| | Dev machine | **Target machine — the one that matters** |
|---|---|---|
| GPU | RTX 5070 Ti, 16 GB | **GTX 1660 Super, 6 GB** |
| Architecture | Blackwell, sm_120 | **Turing, sm_75, no Tensor Cores** |
| System RAM | 32 GB | 32 GB |

Every model, quantisation level and context size here is chosen to fit 6 GB.
`target_1660s` is the default profile for every command and every test — you
have to go out of your way to run anything else. The dev profile exists to make
iteration faster and is explicitly **not** a validation target; a green run
under `dev_5070ti` says nothing about the 1660 Super.

To get dev-card speed while still enforcing the real ceiling:

```powershell
meai run recording.wav --profile dev_5070ti --simulate-6gb
```

which caps the CUDA allocator at the target budget so an over-budget stage
fails here instead of on the target machine.

System RAM is the headroom that makes an 8B model viable at all: `n_gpu_layers`
splits the model between VRAM and RAM. See [docs/vram.md](docs/vram.md) for the
arithmetic.

---

## Everything lives in this folder

Model weights, llama.cpp binaries, piper voices, HuggingFace and torch caches,
the virtualenv, and all pipeline output are inside the repo. Nothing is written
to `~/.cache`, `%LOCALAPPDATA%` or any other machine-wide location.

```
models/          model weights           ~7 GB
  hf/              KB-Whisper, embeddings (HF cache, redirected here)
  llm/             Qwen3-8B-Q4_K_M.gguf
  vlm/             optional vision model
vendor/
  llama.cpp/       llama-server.exe + CUDA runtime DLLs
  piper-voices/    Swedish TTS voices (test fixtures only)
  uv-cache/        wheel cache — safe to delete, excluded from packaging
data/
  fixtures/        generated test material
  work/            pipeline output
  index/           documents.db (sqlite-vec)
  logs/            run logs, VRAM measurements
```

So: **zip it and send it**, or **delete the folder** and every byte is
reclaimed. Both are supported first-class:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\package.ps1            # full zip, models included
powershell -ExecutionPolicy Bypass -File scripts\package.ps1 -NoModels  # small code-only zip
powershell -ExecutionPolicy Bypass -File scripts\clean.ps1 -Cache       # reclaim the wheel cache
powershell -ExecutionPolicy Bypass -File scripts\clean.ps1 -All -Force  # back to source only
```

The virtualenv is deliberately excluded from the zip — it hard-codes absolute
paths and would not work on another machine. The reviewer runs `setup.ps1`,
which finds the models already present and only builds the environment.

---

## Setup

Requires [uv](https://docs.astral.sh/uv/), an NVIDIA driver, and `ffmpeg` on
PATH for audio formats other than WAV.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
```

That creates `.venv`, installs dependencies, downloads ~7 GB of models and the
llama.cpp CUDA build, generates the test fixtures, and runs the checks. Then:

```powershell
.\.venv\Scripts\meai.exe doctor
```

Downloads can also be driven directly:

```powershell
.\.venv\Scripts\python.exe -m meai.tools.fetch --list
.\.venv\Scripts\python.exe -m meai.tools.fetch llm whisper
```

### Diarization needs a HuggingFace token

pyannote's pretrained pipeline is gated. Stage 2 — and only stage 2 — needs one.

1. Create a read token at <https://huggingface.co/settings/tokens>
2. Accept the conditions on **both** model pages while logged in:
   - <https://huggingface.co/pyannote/speaker-diarization-3.1>
   - <https://huggingface.co/pyannote/segmentation-3.0>
3. `$env:HF_TOKEN = "hf_..."`

The token is used once, to download weights into `models/hf/`. Inference is
local. Without it, stage 2 exits with a clear message and `meai run
--skip-diarize` produces a transcript with no speaker labels.

---

## Usage

```powershell
# everything, end to end
meai run recording.wav --docs .\documents

# or one stage at a time — each writes JSON the next one reads
meai transcribe recording.wav
meai diarize
meai correct
meai ingest .\documents
meai index
meai chat
```

The orchestrator runs each stage as a **separate process**. That is not
tidiness: CUDA does not return VRAM to the driver until the owning process
exits, so on a 6 GB card the only reliable way to unload a model is to end the
process holding it.

```
audio.wav
  ↓ [1] transcribe   KB-Whisper medium int8 via faster-whisper   → raw_transcript.json
  ↓ [2] diarize      pyannote 3.1, word-level alignment          → diarized.json
  ↓ [3] correct      Qwen3-8B Q4, validated line rewrites        → transcript_final.md + corrections.md
  ↓ [4] ingest       PyMuPDF / pandas, optional VLM for charts   → documents.json + docs/*.txt
  ↓ [5] index        multilingual-e5-base → sqlite-vec           → data/index/documents.db
  ↓ [6] chat         persistent llama-server, transcript cached  → interactive Q&A
```

### Chatting

```
> Vilket beslut fattades om lanseringen?
Lanseringen flyttades till tredje kvartalet. (Talare 1, 00:02:02)

> Hur många aktiva kunder hade vi vid utgången av fjärde kvartalet?
Vid utgången av fjärde kvartalet hade vi 1 240 aktiva kunder.
(Källa: kvartalsrapport_q4.pdf, s. 3)

> Vad kostade flygbiljetterna till Tokyo?
Det framgår inte av materialet.
```

Commands: `/debug` (show retrieved chunks per query), `/reset`, `/stats`, `/quit`.

**The transcript is always in context in full; documents are retrieved.** That
split is deliberate. Nuanced recall of what people actually said needs the whole
meeting present, not keyword-matched fragments of it. Documents are retrieved on
demand so memory stays flat as they accumulate.

---

## Measured performance

RTX 5070 Ti, `target_1660s` profile, 4m26s of Swedish audio, 3 speakers,
4 documents. These are numbers from this repo's own runs, not estimates:

| Stage | Wall time | Peak VRAM | Budget |
|---|---|---|---|
| 1 transcribe | 17 s (15.4× realtime) | 1 389 MB | 3 400 MB |
| 2 diarize | *not measured — needs HF token* | — | 2 600 MB |
| 3 correct | 142 s | 2 310 MB | 5 200 MB |
| 4 ingest (no VLM) | 1 s | 0 | — |
| 5 index | 17 s | 8 MB | 0 |
| 6 chat — prefill | 1.6 s / 2 146 tokens | 2 340 MB | 5 400 MB |
| 6 chat — per answer | 2–23 s | (same server) | |

### Projected for the GTX 1660 Super

Not measured — I do not have the card. Stated as projections with their basis,
because a table that silently mixes measurements and guesses is worse than no
table.

| Stage | Basis | Expectation |
|---|---|---|
| 1 transcribe | same int8 weights; TU116 has no Tensor Cores, so int8 GEMM runs on CUDA cores | ~3–5× realtime; VRAM unchanged (~1.4 GB) |
| 3 correct | 20/36 layers on GPU, rest in RAM | 4–8× slower than above |
| 6 chat prefill | RAM-offloaded layers dominate | ~2–5 min for a 20k-token meeting, **once** |
| 6 chat answers | cached prefix; only new tokens processed | 10–40 s per answer |

VRAM figures should carry over almost exactly — the weights and context sizes
are identical between profiles. Throughput will not.

**Long meetings do not cost more VRAM in stage 1.** Whisper works on fixed 30 s
windows, so a 4-hour file costs what a 4-minute one costs. This is asserted, not
assumed: `tests/test_vram_scaling.py` transcribes a 4× concatenation and fails
if peak VRAM grows.

---

## Answer quality

Three properties are enforced and tested:

1. **Citations by default.** Meeting claims cite `(Talare X, hh:mm:ss)`; document
   claims cite the filename and page or sheet. The system prompt forbids
   "Dokument 1" style references — a number cannot be looked up later.
2. **Refusal over invention.** Questions the materials cannot answer return
   *"Det framgår inte av materialet."* `tests/test_chat.py` asserts this, and
   additionally asserts a refusal contains no invented figures.
3. **Retrieval is inspectable.** `/debug` or `chat.debug_retrieval: true` logs
   every retrieved chunk with its distance, so you can see what the model was
   shown when an answer looks wrong.

The correction pass treats the LLM's output as a *proposal*. Each proposed line
must survive three checks before replacing the original — the line came back,
every figure in it is unchanged, and it was not summarised or padded. A rejected
proposal keeps the original and is written to `corrections.md` with the reason.
Leaving a typo in beats silently changing what someone said.

**Where this tops out, honestly:** [docs/quality.md](docs/quality.md). Short
version — the 8B model is reliable at extraction, citation and refusal, weaker
at synthesis across several documents, and provably blind to one class of
Swedish spelling error.

---

## Testing

There is no real meeting recording to test against, so the repo generates one:
a 4m26s three-speaker Swedish conversation synthesised with piper from a
ground-truth script containing a decision, a disagreement, a deadline, figures,
and a reference to an attached document. Supporting documents (PDF, xlsx, CSV,
a chart image with no underlying text, and an unreadable file) are generated
too.

```powershell
meai fixtures                                  # regenerate everything
.\.venv\Scripts\python.exe -m pytest -q        # everything available
.\.venv\Scripts\python.exe -m pytest -q -m "not slow"   # fast logic only, seconds
```

Slow tests **skip** rather than fail when a prerequisite is genuinely absent
(no GGUF, no HF token), because "not set up yet" and "broken" deserve different
colours.

What is asserted:

| Test | Assertion |
|---|---|
| transcription | WER ≤ 15 % against ground truth (measured 9.7 %) |
| transcription | word timestamps present; key figures survive |
| diarization | correct speaker count; consecutive turns merged |
| correction | typos and särskrivning repaired, per error class |
| correction | every figure unchanged; protected phrases intact |
| correction | does not increase WER on real ASR output (9.7 % → 8.7 %) |
| ingestion | every format read; unreadable files logged, not fatal |
| retrieval | the answer's document ranks **first** for its question |
| chat | document answers correct **and cited to that document** |
| chat | unanswerable questions refused, with no invented figures |
| chat | transcript prefilled once; follow-ups reuse the cache |
| VRAM | no stage exceeds the 6 GB target budget |
| scaling | 4× longer audio does not increase transcription VRAM |

---

## Known limitations

- **Crosstalk and more than ~6 speakers.** Diarization accuracy drops sharply
  when people talk over each other, and past six speakers the clustering starts
  merging voices. The pipeline warns when it detects more than six.
- **Speaker names.** v1 labels speakers `Speaker 1`, `Speaker 2`. Drop a
  `data/work/speaker_names.json` (`{"SPEAKER_00": "Anna"}`) and every downstream
  stage and citation picks the names up; deriving them from voice enrollment is
  not implemented.
- **Meetings longer than the context window.** A ~4-hour meeting is roughly
  35–45k tokens. At the default 32k context, `meai chat` refuses to start and
  tells you the options rather than silently truncating your meeting.
- **Multi-document synthesis.** An 8B model answers "what does document X say
  about Y" well and "reconcile these four documents and the meeting" poorly.
- **Doubled-consonant spelling errors** are not corrected — the model cannot
  perceive them. See [docs/quality.md](docs/quality.md).
- **The VLM path is off by default** on the 6 GB profile. Turn it on only for
  charts whose numbers exist nowhere as text; if a spreadsheet exists, parsing
  it beats reading a picture of it.
- **VRAM attribution on Windows.** NVML usually cannot report per-process VRAM
  under WDDM, so measurements fall back to device-delta. Close other GPU
  applications before trusting a budget number.

---

## Layout

```
src/meai/
  paths.py        repo-anchored paths; redirects every cache in-folder
  config.py       profile loading, strict about unknown keys
  vram.py         measurement, budget enforcement, 6 GB simulation
  prompts.py      every prompt in one place
  schema.py       the JSON contracts between stages
  cli.py          `meai` entry point and orchestrator
  stages/         transcribe, diarize, correct, ingest, index, chat
  llama/          llama-server lifecycle, prompt cache, chat templates, VLM
  rag/            embeddings and the sqlite-vec store
  fixtures/       ground-truth script and fixture generators
  tools/fetch.py  downloads
profiles/         target_1660s.yaml (default), dev_5070ti.yaml
tests/            fast logic tests + model-backed stage tests
docs/             quality.md, vram.md
scripts/          setup.ps1, clean.ps1, package.ps1
```
