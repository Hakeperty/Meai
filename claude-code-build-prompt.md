# Build Prompt: Local Swedish Meeting Transcription & Q&A Pipeline

Copy everything below the line into Claude Code as your initial instruction.

---

## Project

Build a **fully local** pipeline that takes an audio recording of a Swedish meeting (1–4 hours), produces a speaker-separated corrected transcript, ingests supporting documents, and then lets me have a conversation with an LLM about the meeting and those documents.

No cloud APIs. Everything runs on my own hardware. This is a **batch/offline** tool — it runs after the meeting ends, not live. Slow is acceptable; wrong is not.

## Hardware constraints — read this carefully, it drives every design decision

| | Dev machine | **Target machine (what actually matters)** |
|---|---|---|
| GPU | RTX 5070 Ti, 16GB VRAM | **GTX 1660 Super, 6GB VRAM** |
| Arch | Blackwell | **Turing, compute capability 7.5, NO Tensor Cores** |
| System RAM | 32GB | 32GB |

**Design for the 1660 Super's 6GB from day one.** The 5070 Ti is a stopwatch for faster iteration, NOT a safety net. Do not choose a model, quantization level, or context size that only fits because the dev card has 10GB spare. If it only works on 16GB, it does not work for this project.

Because the target is Turing without Tensor Cores, verify the stack uses CUDA-core code paths: faster-whisper (CTranslate2), llama.cpp/GGUF, and pyannote/PyTorch all support Turing — confirm with a smoke test, don't assume.

Use **system RAM offload** (llama.cpp `--n-gpu-layers`) to run larger LLMs and larger context than 6GB VRAM alone allows. 32GB RAM is the headroom.

## Architecture — sequential stages, not concurrent

Critical: on 6GB, models must **not** be loaded simultaneously. Each stage runs in a process that **fully exits** before the next starts — CUDA memory is not released until process termination, so don't just idle a model, kill it.

```
audio.wav
  ↓ [1] transcribe   (KB-Whisper via faster-whisper, int8)     → raw_transcript.json (with timestamps)
  ↓ [2] diarize      (pyannote.audio / WhisperX alignment)     → diarized.json (SPEAKER_00/01/02 + paragraphs)
  ↓ [3] correct      (small LLM, Q4)                           → transcript_final.md
  ↓ [4] ingest docs  (PDF/xlsx text extraction; VLM for charts) → docs/*.txt
  ↓ [5] index        (embeddings → local vector store)          → index/
  ↓ [6] chat server  (persistent llama-server, context cached)  → interactive Q&A
```

### [1] Transcription
- Model: **KB-Whisper** (KBLab, Swedish-finetuned Whisper — substantially better Swedish WER than stock Whisper-large-v3). Use `medium` for the 6GB target, `large` selectable via config for bigger cards.
- Runtime: **faster-whisper / CTranslate2, int8** (~3GB for medium).
- Whisper processes fixed 30s windows — recording length does NOT increase VRAM. A 4-hour file uses the same VRAM as a 10-minute one. Do not add "context headroom" for long meetings here.
- Output word/segment-level timestamps (needed for diarization alignment).

### [2] Diarization
- **pyannote.audio**, ideally via **WhisperX** for timestamp alignment.
- pyannote clusters voice embeddings across the *whole* recording, so it gives consistent labels (`SPEAKER_00`, `SPEAKER_01`) throughout — not just "the voice changed." Use this.
- Merge consecutive same-speaker segments into paragraphs.
- Render as `**Speaker 1:**` / `**Speaker 2:**` blocks. Real names are out of scope for v1, but leave a hook for optional voice-enrollment name mapping later.
- Note in the README that accuracy degrades with heavy crosstalk / >6 speakers.
- pyannote needs a HuggingFace token for the pretrained pipeline — read from env var, document it, fail with a clear message if missing.

### [3] Correction pass
- Small LLM (8B-class Q4_K_M, ~5GB, or 4B if needed) via llama.cpp/Ollama.
- **Temperature 0.2–0.3.** Strict prompt: *fix spelling, punctuation, and obvious transcription errors ONLY. Do not rephrase, do not summarize, do not change meaning, do not remove filler that changes tone.* Otherwise it will "helpfully" rewrite and silently alter what people said.
- Process in overlapping chunks; preserve speaker labels and timestamps exactly.
- Write a diff/log of what changed so I can audit it.

### [4] Document ingestion
- PDFs → text via PyMuPDF or pdfplumber (CPU, no GPU).
- Spreadsheets/CSV → parse the **underlying data directly**; far better than reading a rendered chart.
- Chart/graph images with no source data → caption via a small vision-language model (Qwen2-VL / MiniCPM-V class) as a **separate sequential model load**, output to text. Make this step optional/skippable via config since it's the heaviest part on 6GB.
- Accept a folder of mixed files; log anything it can't handle rather than crashing.

### [5] Indexing / RAG
- Embed document chunks into a local vector store (Chroma or sqlite-vec — must be embeddable, no server dependency).
- **Split responsibility deliberately:**
  - **Meeting transcript → always fully in context.** I want nuanced recall of the actual meeting; don't retrieve it piecemeal.
  - **Attached documents → RAG, retrieved on demand.** Keeps memory flat as documents accumulate.

### [6] Persistent chat
- Run as a **persistent server** (`llama-server` from llama.cpp, or Ollama keep-alive). Load the transcript context **once** and cache it.
- Do NOT re-prefill the whole meeting on every question. First response after load will be slow (one-time prefill); follow-ups must be fast off the cache. This is the single most important performance decision in the project — get it right.
- Model: 8B–13B GGUF Q4 with RAM offload; make layer split configurable.

## Answer quality requirements — non-negotiable

RAG retrieval failure is the main accuracy risk, not VRAM. If retrieval grabs the wrong chunk, the model will answer confidently and wrongly.

1. **Citations by default.** Every answer references which speaker/timestamp or which document+page it came from. Trust but verify.
2. **Refuse to guess.** System prompt: *answer only from the provided transcript and retrieved documents; if the answer is not present, say explicitly that it is not in the materials.* Without this, any LLM fills gaps with plausible invention.
3. Log retrieved chunks per query (debug mode) so I can see what it actually looked at.

## Config structure

Identical pipeline code, two hardware profiles:

```
profiles/
  dev_5070ti.yaml     # same models as target — faster iteration only
  target_1660s.yaml    # THE REAL CONSTRAINT — default for all testing
```

Config covers: model names, quant levels, `n_gpu_layers`, context size, VLM on/off, chunk sizes.

Default to `target_1660s.yaml` even on the dev machine. Also add a way to **simulate the 6GB ceiling on the dev card** (e.g. `torch.cuda.set_per_process_memory_fraction`, capped `n_gpu_layers`) so the constraint is enforced by the tooling, not by my discipline.

## Testing — build the fixtures yourself

I don't have real test material ready. Generate it:

1. **Synthetic Swedish meeting audio.** Create a short (~5–10 min) multi-speaker Swedish audio file with distinct voices and a known ground-truth script covering: a decision, a disagreement, a deadline, a number/figure, and a reference to an attached document. Use local TTS (e.g. piper with Swedish voices) with different voices per speaker. Keep the ground-truth text in the repo.
2. **Test documents.** Generate 3–4 supporting files: a PDF with a few pages of Swedish text containing specific findable facts, a spreadsheet with numbers referenced in the meeting, and a chart image whose data is NOT available as text (to exercise the VLM path).
3. **Assertion-based tests, not vibes:**
   - Transcription: WER against ground truth, below a documented threshold.
   - Diarization: correct speaker count; consecutive same-speaker merging works.
   - Correction: known injected misspellings fixed AND meaning-preserving (assert key phrases/numbers unchanged).
   - RAG: a question whose answer exists only in the PDF returns the correct fact **with a citation to that PDF**.
   - Refusal: a question whose answer exists nowhere returns "not in the materials" and does NOT invent an answer. This test is as important as the positive ones.
   - Chat caching: assert follow-up query latency is materially lower than the first.
4. **VRAM instrumentation.** Log peak VRAM per stage. A test must fail if any stage exceeds the 6GB target budget.
5. Also run a scaling sanity check that a long file doesn't blow up transcription VRAM (concatenate the test audio several times).

## Deliverables

- Working pipeline, runnable end-to-end with one command per stage plus an orchestrator script.
- `README.md`: setup, HF token, model downloads, per-stage runtime and VRAM on both profiles, known limitations (crosstalk, >6 speakers, multi-document synthesis ceiling on small models).
- Test suite with the generated fixtures committed.
- A short honest note on where the local 8–13B model's answer quality tops out, and where I'd want to route text-only queries to a cloud model if I ever choose to.

## Working style

Ask me before making a choice that meaningfully changes the architecture (swapping the vector store, changing the sequential-loading model, adding a heavy dependency). Otherwise proceed. Build stage by stage with a passing test for each before moving on — do not write the whole pipeline then debug it all at once. Verify each stage on real generated fixtures rather than assuming it works.
