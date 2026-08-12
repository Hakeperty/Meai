# Fitting this into 6 GB

The arithmetic behind the numbers in `profiles/target_1660s.yaml`, so you can
change them without guessing.

Card budget: 6144 MB physical, **5600 MB** usable. Windows and the desktop
compositor hold the rest; on a headless Linux box you could reclaim ~400 MB.

---

## The rule that makes the whole design work

**Never load two models at once.** Each stage runs in its own process and exits
before the next begins. This is not tidiness — CUDA does not return VRAM to the
driver until the owning process terminates. Idling a model, calling `del`, even
`torch.cuda.empty_cache()`, does not give the memory back to a *different*
process. Killing the process does.

So the ceiling that matters is the peak of the single heaviest stage, not the
sum of all of them. `tests/test_vram_scaling.py` asserts the two heaviest stages
could *not* coexist, so if someone ever makes them concurrent the test fails
loudly instead of the tool OOMing on a user's machine.

---

## Stage 1 — transcription: ~1 400 MB, and flat in recording length

KB-Whisper medium is 769M parameters. At `int8` the CTranslate2 weights are
about 800 MB, plus encoder activations and beam-search state.

**Measured: 1 389 MB.** Budget set at 3 400 MB, which leaves room for `large`
on a bigger card via the profile.

The important property: **VRAM does not grow with recording length.** Whisper
consumes fixed 30-second windows; a 4-hour file is the same 30 seconds of
activations, four hundred and eighty times. Do not add "context headroom" for
long meetings here. `test_long_audio_does_not_increase_transcription_vram`
transcribes a 4× concatenation and fails if peak VRAM grows.

Note for Turing: the GTX 1660 Super (TU116) has **no Tensor Cores at all**, so
int8 GEMM runs on CUDA cores via cuBLAS. It works — CTranslate2 supports it —
but do not expect the int8 speedup you would see on a card with INT8 tensor
units. Throughput drops; VRAM does not change.

---

## Stages 3 and 6 — the language model

Two costs: weights and KV cache. `n_gpu_layers` controls both, because a layer
kept in system RAM also keeps *its* KV cache in system RAM.

### Weights

`Qwen3-8B-Q4_K_M` is 4.7 GB across 36 layers ≈ **130 MB per layer** on the GPU.

### KV cache

Qwen3-8B uses grouped-query attention: 8 KV heads × 128 dims = 1024 dims for K
and 1024 for V, per layer.

```
per token, per layer, fp16 : 2 × 1024 × 2 bytes        =   4 KiB
per token, all 36 layers   : 4 KiB × 36                = 144 KiB
with cache_type q8_0       : ≈ half                    =  72 KiB
```

At a 32k context that is **2.25 GiB** of KV cache at q8_0 — before any weights.
That is why q8_0 is the default; fp16 would be 4.5 GiB and simply would not fit.

Only offloaded layers keep their KV in VRAM, so the GPU share is
`n_gpu_layers / 36`.

### Putting it together

```
VRAM ≈ (n_gpu_layers × 130 MB) + (2304 MB × n_gpu_layers / 36) + ~300 MB overhead
```

| Profile | ngl | ctx | weights | KV on GPU | predicted | measured |
|---|---|---|---|---|---|---|
| chat, target | 14 | 32768 | 1 820 MB | 896 MB | ~3 000 MB | **2 340 MB** |
| correct, target | 20 | 8192 | 2 600 MB | 320 MB | ~3 200 MB | **2 310 MB** |

Measurements come in under prediction because `Q4_K_M` keeps some tensors at
mixed precision and llama.cpp leaves embedding and output tensors on the CPU
unless asked otherwise. The formula is a safe upper bound — which is what you
want when the alternative is an OOM on someone else's machine.

Both stages sit well under the 5 600 MB ceiling, so there is room to raise
`n_gpu_layers` on the target card for more speed. Raise it, run
`meai doctor`, then check `data/logs/vram.jsonl`.

### If your meeting does not fit

A 4-hour meeting is roughly 35–45k tokens of transcript. At the default 32k
context, `meai chat` refuses to start and tells you why, rather than
truncating your meeting silently. Options, in order of preference:

1. **Raise `chat.llm.ctx_size`** and **lower `n_gpu_layers`** together. Each
   extra 1k tokens costs ~72 KiB × (ngl/36) in VRAM; pushing layers to RAM
   pushes their KV cache there too. 64k context at `n_gpu_layers: 8` is viable
   on 6 GB, and slow.
2. **Split the recording.** Two two-hour halves, indexed separately, keeps every
   answer fast.
3. **Use a smaller model** with a larger context budget.

---

## Stage 5 — indexing: zero VRAM by design

`multilingual-e5-base` runs on CPU (`index.embed_device: cpu`). For a corpus of
this size it takes seconds, and it keeps the GPU completely free. **Measured:
8 MB**, which is measurement noise from another process on the device.

---

## Stage 4 — the vision model: the reason it is off by default

`Qwen2-VL-2B` at Q4 plus its mmproj is ~1.9 GB of weights, but image encoding
activations push the peak to roughly 3 GB. That fits, but it is the single
heaviest optional thing on the card, and it only helps for charts whose numbers
appear nowhere as text.

If a spreadsheet exists, parse the spreadsheet. It is exact, free, and needs no
GPU. Turn the VLM on (`ingest.vlm.enabled: true`) only for images with no
underlying data — it runs as its own process, after every cheap extractor has
finished, so nothing else holds VRAM while it works.

---

## Enforcing the ceiling on a bigger card

The dev card has 16 GB, which means a stage can quietly grow past 6 GB and
nothing will complain until it reaches the target machine. So the constraint is
enforced by tooling:

```powershell
meai run recording.wav --profile dev_5070ti --simulate-6gb
```

`--simulate-6gb` calls `torch.cuda.set_per_process_memory_fraction` so the CUDA
allocator behaves as if the card had 5 600 MB. An over-budget torch stage raises
OOM on the dev machine instead of on the target.

For subprocess stages (llama.cpp), enforcement is by measurement rather than
allocation: `meai.vram.track` samples the device while the stage runs and
raises `VramBudgetExceeded` if the peak crosses the stage's declared budget,
whenever `enforce_vram_ceiling` is true — which it is in `target_1660s`.

### Reading the measurements

Every stage appends to `data/logs/vram.jsonl`:

```json
{"stage": "chat", "attributed_mb": 2340.0, "budget_mb": 5400,
 "method": "nvml device delta", "exceeded": false, "duration_s": 35.1}
```

`method` matters. On Windows/WDDM, NVML usually cannot attribute VRAM per
process, so the fallback is device-total minus a baseline taken before the
stage. **Close other GPU applications before trusting a budget number** — a
browser with hardware acceleration on will inflate it. Where torch owns the
allocation (stages 1 and 2), `torch.max_memory_reserved` is used instead and is
exact.
