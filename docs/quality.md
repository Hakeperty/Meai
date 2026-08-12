# Where this tops out

An honest account of what the local 8B model does well, what it does badly, and
where I would reach for something bigger. Everything here is measured on this
repo's fixtures, with the commands to reproduce it.

Setup for all measurements: `Qwen3-8B-Q4_K_M`, `target_1660s` profile,
reasoning mode off, temperature 0.1–0.25, run on an RTX 5070 Ti (the model and
quantisation are identical to the target machine; only throughput differs).

---

## Transcription — good

| | |
|---|---|
| WER against ground truth | **9.7 %** (S=38 D=9 I=9 over 575 words) |
| Threshold enforced by tests | 15 % |

Errors are overwhelmingly proper nouns and invented compounds:
`styrgruppsmötet` → "styrdupsmötet", `projekt Nordstjärnan` → "Perfekt
Norsäljan", `siffrorna` → "siffrorda". Every figure in the meeting survived
recognition intact, which is the property that actually matters.

Caveat worth stating: this is synthesised speech — clean, no crosstalk, no room
acoustics, three well-separated voices. Real meeting audio will be worse. Treat
9.7 % as a floor for the pipeline's own regressions, not as a prediction for
your recordings.

---

## Correction — good at two error classes, blind to a third

The correction pass was measured per error class rather than in aggregate,
because the aggregate hides the interesting part.

| Error class | Example | Recall over a full transcript |
|---|---|---|
| Plain misspelling | `budjeten` → `budgeten` | 33–67 %, run to run |
| Särskrivning (split compound) | `licens kostnader` → `licenskostnader` | 0–33 %, run to run |
| Doubled consonant | `kvartallet` → `kvartalet` | **0 %, always** |

In isolation — one line per request, nothing else in the prompt — recall on the
first two classes is much higher (4 of 5 error-bearing lines). Over a full
36-block transcript it collapses. The model gets "lazy" on long verbatim copy
tasks and echoes rather than proofreads.

On real ASR output rather than injected errors:

```
WER before correction: 9.7 %  (S=38 D=9 I=9)
WER after  correction: 8.7 %  (S=32 D=9 I=9)
6 lines changed, 0 proposals rejected by the validator
```

So the stage earns its place — it removes about a sixth of the substitution
errors and introduced nothing.

### What I tried, and what it bought

Every lever, measured on the same fixture:

| Lever | Result |
|---|---|
| Temperature 0.0 / 0.1 / 0.25 | no material difference |
| Chunk size 600 / 1200 / 3000 chars | 4 / 3 / 2 lines changed — noisy, no clear win |
| Reasoning mode on | +1 of 9 lines, at several times the cost |
| Doubled-consonant examples in the prompt | no change |
| Second and third correction pass | **0 additional changes** — it converges immediately |
| Model emits `wrong -> right` pairs instead of rewriting | much worse; see below |

The multi-pass result is the informative one: whatever the model does not see on
the first pass, it does not see on the third either. This is not a sampling
problem that more attempts can fix.

### The blind spot is a model limitation, not a prompt problem

Then I asked the model directly:

```
Q: Är ordet "kvartallet" rättstavat på svenska?
A: Nej: kvartallet

Q: Rätta stavfelet i: "Vi flyttar lanseringen till tredje kvartallet."
A: Det finns ingen stavfel i denna mening. Den är korrekt stavad.

Q: Hur många L ska det vara i det svenska ordet kvartalet?
A: Det finns 2 L i ordet "kvartalet".
```

It cannot see the doubled letter. This is ordinary BPE character-blindness —
the model reasons over subword tokens, not letters — and no prompt fixes it.
`tests/test_pipeline.py::test_correction_known_blind_spot` is marked `xfail`
so the limitation stays visible and will announce itself if a future model
fixes it.

### What actually fixes this — the one change worth making

Every error in the fixture (`budjeten`, `kvartallet`, `licens kostnader`,
`intekts prognos`, `kund nöjdheten`) has one thing in common: **none of them is
a Swedish word.** A dictionary lookup finds all of them instantly, on CPU,
deterministically.

The design I would use — deliberately *not* auto-correcting from the dictionary,
which would mangle names and jargon:

1. Run a hunspell/SAOL lexicon over each line and collect out-of-vocabulary words.
2. Pass that list to the LLM as "these words are suspect, check them" — the
   model still chooses the correction, so context still decides.
3. Run the existing validator over the result, unchanged.

That converts the model's job from *search* (which it is bad at) to *decide*
(which it is good at), and keeps every existing safety property.

I have not added it: it needs a new dependency plus a dictionary data file, and
the brief says to ask before adding heavy dependencies. It is roughly an hour of
work and I think it is the single highest-value improvement left in this
project. Say the word.

### Should you run the correction pass at all?

Measured trade-off on the fixture: **~2.5 minutes of GPU time to gain 1 WER
point** on a 4½-minute recording. On the 1660 Super and a 3-hour meeting that
scales to hours. It is worth it when a human will read the transcript, and
probably not worth it when the transcript exists only to be fed to stage 6 —
the chat model reads through minor misspellings without difficulty.

`meai run <audio> --skip-correct` skips it. Nothing downstream depends on it.

### The validator earned its keep

I also tested an alternative mechanism — asking the model to emit a list of
`wrong -> right` substitutions to apply programmatically. It was much worse: of
15 proposals, most were identity mappings, and two were actively harmful
(`tvåhundratusen` → `tvåhundrat tusen`, *introducing* särskrivning;
`andra kvartallet` → `andra kvartal`, changing meaning). Rejected.

Across every correction run, the three validation checks (line returned, figures
unchanged, length ratio sane) rejected **zero** good corrections and let through
**zero** bad ones on these fixtures. The guard is cheap and worth keeping.

---

## Retrieval — good

Every document question retrieved its source document as the **top** hit:

| Question | Top hit | Distance |
|---|---|---|
| "Hur många aktiva kunder …fjärde kvartalet?" | `kvartalsrapport_q4.pdf` (s. 3) | 0.127 |
| "Hur mycket är budgeterat för resor och konferens?" | `budget_2026.xlsx` (blad Budget 2026) | 0.157 |

`multilingual-e5-base` handles Swedish well, and running it on CPU costs the
GPU nothing. The corpus here is small (7 chunks); expect ranking to get harder
as documents accumulate, which is exactly why `/debug` exists.

---

## Chat — reliable at extraction, weaker at synthesis

**Reliable:**

- Single-fact extraction from the transcript, with speaker and timestamp.
- Single-fact extraction from a document, citing filename and page/sheet.
- Refusal. Every unanswerable question in the fixture set returned
  *"Det framgår inte av materialet."* with no invented figures. This held even
  when retrieval had put six plausible-looking chunks in front of the model —
  which is the case that matters, because that is when a weaker setup confabulates.
- Two-part questions ("what was decided **and** what did they disagree about")
  answered correctly with separate citations for each part.

**Weaker — where I would not trust it unsupervised:**

- **Synthesis across several documents.** "Reconcile the budget, the quarterly
  report and what was said in the meeting, and tell me whether the plan is
  affordable" is beyond an 8B model. It will produce something fluent and
  partially wrong.
- **Counting and aggregation.** "How many times did Erik object?", "What is the
  total of all budget lines except licences?" — arithmetic over retrieved text
  is a known weak spot.
- **Long-range reasoning inside a long transcript.** Fine at 2k tokens.
  Degrades as the meeting grows toward the context limit, particularly for
  facts stated once, early, and never repeated.
- **Timestamp precision.** Speaker attribution is reliable; the exact timestamp
  cited is often the start of the block rather than the moment of the sentence.

### The citation caveat

A citation means *the model named that source*, not *the model definitely read
it*. `Answer.citations` only counts sources the answer actually names, and for
paged documents it requires the page number to match too — so it cannot inflate
its own credibility by mentioning a filename. But the ultimate check is still
`/debug` plus your own eyes on `data/work/docs/*.txt`.

---

## Where I would route to a cloud model

If you ever decide the local-only constraint can bend for *text-only* queries —
the audio never has to leave — the useful split is:

**Keep local (works well, and the data is sensitive):**
transcription, diarization, correction, indexing, single-fact Q&A with
citations, and refusal.

**Worth routing out (8B is the binding constraint, not privacy):**

1. **Cross-document synthesis and "so what does this mean" questions.** The
   biggest quality gap, by a wide margin.
2. **Executive summaries of the whole meeting.** An 8B summary of a 3-hour
   meeting loses the nuance you recorded it for.
3. **Anything numerical beyond quoting a figure** — comparisons, totals, trends.
4. **Adversarial checking** — "read this transcript and tell me what I am
   assuming that the material does not support."

The architecture already supports this cleanly: stage 6 is the only stage that
would change, the transcript and retrieved chunks are already assembled into a
plain-text prompt in `MeetingChat.ask`, and the system prompt with its citation
and refusal rules is model-agnostic. It would be one backend class and a config
switch — deliberately not built, because you asked for fully local and adding a
cloud path uninvited would defeat the point.

A middle option that stays local: run the *same* pipeline with a 12–14B model
(Mistral-Nemo-12B is notably stronger on Nordic languages) and more RAM offload.
Slower per answer, no privacy change, and it would likely close part of the
synthesis gap. `chat.llm.model_file` and `n_gpu_layers` are the only settings
that need to change.

---

## Reproducing all of this

```powershell
meai fixtures
.\.venv\Scripts\python.exe -m pytest -q                    # full suite
.\.venv\Scripts\python.exe -m pytest -q -m "not slow"      # fast logic only
type data\logs\vram.jsonl                                  # every VRAM measurement
type data\work\corrections.md                              # what the correction pass changed
```
