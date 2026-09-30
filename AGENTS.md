# AGENTS.md — SemLLM

**Read this file first. It is the complete state of the project and the plan for
finishing it.** If you are a new agent with no other context, everything you need
to resume is here.

---

## 1. What this is

SemLLM is a Needle-style on-device **coding** model: a small model (~1B) that runs
entirely on a phone, emits **typed edit operations** instead of code, has its
output **structurally constrained by a grammar**, and is **verified by deterministic
code** before anything is applied.

### Vocabulary (use these terms consistently)

| Term | Means |
|---|---|
| **the lattice** | The constrained output space defined by the GBNF grammar. A lattice point is a well-formed `<edits>` block. |
| **chisel op** | One typed edit operation: `insert` / `replace` / `delete`. Never called "an edit" in prose. |
| **suture** | A patch, ideally minimal and exact. Good patches are sutures; sprawling ones are not. |
| **the ladder** | The verification ladder (`verify.py`). |
| **rung L0–L4** | Verification levels, see §4. |

The project name is **SemLLM**. Package is `semllm/`. Repo is
`github.com/danielsem65/semllm`. Do not rename to any of the alternative names
that were considered and rejected (Tessera, Lattice, Chisel, Suture) — they exist
only as the conceptual vocabulary above.

### The thesis, and why it holds

A 1B model asked to *write code* emits plausible garbage. A 1B model asked to
*emit a typed op against a known numbered file* is competent, because the output
space collapses from "all of Python" to "one of three op shapes with integer
line numbers." Grammar-constrained decoding then makes invalid output
*structurally impossible* rather than statistically rare, and the resulting patch
is mechanically checkable.

This is borrowed deliberately from Needle, which does the same thing for tool
calls: never let the model emit a token that cannot be part of a valid answer.

---

## 2. Environment (this machine — read before assuming anything)

| Fact | Value |
|---|---|
| OS / shell | Windows, PowerShell 5.1 |
| CPU | Intel i5-6300U, **2 cores / 4 threads** (2015-era) |
| RAM | 8 GB |
| GPU | **None.** Intel HD 520 integrated only. No CUDA. |
| git | 2.54.0 |
| gh | 2.97.0, authenticated as **danielsem65** (scopes: `gist, read:org, repo, workflow`) |
| Python | 3.12.10 at `C:\Users\RA Osiris\AppData\Local\Programs\Python\Python312\python.exe` |
| venv | `<repo>\.venv\Scripts\python.exe` |
| Node (optional) | portable **v22.23.2** + npm 10.9.8 at `C:\Users\RA Osiris\Downloads\portable-node`. `. .\env.ps1` puts it on PATH for the session. **Not needed by SemLLM** — nothing in the repo is JavaScript. Useful only as a runtime that is independent of the Python install when it is locked (see §5.11), or for JS-based tooling. |

### When Python is locked, Node is not

§5.11 describes a failure where every `python.exe` invocation dies because the
binary is held by another process. Node is a completely separate install and
keeps working, so it is a usable scratch runtime for poking at data files even
though the project itself is pure Python. `node -e` is enough to inspect
`data/mined.jsonl` line counts or field shapes when the venv is unusable.

### The network is flaky — this is not optional knowledge

DNS resolution fails intermittently on this machine. It has already destroyed
one download (a PyPI install) and stalled a 656 MB model download at 303 MB.
Whenever fetching anything substantial, use:

```powershell
curl.exe -L -C - --retry 30 --retry-delay 3 --retry-all-errors `
  --speed-limit 15000 --speed-time 25 -o <dest> <url>
```

`-C -` resumes, `--speed-limit/--speed-time` aborts stalled connections so the
retry logic can take over. `Invoke-WebRequest` silently hangs on a stall; do not
use it for big files. Re-run the command until the size matches the
`Content-Length` from a `HEAD` request.

### This machine cannot train the model

No GPU, 8 GB RAM. LoRA on a 1B model is impossible here — expect roughly 1 tok/s
if it launches at all. **Training must happen on a rented GPU or a hosted
fine-tune service.** That is the one wall GitHub does not remove (see §8).

This box is still perfectly good for: inference validation, protocol work, the
miner, the benchmark, and CI.

### Not in git (must be re-fetched)

`bin/` and `.models/` are gitignored.

```powershell
# llama.cpp b11270, CPU x64 (needed to run anything)
curl.exe -L --retry 20 --retry-all-errors -o out\llama.zip `
  https://github.com/ggml-org/llama.cpp/releases/download/b11270/llama-b11270-bin-win-cpu-x64.zip
Expand-Archive out\llama.zip bin -Force

# base model, 656.2 MB
# NOTE: this is a third-party GGUF. The official one is openbmb/MiniCPM5-1B-GGUF.
# Prefer switching to the official repo before doing anything that matters.
curl.exe -L -C - --retry 30 --retry-delay 3 --retry-all-errors `
  --speed-limit 15000 --speed-time 25 -o .models\minicpm5-1b-Q4_K_M.gguf `
  "https://huggingface.co/Abiray/MiniCPM5-1B-GGUF/resolve/main/minicpm5-1b-Q4_K_M.gguf?download=true"
```

---

## 3. Files, and what each one does

```
semllm/
  protocol.py       Edit dataclass, parse_edits, format_edits, validate,
                    with_line_numbers, strip_line_numbers.
                    The wire format is defined here. Read the module docstring
                    before changing anything — the grammar depends on it.
  apply.py          apply_edits (bottom-up so line numbers stay valid),
                    unified diff generation, gold_diff.
  verify.py         THE LADDER. syntax_report, _empty_blocks, Verdict + routing.
                    See §4 and the tree-sitter trap in §5.
  grammar.py        edits_grammar() -> GBNF. EDIT_SYSTEM. to_chatml().
  engine.py         LlamaServer (HTTP client) + ServerHandle (spawns llama-server).
  prompts.py        EditTask, render(). Numbered file view + intent.
  diff_to_edits.py  opcodes_to_edits, build_gold, intent_from_message.
                    Converts a before/after pair into ground-truth chisel ops.
                    Used by BOTH the miner and the benchmark, which is deliberate.
  gguf_meta.py      Minimal GGUF metadata reader. Used to recover
                    tokenizer.chat_template without a dependency.

eval/
  test_protocol.py  29 assertions, all passing, no model needed. RUN THIS FIRST.
  smoke.py          End-to-end: engine -> grammar -> parse -> apply -> verify.
  bench.py          Benchmark vs mined ground truth on a repo-disjoint holdout.
                    Reports protocol / op / line / exact / syntax / routes.
                    --intent swaps in relabeled intents. See §5.9.
  diagnose_empty.py Dumps raw generations for failing examples. This is what
                    identified degenerate repetition as the dominant failure.

data/
  mine.py           Git-history miner. RAN TO COMPLETION: 5861 examples, 8 repos.
  relabel.py        Reverse-direction teacher relabeler. UNTESTED - needs an
                    OpenAI-compatible endpoint. See §5.7.

train/
  sft_lora.py       LoRA SFT. Validated with --dry-run on real data. Cannot run
                    here (no GPU). Refuses to split within a single repo.
```

---

## 4. The wire format and the ladder

### Wire format

One chisel op per physical line. Newlines inside `text` are escaped as `\n`,
which is what makes the GBNF tractable.

```
<edits>
{"op":"insert","at":12,"text":"x = 1\ny = 2"}
{"op":"replace","start":42,"end":43,"text":"..."}
{"op":"delete","start":7,"end":9}
</edits>
```

Line numbers are **1-based and inclusive**. `insert` places text immediately
*before* `at`. `replace`/`delete` cover the inclusive range `start..end`.
Each op has a **fixed key set** — the grammar depends on this.

`parse_edits` is deliberately tolerant: it survives markdown fences, a missing
close tag, a truncated final row, single quotes, trailing commas. Dropping the
truncated trailing row is correct, not a bug.

### The ladder

| Rung | Check | Cost |
|---|---|---|
| L0 | output conforms to the protocol | free |
| L1 | line ranges in bounds, non-overlapping, non-degenerate | free |
| L2 | patch applied | free |
| L3 | patch is not a no-op, change is proportionate | free |
| L4 | patched file still parses (`compile()` + tree-sitter + empty-block scan) | free |

Routing: `L4 & score>=0.80 -> auto_apply`; `L3 & >=0.55 -> confirm`;
`L1+ -> review`; else `escalate`. Thresholds are **provisional and uncalibrated**
— see §6 Phase 4.

---

## 5. Findings that are easy to get wrong

Read these before "fixing" anything. Each cost real time to find.

### 5.1 tree-sitter is NOT a sufficient syntax gate

Given a patch that displaces a function body:

```python
def verify_password(password: str, digest: str) -> bool:
def hash_password(password: str) -> str:
    return hashlib.sha256(...).hexdigest()

    return hash_password(password) == digest
```

tree-sitter **reports `has_error == False`**. It emits an *empty* `block` node
for the first function and a well-formed second one. It does not produce an
ERROR node.

This is dangerous: an early version of the ladder routed this broken patch to
`auto_apply`. Fix now in `verify.syntax_report`:

1. `compile(source, "<patched>", "exec")` — authoritative for Python, and is
   available in the training/eval pipeline.
2. tree-sitter `has_error` — catches gross breakage.
3. `_empty_blocks()` — explicit scan for `block` / `class_body` nodes with no
   named children. This is what catches the displaced-body case.

On-device (no CPython), the gate degrades to 2 + 3. That is acceptable and is
documented in the code, but do not claim on-device parity with `compile()`.

### 5.2 MiniCPM5-1B defaults to thinking mode and will eat your whole budget

Unconstrained, it opens a `<think>` block and burns every token on reasoning.
Observed: `max_tokens=8` returned empty content with `finish_reason=length`.

Always pass:

```json
"chat_template_kwargs": {"enable_thinking": false}
```

to `llama-server`'s `/v1/chat/completions`. This emits `<think>\n\n</think>\n\n`
per the GGUF's own template and yields clean direct output. Verified working.

The template is recoverable from the GGUF at `tokenizer.chat_template` via
`python -m semllm.gguf_meta <model.gguf> tokenizer.chat_template`.

### 5.3 Use `llama-server`, not `llama-cli`, for anything iterative

`llama-cli` reloads the 656 MB model per invocation (~40 s of the observed 44.8 s
wall clock). For a benchmark loop, start one `llama-server` and keep it up.
`LlamaServer` is the client; `ServerHandle` spawns and reaps it.

### 5.4 Grammar-constrained decoding works, and that is the good news

Zero-shot, with `edits_grammar()` active, the base model produced perfectly
formed output every time on two hand-written examples — valid JSON, one op per
line, correct escaping.

**Those two examples were not a measurement.** The real baseline is in §5.9 and
it is much worse. Read §5.9 before quoting any compliance number.

The qualitative finding from those two examples still holds and is the thesis:
**the format is learnable, the judgement has to be trained.** Protocol compliance
is a solved problem; semantic correctness is not.

### 5.5 Throughput on this box

4 threads, 656 MB Q4_K_M: ~19 tok/s prefill, ~15 tok/s raw generation, ~5–10
tok/s with a grammar active on structured output. Good enough to iterate against.

**Do not run the miner and `llama-server` at the same time on this box.** The box
has 2 physical cores; the miner saturates them with git subprocesses and inference
requests then time out. Sequence them. Lower `--workers` to 4 or less.

### 5.6 NEGATIVE RESULT: 92% of mined commit messages are unusable as intents

Measured on 133 examples from `pallets/itsdangerous`, using the scorer in
`semllm/intents.py`:

| | |
|---|---|
| Intents already specific enough to learn from | **11 (8%)** |
| Vague | **122 (92%)** |
| Recoverable by structural derivation alone | 75 (56%), and often clunky |

Examples of the failure, verbatim from real history:

| Commit message | Structural fallback | Verdict |
|---|---|---|
| `Fix pyright findings` | `Rewrite \`TimestampSigner\`.` | neither says *what* changed |
| `Update dev dependencies` | `Rewrite \`TimestampSigner\`.` | nonsense |
| `Improve generic typing further` | `Rewrite \`loads\`, \`_CompactJSON\`s.` | grammatical bug: `` `s` `` |

Commit messages describe **work**, not **edits**. Training on
description-to-specific-patch pairs teaches the model to *guess*, because many
patches are consistent with the description and nothing in the input determines
which. This is the single biggest threat to the project and it is why Phase 1
below is shaped the way it is.

**What is still excellent: the gold patches themselves.** They are real
before/after pairs with correct ground-truth ops — op mix 295 replace / 138
insert / 27 delete, median 179-line files. Keep the patches. Fix only the intents.

### 5.7 The fix: relabel in the reverse direction

Do **not** ask a teacher to write a patch from a vague message. That direction is
ambiguous (many patches fit the message) and expensive (the teacher emits a full
code diff).

Instead ask the teacher the *inverse* question, which is well posed by
construction:

> given this before/after pair, write the one imperative instruction that produces
> exactly this change

Implemented in `data/relabel.py`. Benefits:

- **Unambiguous** — the patch is given, so the instruction is determined.
- **Cheap** — the teacher emits one sentence instead of a code diff. This is
  probably a 10–20x cost reduction per example.
- **It fixes exactly the 92%** while leaving the good 8% alone or improving them.

The endpoint is any OpenAI-compatible `/v1/chat/completions`, so the pipeline can
be tested against a local `llama-server` before an API key exists.

**`--base-url` is the API root *including* `/v1`** (`https://api.openai.com/v1`,
`http://127.0.0.1:8080/v1`). The client appends only `/chat/completions`. An early
version appended `/v1/chat/completions` to a base that already ended in `/v1`,
giving a 404 on `/v1/v1/chat/completions`. This failed against the local server and
would have failed identically against a paid API. It is why the relabeler now
tallies drop reasons and warns when most examples are rejected.

### 5.8 This codebase must stay Python 3.11-compatible

PEP 701 made f-strings much more permissive in 3.12: backslashes are now allowed
inside the expression part. A construct like

```python
f'root ::= "<intent>" [^{"\\n"}]{{1,{max_chars}}} "</intent>"'
```

is a **syntax error on 3.11** and fine on 3.12. It silently passed every local
test and only surfaced because CI runs a 3.11 matrix leg.

Keep the 3.11 leg in `.github/workflows/ci.yml`. When adding grammar strings, bind
the escape to a local first (`nl = "\\n"`) rather than inlining it.

---

### 5.9 THE REAL BASELINE (measured, replaces the old 100%/0% claim)

`eval/bench.py`, 50 examples, holdout `werkzeug`, base `MiniCPM5-1B` Q4_K_M
zero-shot, temperature 0, `max_edits=6`. Repo-disjoint, gold ops from
`diff_to_edits.build_gold`.

| Metric | Result |
|---|---|
| protocol ok | **15/50 — 30.0%** |
| op type match | **0/50 — 0.0%** |
| line hit | **0/50 — 0.0%** |
| exact match | **0/50 — 0.0%** |
| syntax ok | **0/50 — 0.0%** |
| no-op patch | 0/50 |
| route: escalate | 35 (70%) |
| route: review | 15 (30%) |
| ladder level | L0=35, L2=15 |
| tok/s | median 2.2 (grammar-constrained, 2-core box) |
| wall | 3888 s for 50 examples |

**The old "~100% protocol compliance" figure was an artifact of two
hand-written examples. The real number is 30%.** Anything that quotes 100% is
quoting the old bad measurement.

### Why 70% produced nothing — the three failure modes

`eval/diagnose_empty.py` dumps raw generations. Three distinct modes, none of
which is "answered wrongly":

**1. Degenerate repetition (dominant).** The model latches a token from the
prompt and loops until `max_tokens`, so the final row is truncated and the
tolerant parser correctly drops it — yielding zero ops:

```
{"op":"insert","at": 13, "text": "from ..datastructures.ETag import ETag\nfrom ..http
import generate_etag, parse_date, _dt_as_utc, IfRange, IfNoneMatch, ETagSet, IfMatch,
_cookie_unslash_replace, _cookie_unslash_replace, _cookie_unslash_replace, ..."}
```

The loop text is lifted straight from the file view in the prompt. A 1B base
model given a grammar that *forces* an edit object has only one fluent move when
it does not know the task: copy something. This is the majority of the 35 L0s.

**2. Intent echo.** It copies the instruction into the `text` field:

```
INTENT : Disallow special name with ads
GOLD   : [('insert', 176, 176), ('replace', 209, 209)]
RAW    : {"op":"insert","at": 3, "text": "intent-Disallow special name with ads"}
```

Parses cleanly, routes to L2, and is completely useless. **Protocol compliance
and usefulness are unrelated**, which is the entire reason the ladder exists.

**3. Empty `<edits></edits>`.** Grammatically valid, semantically nothing.

### The measurement problem this creates

A large share of the benchmark is currently **unanswerable regardless of model
quality**. `Disallow special name with ads` does not say what to change; the gold
patch replaces line 209. A perfect model cannot recover that. So the 0% conflates
two different things:

- the model not knowing the task, and
- the question not specifying it.

**Do not quote a single number for semantic accuracy until the benchmark is run
on relabeled intents.** `eval/bench.py --intent data/relabeled.jsonl` exists for
exactly this and is the comparison that matters. Baseline on vague intents is the
floor, not the model's real ceiling.

### Benchmark harness notes

- Examples needing more than `--max-edits` ops are skipped and counted (8.9% of
  the corpus at the default of 6). Including them measures the cap, not the model.
- Examples over `--max-lines` are excluded (21.8%). The gold ops of an included
  example are therefore always reachable, so line hit is a fair metric.
- ~78 s/example wall clock on this box. A 50-example run is over an hour. Do not
  run it concurrently with the miner (see §5.5).

### 5.10 Validated: the relabeler plumbing works, the local teacher does not

Ran end-to-end against local `llama-server` with `MiniCPM5-1B` as teacher. All six
examples came back as the literal string `NONE`, which `clean_instruction`
correctly rejects:

```
kept 0, dropped 6
drop reasons:
       6  rejected-by-clean_instruction
```

So request construction, auth header, thinking-mode suppression, response parsing,
validation, resume keys and output writing are all confirmed working end to end.
**A 1B model is not a usable teacher here.** That is a different problem from being
unable to *write* code — the task is *describing* a change accurately, and that
needs a far stronger model. Use `data/trace_relabel.py` to inspect one raw reply
against any endpoint before committing to a large paid run.

### 5.11 Windows can lock `python.exe` and the venv shim then fails

Observed after the long mining run: every `.\.venv\Scripts\python.exe` call
failed with

```
Unable to create process using '"C:\Users\RA Osiris\AppData\Local\Programs\
Python\Python312\python.exe" -c "print(1)"'
```

No Python process was running. The base `python.exe` is held by another process
that denies `FILE_SHARE_READ` — almost certainly a Defender real-time scan.
`File.Open(..., Read, ReadWrite)` succeeds while `ReadAllBytes` fails, which is
the tell.

**Workaround that does not require Administrator.** Copy the binary *into its own
install directory* (CPython resolves its stdlib from the executable's own folder,
so copying it elsewhere produces a silent no-output failure), then run it with
`PYTHONPATH` pointed at the venv's site-packages:

```powershell
$dir = "C:\Users\RA Osiris\AppData\Local\Programs\Python\Python312"
$fs  = [System.IO.File]::Open("$dir\python.exe",'Open','Read','ReadWrite')
$out = [System.IO.File]::Create("$dir\pyshim2.exe")
$fs.CopyTo($out); $out.Close(); $fs.Close()
$env:PYTHONPATH = "<repo>\.venv\Lib\site-packages"
& "$dir\pyshim2.exe" eval\bench.py
```

Verify with `pyshim2.exe -c "import tree_sitter; print('ok')"` before trusting a
run. Delete `pyshim2.exe` once the lock clears. The lock usually clears on its own
within a few minutes.

---

## 6. Roadmap

Phases 0 and 1 need **no GPU and no API key**. They are the cheap, high-risk
experiments — do them before spending money.

### Phase 0 — benchmark and real baseline `[DONE]`

The miner ran to completion: **5861 examples across 8 repos** (`werkzeug` 1355,
`starlette` 969, `cli` 912, `anyio` 744, `requests` 710, `typer` 512, `click` 505,
`itsdangerous` 154). `eval/bench.py` exists and the real baseline is measured —
see **§5.9**, which supersedes the old claim.

Intent quality over the full corpus: **82.7% vague**, dominant reason "names no
code symbol" (341 of 568 at the 687-example checkpoint). Consistent with §5.6.

Remaining in this phase, both blocked on relabeling:
- Re-run the benchmark with `--intent data/relabeled.jsonl` so the score reflects
  a model limit rather than an unanswerable question. **This is the number that
  actually matters.**
- Calibrate the §4 thresholds against measured route precision.

### Phase 1 — dataset

**The mined patches are the backbone. The intents are the problem.** See §5.6.

1. ~~Run the miner to build a large pool of ground-truth patches.~~ **Done: 5861
   examples, 8 repos.**
2. `data/relabel.py` rewrites every intent in the reverse direction. **This is
   the critical path and it needs the user's API key** (§8). Use a capable
   model — a 1B teacher is not good enough to describe changes accurately, which
   is a separate problem from being able to *write* code.
3. Keep the 8% already-specific intents as-is; treat them as a sanity check on
   the relabeler's quality.
4. `semllm/intents.score_intent` should be re-run over the output. **Target: >90%
   specific.** If it is not, the relabeling is not working — stop and report
   rather than training on it.
5. Synthetic data for cases commits do not cover: multi-op edits, refactors,
   intents phrased several different ways (paraphrase augmentation, which is the
   main defence against the overfitting described in Phase 2).
6. Split train/val **by repo**, never by example. Otherwise the model memorises
   repositories rather than learning the protocol.

### Phase 2 — LoRA SFT `[NEEDS GPU]`

Tune on the mined + synthetic set. The repo is a plain
`LlamaForCausalLM`, so TRL + PEFT work with no custom code. Two-stage: teach the
format first, then quality. Watch for the classic failure — perfect training
loss, no generalisation, because the intents are too uniform. Vary phrasing.

### Phase 3 — constrained decoding tuning

- Tune `max_edits` and line-number digit limits in the grammar.
- Consider generating `text` unconstrained-but-escape-validated (current design)
  vs. a code-aware grammar per language. Current design is the pragmatic choice;
  do not switch without evidence.

### Phase 4 — confidence and routing `[the real product]`

The ladder routes on deterministic checks. Those catch *breakage*, not
*wrongness* — a patch can be syntactically perfect and semantically useless. This
phase adds a learned head predicting "will this be correct?", and calibrates the
§4 thresholds against measured precision. **This is what turns a demo into
something shippable**, and it is the phase where the Needle analogy pays off
most directly.

### Phase 5 — autocomplete / FIM

Separate specialization on the same base. Reuses the ladder. Do not attempt
before edits work.

### Phase 6 — agentic loop

Highest ceiling, least reliable at 1B. Strong recommendation: build it as
**propose-locally, escalate-to-cloud** rather than a fully local agent. A 1B model
that loops, hallucinates file paths, and drains a battery is worse than no agent.

### Deferred, correctly

- **Mobile NPU is a v3+ problem.** The Gemma-4-on-Snapdragon post is the
  cautionary tale: 2 GB context-binary ceiling forced splitting into 5 sub-models,
  and FP16 matmul on mobile NPUs measured up to **159x slower than CPU INT8**.
  Ship v1 on llama.cpp + GGUF Q4_K_M over CPU/GPU. Note that llama.cpp publishes
  `llama-b11270-bin-android-arm64.tar.gz` and an `android-arm64-snapdragon` build
  when you get there.
- **1B vs 2B.** 1B (1.08B params, 679M non-embedding, 24 layers) is the working
  base. MiniCPM5-2B exists and is stronger. Do not switch without the Phase 0
  baseline in hand.

---

## 7. Conventions

- `cd` into the repo via the `workdir` parameter; do not `Set-Location` inline.
- Paths contain a space (`RA Osiris`) — always quote.
- Python: `.venv\Scripts\python.exe`, always absolute or from repo root.
- Run `eval/test_protocol.py` before claiming anything works. It is fast and it
  catches protocol regressions that the model path hides.
- Commit often, push often. Messages explain *why* a decision was made, not what
  changed.
- If a phase result is disappointing, **write the number down in this file**.
  Negative results are the most valuable thing in the repo.

---

## 8. Blocked on the user — cannot proceed without these

These are the only two things standing between the current state and a trained
model. Both require the human.

1. **Frontier API key** for synthetic data and intent rewriting (Phase 1+).
2. **A GPU** for LoRA (Phase 2+). ~$10–30 for a run of this size. GitHub Actions
   is CPU-only; Codespaces has no GPU tier. This cannot be worked around.

Also worth confirming when convenient: whether 1B is the right size to ship, or
whether 2B fits the target phone.

---

## 9. Handoff checklist

If you are resuming this cold:

1. Read §2. Confirm Python, venv, `bin/`, and the model exist; re-fetch if not.
2. Run `eval/test_protocol.py`. If it fails, something in the protocol broke —
   fix that before anything else.
3. Start a server: `bin\llama-server.exe -m .models\minicpm5-1b-Q4_K_M.gguf -t 4 -c 4096 -np 1`
4. Run `eval/smoke.py` to confirm the full loop still works end to end.
5. Go to §6 Phase 0. Run the miner. **Measure the real baseline.**

Do not skip to training. The baseline in §5.4 is from two hand-written examples
and is not a real measurement yet.
