"""Relabel mined patches with a teacher model.

The miner found that 92% of real commit messages are too vague to learn from: they
describe work rather than request an edit. Rewriting those messages with a teacher
in the *forward* direction ("here is a vague message, write a patch") is both
ambiguous and expensive, because the teacher has to emit a full code diff.

This runs the teacher in the *reverse* direction:

    given a before/after pair, write the instruction that produces this change.

That is well posed by construction, needs no reasoning about what the developer
meant, and the teacher only ever emits one short sentence instead of a code
diff, which makes it dramatically cheaper per example. The patches stay
ground truth; only the intent is synthesised.

The endpoint is any OpenAI-compatible ``/v1/chat/completions``. That covers the
usual hosted providers and also a local ``llama-server``, which is how the
pipeline can be tested before any API key exists.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from difflib import unified_diff
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SYSTEM = (
    "You write one-line coding instructions. Given a code change, you reply with "
    "the single imperative instruction that would ask a developer to make exactly "
    "that change. Rules: one sentence, imperative mood, start with a verb, name the "
    "specific function, class, parameter or file involved, no code fences, no "
    "explanation, no preamble, under 20 words. If the change cannot be summarised "
    "in one instruction, reply with the single word NONE."
)

FEWSHOT = [
    (
        "-    return self._cache[key]\n+    if key in self._cache:\n+        return self._cache[key]\n"
        "     raise KeyError(key)",
        "Return the cached value when the key is present, otherwise raise KeyError.",
    ),
    (
        "-def retry(times: int = 1):\n-    pass\n",
        "Delete the unused retry function and its parameter.",
    ),
    (
        " class User:\n-    name: str\n+    name: str\n+    email: str\n",
        "Add an email attribute to the User class.",
    ),
]


def build_prompt(path: str, diff: str) -> str:
    shots = "\n\n".join(f"CHANGE:\n{d}\n\nINSTRUCTION: {a}" for d, a in FEWSHOT)
    return (
        f"{shots}\n\n"
        f"CHANGE in {path}:\n{diff}\n\nINSTRUCTION:"
    )


def compact_diff(before: str, after: str, path: str, *, max_lines: int = 60) -> str:
    d = unified_diff(
        before.splitlines(), after.splitlines(), fromfile=path, tofile=path, n=1, lineterm=""
    )
    rows = [r for r in d if r[:1] in "+-@"]
    rows = [r for r in rows if not r.startswith(("+++", "---"))]
    if len(rows) > max_lines:
        rows = rows[:max_lines] + ["... (truncated)"]
    return "\n".join(rows)


@dataclass
class Teacher:
    base_url: str
    model: str
    api_key: str | None
    temperature: float = 0.3
    timeout: int = 180
    retries: int = 4

    def _post(self, path: str, payload: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = json.dumps(payload).encode("utf-8")
        last: Exception | None = None
        for attempt in range(self.retries):
            req = urllib.request.Request(self.base_url + path, data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last = exc
                time.sleep(min(2 ** attempt, 20) * (0.5 + random.random()))
        raise RuntimeError(f"teacher failed: {last}")

    def instruct(self, path: str, before: str, after: str) -> str:
        diff = compact_diff(path=path, before=before, after=after)
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": build_prompt(path, diff)},
            ],
            "max_tokens": 48,
            "temperature": self.temperature,
            # Harmless for OpenAI-compatible providers that ignore it, essential
            # for a local llama-server teacher: MiniCPM5-1B otherwise opens a
            # <think> block and spends all 48 tokens on reasoning, returning
            # empty content. See AGENTS.md 5.2.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        # base_url is the OpenAI-compatible API root including /v1 (that is what
        # callers pass, e.g. https://api.openai.com/v1), so the path here must
        # NOT repeat the /v1 prefix. Doing so produced a 404 on
        # /v1/v1/chat/completions.
        out = self._post("/chat/completions", payload)
        text = (out["choices"][0]["message"].get("content") or "").strip()
        return clean_instruction(text)


_BAD_PREFIX = re.compile(
    r"^(here('s| is)|sure|okay|ok|certainly|the following|instruction:|answer:)\s*", re.I
)
_FENCE = re.compile(r"```[a-zA-Z0-9]*|```")


def clean_instruction(text: str) -> str:
    t = _FENCE.sub("", text).strip()
    t = t.split("\n")[0].strip()
    t = _BAD_PREFIX.sub("", t).strip()
    t = t.strip('"').strip("'").strip()
    if t.upper().startswith("NONE"):
        return ""
    if not t:
        return ""
    if len(t) < 8 or len(t) > 220:
        return ""
    if not any(c.isalpha() for c in t):
        return ""
    if not t.endswith("."):
        t += "."
    t = t[0].upper() + t[1:]
    return t


def relabel_one(rec: dict, teacher: Teacher) -> tuple[dict | None, str]:
    """Relabel one mined example. Returns (record_or_None, reason_if_dropped).

    The reason is returned rather than logged per-record because a run against a
    real API endpoint is long and resumable; a final tally of why examples were
    dropped is what tells you whether the teacher or the validator is at fault.
    """
    diff = compact_diff(rec["before"], rec["after"], rec["path"])
    if not diff.strip():
        return None, "empty-diff"
    try:
        intent = teacher.instruct(rec["path"], rec["before"], rec["after"])
    except RuntimeError as exc:
        return None, f"teacher-failed: {exc}"
    if not intent:
        return None, "rejected-by-clean_instruction"
    out = dict(rec)
    out["intent_mined"] = rec["intent"]
    out["intent"] = intent
    out["intent_source"] = "teacher"
    return out, ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default=str(ROOT / "data" / "mined.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "data" / "relabeled.jsonl"))
    ap.add_argument("--base-url", default=os.environ.get("SEMLLM_TEACHER_URL", "http://127.0.0.1:8080/v1"))
    ap.add_argument("--model", default=os.environ.get("SEMLLM_TEACHER_MODEL", "local"))
    ap.add_argument("--api-key", default=os.environ.get("SEMLLM_TEACHER_KEY"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    inp, out = Path(args.inp), Path(args.out)
    if not inp.exists():
        print(f"missing {inp}", file=sys.stderr)
        return 1

    done: set[str] = set()
    if args.resume and out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                done.add(f"{r.get('repo')}@{r.get('commit')}::{r.get('path')}")
            except Exception:
                continue
        print(f"resuming, {len(done)} already done")

    rows = [json.loads(l) for l in inp.read_text(encoding="utf-8").splitlines() if l.strip()]
    todo = [
        r for r in rows
        if f"{r.get('repo')}@{r.get('commit')}::{r.get('path')}" not in done
    ]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(rows)} input, {len(todo)} to relabel, teacher={args.base_url} model={args.model}")

    teacher = Teacher(args.base_url.rstrip("/"), args.model, args.api_key)
    kept = 0
    dropped = 0
    reasons: dict[str, int] = {}
    with out.open("a" if args.resume else "w", encoding="utf-8") as sink:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(relabel_one, r, teacher): r for r in todo}
            for i, fut in enumerate(as_completed(futures), 1):
                try:
                    rec, reason = fut.result()
                except Exception as exc:  # noqa: BLE001
                    rec, reason = None, f"unexpected: {type(exc).__name__}: {exc}"
                if rec is None:
                    dropped += 1
                    key = reason.split(":", 1)[0]
                    reasons[key] = reasons.get(key, 0) + 1
                else:
                    sink.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    kept += 1
                if i % 25 == 0:
                    sink.flush()
                    print(f"  {i}/{len(todo)} kept={kept} dropped={dropped}", flush=True)
    print(f"kept {kept}, dropped {dropped}, wrote {out}")
    if reasons:
        print("drop reasons:")
        for k, v in sorted(reasons.items(), key=lambda kv: -kv[1]):
            print(f"  {v:6}  {k}")
        if reasons.get("rejected-by-clean_instruction", 0) > len(todo) * 0.5:
            print(
                "\nWARNING: most examples were rejected by clean_instruction.\n"
                "The teacher is answering but not in the required form (one imperative\n"
                "sentence). Either the endpoint is a weak model or the system prompt is\n"
                "not being honoured. Check one raw reply with data/trace_relabel.py."
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
