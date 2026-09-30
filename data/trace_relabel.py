"""Trace one relabel call: raw teacher reply -> clean_instruction -> verdict."""

from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from data.relabel import SYSTEM, Teacher, build_prompt, clean_instruction, compact_diff  # noqa: E402


def main() -> int:
    rows = [json.loads(l) for l in (ROOT / "data" / "mined.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    rec = rows[0]
    diff = compact_diff(rec["before"], rec["after"], rec["path"])
    prompt = build_prompt(rec["path"], diff)

    print("=" * 74)
    print("SYSTEM:", SYSTEM[:300])
    print("-" * 74)
    print("PROMPT (first 900):")
    print(prompt[:900])
    print("-" * 74)
    print("prompt chars:", len(prompt))

    payload = {
        "model": "local",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 48,
        "temperature": 0.3,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        "http://127.0.0.1:8080/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        raw = json.loads(urllib.request.urlopen(req, timeout=600).read().decode())
    except Exception as exc:  # noqa: BLE001
        print("REQUEST FAILED:", type(exc).__name__, exc)
        return 1
    text = (raw["choices"][0]["message"].get("content") or "").strip()
    print("-" * 74)
    print("finish_reason:", raw["choices"][0].get("finish_reason"))
    print("RAW REPLY   :", repr(text))
    cleaned = clean_instruction(text)
    print("CLEANED     :", repr(cleaned))
    print("ACCEPTED    :", bool(cleaned))
    print("=" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
