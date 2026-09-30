"""Diagnose the dominant baseline failure: grammatically valid but empty output.

35 of 50 benchmark examples produced no ops at all (L0 -> escalate). An empty
<edits></edits> is well formed, so the grammar cannot prevent it. This script
dumps the raw generation and the prompt for a few failing examples so the cause
is visible rather than guessed at.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from semllm.engine import LlamaServer  # noqa: E402
from semllm.grammar import EDIT_SYSTEM, edits_grammar  # noqa: E402
from semllm.prompts import EditTask  # noqa: E402
from semllm.protocol import parse_edits  # noqa: E402


def main() -> int:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    rows = [json.loads(l) for l in (ROOT / "data" / "mined.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cands = [
        r
        for r in rows
        if r["repo"] == "werkzeug" and len(r["edits"]) <= 6 and len(r["before"].splitlines()) <= 260
    ]
    client = LlamaServer("127.0.0.1", 8080)
    if not client.health():
        print("server down", file=sys.stderr)
        return 2
    grammar = edits_grammar(max_edits=6)

    for i, rec in enumerate(cands[:n], 1):
        task = EditTask(path=rec["path"], source=rec["before"], intent=rec["intent"], lang="python")
        gen = client.complete(
            task.render(), system=EDIT_SYSTEM, max_tokens=256, temperature=0.0, grammar=grammar
        )
        pres = parse_edits(gen.text)
        print("=" * 74)
        print(f"[{i}] {rec['path']}  lines={task.total_lines}")
        print("INTENT :", rec["intent"])
        print("GOLD   :", [(e["op"], e["start"], e["end"]) for e in rec["edits"]])
        print("finish :", gen.finish_reason, " tokens:", gen.tokens_predicted,
              f" {gen.tokens_per_second:.1f}tok/s")
        print("RAW    :", repr(gen.text[:600]))
        print("parsed :", f"ok={pres.ok} n={len(pres.edits)} errors={pres.errors}")
        print("-" * 74)
        print("PROMPT (last 1200 chars):")
        print(task.render()[-1200:])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
