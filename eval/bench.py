"""Benchmark SemLLM against mined ground truth.

This is the measurement that matters. The numbers in AGENTS.md 5.4 (100%
protocol compliance, 0% semantic correctness) came from two hand-written
examples and are not a real measurement. This script produces a real one.

The split is held out BY REPO. Splitting by example would let the model memorise
repositories instead of learning the protocol, which is exactly the failure the
repo-disjoint split exists to prevent.

Usage
-----
    python eval/bench.py --data data/mined.jsonl --n 50
    python eval/bench.py --intent data/relabeled.jsonl     # after relabeling
    python eval/bench.py --n 50 --holdout itsdangerous     # explicit repo

Needs a llama-server already listening on 127.0.0.1:8080, or pass --model to
have the script start one.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from semllm.engine import LlamaServer  # noqa: E402
from semllm.grammar import EDIT_SYSTEM, edits_grammar  # noqa: E402
from semllm.protocol import parse_edits  # noqa: E402
from semllm.prompts import EditTask  # noqa: E402
from semllm.verify import verify_output  # noqa: E402


@dataclass
class Row:
    repo: str
    path: str
    intent: str
    n_gold: int
    protocol_ok: bool = False
    op_match: bool = False
    line_hit: bool = False
    exact_match: bool = False
    syntax_ok: bool = False
    no_op: bool = False
    level: int = 0
    score: float = 0.0
    route: str = "-"
    tok_s: float = 0.0
    n_pred: int = 0
    error: str = ""
    notes: list[str] = field(default_factory=list)


def gold_keys(rec: dict) -> list[tuple[str, int, int]]:
    return [(e["op"], int(e["start"]), int(e["end"])) for e in rec["edits"]]


def pred_keys(edits) -> list[tuple[str, int, int]]:
    return [(e.op, e.start, e.end) for e in edits]


def score_one(pred, gold: list[tuple[str, int, int]]) -> tuple[bool, bool, bool]:
    """Return (op_match, line_hit, exact_match).

    op_match  - predicted op types match gold op types as a multiset
    line_hit  - at least one predicted op lands on a gold line range
    exact     - identical op/line multiset
    """
    if not pred:
        return False, False, False
    p, g = pred_keys(pred), gold
    op_match = Counter(x[0] for x in p) == Counter(x[0] for x in g)
    gold_ranges = {(s, e) for _, s, e in g}
    line_hit = any((s, e) in gold_ranges for _, s, e in p)
    exact = Counter(p) == Counter(g)
    return op_match, line_hit, exact


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "mined.jsonl"))
    ap.add_argument("--intent", default=None, help="jsonl whose 'intent' overrides the mined one")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--holdout", default=None, help="repo to hold out; default = last repo alphabetically")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--max-edits", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--max-lines", type=int, default=260)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-chars", type=int, default=4000)
    ap.add_argument("--out", default=str(ROOT / "out" / "bench.json"))
    args = ap.parse_args()

    data = Path(args.data)
    if not data.exists():
        print(f"missing {data}", file=sys.stderr)
        return 1
    rows = [json.loads(l) for l in data.read_text(encoding="utf-8").splitlines() if l.strip()]

    if args.intent:
        relabeled = {
            (r["repo"], r["commit"]): r["intent"]
            for r in (
                json.loads(l)
                for l in Path(args.intent).read_text(encoding="utf-8").splitlines()
                if l.strip()
            )
        }
        hit = 0
        for r in rows:
            key = (r["repo"], r["commit"])
            if key in relabeled:
                r["intent"] = relabeled[key]
                hit += 1
        print(f"intents overridden from {args.intent}: {hit}/{len(rows)}")

    repos = sorted({r["repo"] for r in rows})
    holdout = args.holdout or repos[-1]
    val = [r for r in rows if r["repo"] == holdout]
    if not val:
        print(f"no examples for holdout repo {holdout!r}; have {repos}", file=sys.stderr)
        return 1
    # Only score examples whose whole file fits the window we are willing to send.
    val = [r for r in val if len(r["before"].splitlines()) <= args.max_lines]
    # Only score examples the grammar can actually reach. A gold patch with
    # more ops than --max-edits can never be produced, so including it just
    # measures the cap, not the model.
    n_repos_raw = len(val)
    val = [r for r in val if len(r["edits"]) <= args.max_edits]
    n_ops_skip = n_repos_raw - len(val)
    if n_ops_skip:
        print(f"skipped {n_ops_skip} examples needing more than --max-edits={args.max_edits} ops (unreachable)")
    val = val[: args.n]
    print(f"holdout repo: {holdout}")
    print(f"repos in data: {', '.join(repos)}")
    print(f"evaluating {len(val)} examples\n")

    client = LlamaServer(args.host, args.port)
    if not client.health():
        print(f"server not healthy at {args.host}:{args.port}", file=sys.stderr)
        return 2

    grammar = edits_grammar(max_edits=args.max_edits)
    gpath = ROOT / "out" / "edits.gbnf"
    gpath.parent.mkdir(parents=True, exist_ok=True)
    gpath.write_text(grammar, encoding="utf-8")

    out_rows: list[Row] = []
    t_start = time.time()
    for i, rec in enumerate(val, 1):
        task = EditTask(path=rec["path"], source=rec["before"], intent=rec["intent"], lang="python")
        if task.total_lines > args.max_lines:
            task.window = (1, args.max_lines)
        row = Row(repo=rec["repo"], path=rec["path"], intent=rec["intent"], n_gold=len(rec["edits"]))
        try:
            gen = client.complete(
                task.render(),
                system=EDIT_SYSTEM,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                grammar=grammar,
            )
        except Exception as exc:  # noqa: BLE001
            row.error = f"{type(exc).__name__}: {exc}"
            out_rows.append(row)
            print(f"[{i}/{len(val)}] ERROR {row.error}")
            continue

        row.tok_s = gen.tokens_per_second
        pres = parse_edits(gen.text)
        pred = pres.edits
        row.n_pred = len(pred)
        row.protocol_ok = pres.ok and bool(pred)
        row.op_match, row.line_hit, row.exact_match = score_one(pred, gold_keys(rec))

        verdict = verify_output(gen.text, rec["before"], lang="python")
        row.level = verdict.level
        row.score = verdict.score
        row.route = verdict.route
        row.syntax_ok = bool(verdict.result) and not any(i2.level == "error" for i2 in verdict.issues)
        if verdict.result and not (verdict.result.diff or "").strip():
            row.no_op = True

        out_rows.append(row)
        flag = "EXACT" if row.exact_match else ("line" if row.line_hit else "     ")
        print(
            f"[{i}/{len(val)}] {flag} proto={int(row.protocol_ok)} op={int(row.op_match)} "
            f"syn={int(row.syntax_ok)} L{row.level} {row.route:10} {row.tok_s:4.1f}tok/s "
            f"gold={row.n_gold} pred={row.n_pred}"
        )

    wall = time.time() - t_start

    def pct(n: int) -> str:
        return f"{100.0 * n / max(1, len(out_rows)):5.1f}%"

    print("\n" + "=" * 68)
    print(f"BENCHMARK  holdout={holdout}  n={len(out_rows)}  wall={wall:.0f}s")
    print("=" * 68)
    print(f"  protocol ok    {sum(r.protocol_ok for r in out_rows):3}/{len(out_rows)}  {pct(sum(r.protocol_ok for r in out_rows))}")
    print(f"  op type match  {sum(r.op_match for r in out_rows):3}/{len(out_rows)}  {pct(sum(r.op_match for r in out_rows))}")
    print(f"  line hit       {sum(r.line_hit for r in out_rows):3}/{len(out_rows)}  {pct(sum(r.line_hit for r in out_rows))}")
    print(f"  EXACT match    {sum(r.exact_match for r in out_rows):3}/{len(out_rows)}  {pct(sum(r.exact_match for r in out_rows))}")
    print(f"  syntax ok      {sum(r.syntax_ok for r in out_rows):3}/{len(out_rows)}  {pct(sum(r.syntax_ok for r in out_rows))}")
    print(f"  no-op patch    {sum(r.no_op for r in out_rows):3}/{len(out_rows)}  {pct(sum(r.no_op for r in out_rows))}")
    print(f"  errors         {sum(1 for r in out_rows if r.error):3}/{len(out_rows)}")
    print("\n  route distribution:")
    for route, n in Counter(r.route for r in out_rows).most_common():
        print(f"    {route:12} {n:3}  {pct(n)}")
    speeds = [r.tok_s for r in out_rows if r.tok_s > 0]
    if speeds:
        print(f"\n  tok/s  median {statistics.median(speeds):.1f}  min {min(speeds):.1f}  max {max(speeds):.1f}")
    print("\n  ladder level distribution:")
    for lvl, n in sorted(Counter(r.level for r in out_rows).items()):
        print(f"    L{lvl}          {n:3}")

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(
        json.dumps(
            {
                "holdout": holdout,
                "n": len(out_rows),
                "wall_s": round(wall, 1),
                "data": str(data),
                "intent": args.intent,
                "rows": [r.__dict__ for r in out_rows],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nwrote {outp}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
