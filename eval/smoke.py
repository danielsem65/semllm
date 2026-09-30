"""End-to-end smoke test: engine -> grammar -> protocol -> apply -> verify.

Run with the local server already up, or let the script start one.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from needlecode.engine import LlamaServer  # noqa: E402
from needlecode.grammar import EDIT_SYSTEM, edits_grammar  # noqa: E402
from needlecode.prompts import EditTask  # noqa: E402
from needlecode.verify import verify_output  # noqa: E402

SOURCE = '''import hashlib


def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()


def verify_password(password: str, digest: str) -> bool:
    return hash_password(password) == digest
'''

TASKS = [
    (
        "add a salt parameter to hash_password and use it in the digest",
        "insert",
    ),
    (
        "make verify_password use a constant-time comparison instead of ==",
        "replace",
    ),
]


def main() -> int:
    client = LlamaServer()
    if not client.health():
        print("server not healthy on 127.0.0.1:8080", file=sys.stderr)
        return 2

    grammar = edits_grammar(max_edits=4)
    grammar_path = ROOT / "out" / "edits.gbnf"
    grammar_path.parent.mkdir(parents=True, exist_ok=True)
    grammar_path.write_text(grammar, encoding="utf-8")

    failures = 0
    for intent, expected in TASKS:
        task = EditTask(path="auth.py", source=SOURCE, intent=intent)
        print("=" * 72)
        print("INTENT:", intent)
        print("-" * 72)
        gen = client.complete(
            task.render(),
            system=EDIT_SYSTEM,
            max_tokens=220,
            temperature=0.0,
            grammar=grammar,
        )
        print(f"RAW ({gen.tokens_predicted} tok, {gen.tokens_per_second:.1f} tok/s):")
        print(gen.text)
        print("-" * 72)

        verdict = verify_output(gen.text, SOURCE, lang="python")
        print(verdict.summary())
        for note in verdict.notes:
            print("  note:", note)
        for issue in verdict.issues:
            print("  ", issue)
        if verdict.result and verdict.result.diff:
            print("-" * 72)
            print(verdict.result.diff)

        protocol_ok = verdict.level >= 1
        syntax_ok = verdict.level >= 3 and not any(i.level == "error" for i in verdict.issues)
        print(f"  protocol_ok={protocol_ok}  syntax_ok={syntax_ok}")
        if not protocol_ok:
            failures += 1
        print()

    print("=" * 72)
    print(
        f"{len(TASKS) - failures}/{len(TASKS)} produced protocol-valid output. "
        "A low syntax_ok count here is the expected pre-finetune baseline, not a bug."
    )
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
