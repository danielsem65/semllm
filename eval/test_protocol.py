"""Protocol, apply and verify tests. No model required.

These are the invariants the rest of the system assumes. If tree-sitter or a
grammar generation changes underneath, this is what catches it.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# The ladder deliberately degrades to compile() + empty-block scan when
# tree-sitter is absent (AGENTS.md 5.1). That is correct on-device behaviour, but
# it means a missing tree-sitter shows up here as a confusing *routing* failure
# rather than an environment error. Fail loudly and early instead.
try:
    import tree_sitter  # noqa: F401
    import tree_sitter_python  # noqa: F401
except ImportError as exc:  # pragma: no cover
    sys.exit(
        f"ERROR: tree-sitter is not importable ({exc}).\n"
        "The ladder will silently degrade and the routing tests below will fail\n"
        "for the wrong reason. Install it, or set PYTHONPATH to the venv's\n"
        "site-packages if you are running via a copied interpreter shim."
    )

from semllm.apply import apply_edits  # noqa: E402
from semllm.grammar import edits_grammar, to_chatml  # noqa: E402
from semllm.protocol import (  # noqa: E402
    Edit,
    format_edits,
    parse_edits,
    validate,
    with_line_numbers,
)
from semllm.verify import syntax_report, verify_output  # noqa: E402

FAILS: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    if cond:
        print(f"  pass  {name}")
    else:
        print(f"  FAIL  {name}  {detail}")
        FAILS.append(name)


def test_roundtrip() -> None:
    print("protocol roundtrip")
    edits = [
        Edit("insert", 3, 3, "import os\nimport sys"),
        Edit("replace", 10, 12, "    return value"),
        Edit("delete", 20, 22),
    ]
    wire = format_edits(edits)
    res = parse_edits(wire)
    check("roundtrip preserves edits", res.edits == edits, f"got {res.edits}")
    check("roundtrip reports ok", res.ok, f"errors={res.errors}")


def test_tolerant_parse() -> None:
    print("tolerant parse of damaged output")
    cases = {
        "markdown fence": '```json\n<edits>\n{"op":"delete","start":1,"end":2}\n</edits>\n```',
        "missing close tag": '<edits>\n{"op":"delete","start":1,"end":2}',
        "trailing comma": '<edits>\n{"op":"delete","start":1,"end":2,}\n</edits>',
        "single quotes": "<edits>\n{'op':'delete','start':1,'end':2}\n</edits>",
        "truncated last row": '<edits>\n{"op":"delete","start":1,"end":2}\n{"op":"ins',
    }
    for name, raw in cases.items():
        res = parse_edits(raw)
        if name == "truncated last row":
            check(name, len(res.edits) == 1 and res.truncated, f"got {res.edits} {res.errors}")
        else:
            check(name, len(res.edits) == 1, f"got {res.edits} {res.errors}")


def test_apply() -> None:
    print("apply semantics")
    src = "a\nb\nc\nd\ne\n"
    r = apply_edits(src, [Edit("insert", 3, 3, "X\nY")])
    check("insert before line 3", r.source == "a\nb\nX\nY\nc\nd\ne\n", repr(r.source))
    r = apply_edits(src, [Edit("replace", 2, 3, "B")])
    check("replace inclusive range", r.source == "a\nB\nd\ne\n", repr(r.source))
    r = apply_edits(src, [Edit("delete", 2, 3)])
    check("delete inclusive range", r.source == "a\nd\ne\n", repr(r.source))
    r = apply_edits(src, [Edit("insert", 6, 6, "z")])
    check("insert at EOF", r.source == "a\nb\nc\nd\ne\nz\n", repr(r.source))
    r = apply_edits(src, [Edit("replace", 1, 2, "X"), Edit("insert", 5, 5, "Y")])
    check("multiple edits keep indices valid", r.source == "X\nc\nd\nY\ne\n", repr(r.source))
    r = apply_edits(src, [Edit("delete", 4, 99)])
    check("out of range is rejected", not r.ok, f"ok={r.ok}")


def test_validate() -> None:
    print("structural validation")
    src = "\n".join(f"line{i}" for i in range(1, 11))
    issues = validate([Edit("replace", 8, 12, "x")], 10)
    check("end past EOF flagged", any(i.code == "range_high" for i in issues), str(issues))
    issues = validate([Edit("replace", 6, 3, "x")], 10)
    check("inverted range flagged", any(i.code == "range_inverted" for i in issues), str(issues))
    issues = validate([Edit("replace", 2, 4, "x"), Edit("replace", 3, 5, "y")], 10)
    check("overlap flagged", any(i.code == "overlap" for i in issues), str(issues))
    issues = validate([Edit("replace", 0, 1, "x")], 10)
    check("zero start flagged", any(i.code == "range_low" for i in issues), str(issues))
    issues = validate([Edit("insert", 1, 1, "ok"), Edit("replace", 2, 3, "ok")], 10)
    check("non overlapping clean", not [i for i in issues if i.level == "error"], str(issues))


def test_syntax_ladder() -> None:
    print("syntax and structural detection")
    good = "def f(a):\n    return a\n"
    bad_colon = "def f(a)\n    return a\n"
    empty_body = "def f(a):\ndef g(b):\n    return b\n"
    unclosed = "def f(a):\n    return (1\n"
    check("good passes", syntax_report(good, "python")[0] is True)
    check("missing colon caught", syntax_report(bad_colon, "python")[0] is False)
    check("empty body caught", syntax_report(empty_body, "python")[0] is False)
    check("unclosed paren caught", syntax_report(unclosed, "python")[0] is False)
    check("unknown lang is permissive", syntax_report("anything at all {{{", "klingon")[0] is True)


def test_verdict_routing() -> None:
    print("routing")
    src = "def f():\n    return 1\n"
    good = '<edits>\n{"op":"insert","at":2,"text":"    return 2"}\n</edits>'
    v = verify_output(good, src, lang="python")
    check("clean insert routes auto_apply", v.route == "auto_apply", v.summary())
    broken = '<edits>\n{"op":"insert","at":1,"text":"def g():"}\n</edits>'
    v2 = verify_output(broken, src, lang="python")
    check("broken insert does not auto_apply", v2.route != "auto_apply", v2.summary())
    v3 = verify_output("total nonsense", src, lang="python")
    check("garbage escalates", v3.route == "escalate", v3.summary())


def test_grammar_shape() -> None:
    print("grammar shape")
    g = edits_grammar(max_edits=3)
    check("has root rule", g.startswith("root ::="))
    check("all three ops present", all(o in g for o in ("insert", "replace", "delete")))
    check("newline excluded from string body", "\\n" in g)
    check("chatml closes think block", "<think>" in to_chatml("hi") and "</think>" in to_chatml("hi"))


def test_numbered_view() -> None:
    print("numbered view")
    src = "a\nb\nc"
    numbered = with_line_numbers(src)
    lines = numbered.splitlines()
    check("one line per source line", len(lines) == 3, repr(numbered))
    check("numbers start at 1", lines[0].split()[0] == "1", repr(lines[0]))
    check("source text preserved", [ln.split(maxsplit=1)[1] for ln in lines] == ["a", "b", "c"])


def main() -> int:
    for fn in (
        test_roundtrip,
        test_tolerant_parse,
        test_apply,
        test_validate,
        test_syntax_ladder,
        test_verdict_routing,
        test_grammar_shape,
        test_numbered_view,
    ):
        fn()
        print()
    if FAILS:
        print(f"{len(FAILS)} FAILURES: {FAILS}")
        return 1
    print("all protocol tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
