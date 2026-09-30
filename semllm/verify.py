"""Verification ladder.

A small model cannot be trusted, but its output can be *checked*. Each rung of the
ladder is cheap, deterministic and runs on-device, so the expensive decision
(apply, ask, or escalate) is made by cheap code rather than by the model's own
confidence.

    L0  parse        did the output conform to the edit protocol
    L1  structural   are line ranges in bounds, non-overlapping, non-degenerate
    L2  syntax       does the patched file still parse (tree-sitter)
    L3  semantic     did the edit do something coherent rather than churn

The resulting score is a routing signal, not a probability.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .apply import ApplyResult, apply_edits
from .protocol import Edit, Issue, has_errors, parse_edits, strip_line_numbers

_LANG_CACHE: dict[str, object] = {}


def _get_language(lang: str):
    if lang in _LANG_CACHE:
        return _LANG_CACHE[lang]
    try:
        from tree_sitter import Language

        if lang == "python":
            import tree_sitter_python as mod

            language = Language(mod.language())
        else:
            return None
    except Exception:
        return None
    _LANG_CACHE[lang] = language
    return language


def _empty_blocks(source: str, lang: str) -> int:
    """Count block nodes that ended up with no children.

    tree-sitter is error tolerant in a way that matters here: given

        def f() -> int:
        def g() -> int:
            return 1

    it does not emit an ERROR node. It emits ``f`` with an *empty* block and then a
    well-formed ``g``, and reports ``has_error == False``. A function whose body
    vanished is exactly the kind of breakage this ladder exists to catch, so the
    empty block is detected explicitly rather than trusted to the parser.
    """
    language = _get_language(lang)
    if language is None:
        return 0
    try:
        from tree_sitter import Parser

        try:
            parser = Parser(language)
        except TypeError:
            parser = Parser()
            parser.language = language
        tree = parser.parse(source.encode("utf-8"))
    except Exception:
        return 0

    empty = 0
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type in ("block", "class_body", "function_definition", "class_definition"):
            named = [c for c in node.children if c.is_named]
            if node.type in ("block", "class_body") and not named:
                empty += 1
        stack.extend(node.children)
    return empty


def _compile_ok(source: str) -> bool:
    """Authoritative Python check via the real compiler.

    Available whenever a CPython interpreter is in the loop, which covers the
    training and evaluation pipeline. The on-device path has no interpreter, so
    it falls back to tree-sitter plus the structural checks above.
    """
    try:
        compile(source, "<patched>", "exec")
        return True
    except SyntaxError:
        return False
    except (ValueError, RecursionError, MemoryError):
        return False


def syntax_report(source: str, lang: str = "python") -> tuple[bool, str | None, str]:
    """Return (clean, reason, engine) after every available check."""
    if lang == "python":
        if not _compile_ok(source):
            return False, "python compile() rejected the patched file", "compile"
    clean, supported = syntax_ok(source, lang)
    if not supported:
        return True, None, "none"
    if not clean:
        return False, "tree-sitter reported an ERROR node", "tree-sitter"
    empties = _empty_blocks(source, lang)
    if lang == "python" and empties:
        return False, f"{empties} empty function/class body/bodies", "tree-sitter+structural"
    return True, None, "compile" if lang == "python" else "tree-sitter"


def syntax_ok(source: str, lang: str = "python") -> tuple[bool, bool]:
    """Return (parses_cleanly, supported). ``has_error`` False means clean."""
    language = _get_language(lang)
    if language is None:
        return True, False
    try:
        from tree_sitter import Parser

        try:
            parser = Parser(language)
        except TypeError:
            parser = Parser()
            parser.language = language
        tree = parser.parse(source.encode("utf-8"))
        return (not tree.root_node.has_error), True
    except Exception:
        return True, False


@dataclass
class Verdict:
    level: int
    score: float
    issues: list[Issue] = field(default_factory=list)
    result: ApplyResult | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.result is not None and self.result.ok and bool(self.result.diff.strip())

    @property
    def route(self) -> str:
        if self.level >= 4 and self.score >= 0.80:
            return "auto_apply"
        if self.level >= 3 and self.score >= 0.55:
            return "confirm"
        if self.level >= 1:
            return "review"
        return "escalate"

    def summary(self) -> str:
        return (
            f"L{self.level} score={self.score:.2f} route={self.route} "
            f"issues={len(self.issues)}"
        )


def verify_output(
    raw: str,
    source: str,
    *,
    lang: str = "python",
    source_is_numbered: bool = False,
    min_delta_lines: int = 1,
) -> Verdict:
    """Run the full ladder over raw model output."""
    notes: list[str] = []

    if source_is_numbered:
        source = strip_line_numbers(source)

    parsed = parse_edits(raw)
    if not parsed.edits:
        return Verdict(
            level=0,
            score=0.0,
            issues=[Issue("error", "parse", e) for e in parsed.errors] or [Issue("error", "parse", "no edits")],
            notes=notes,
        )

    baseline_clean, baseline_reason, _ = syntax_report(source, lang)
    if not baseline_clean:
        notes.append(f"source file is already invalid ({baseline_reason}); syntax rung is advisory")

    applied = apply_edits(source, parsed.edits)
    issues: list[Issue] = [Issue("error", "parse", e) for e in parsed.errors]
    issues += applied.issues

    if not applied.ok:
        return Verdict(level=1, score=0.15, issues=issues, result=applied, notes=notes)

    score = 0.5
    if parsed.truncated:
        score -= 0.25
        notes.append("output was truncated")
    if parsed.errors:
        score -= 0.15

    level = 2
    if applied.diff.strip():
        level = 3
        score += 0.15
    else:
        notes.append("patch was a no-op")
        score -= 0.2

    clean, reason, engine = syntax_report(applied.source, lang)
    if engine == "none":
        notes.append(f"no syntax engine for {lang!r}; syntax rung skipped")
    elif clean:
        level = 4
        score += 0.20
        if not baseline_clean:
            notes.append("patch repaired a previously invalid file")
            score += 0.05
    elif baseline_clean:
        level = 2
        score -= 0.40
        issues.append(Issue("error", "syntax", f"{reason} [{engine}]"))
    else:
        level = 2
        score -= 0.10
        notes.append(f"patch is invalid but so was the original ({reason})")
        issues.append(Issue("warn", "syntax", reason))

    before = source.splitlines()
    after = applied.source.splitlines()
    delta = abs(len(after) - len(before))
    if delta > max(8, len(before)):
        score -= 0.15
        issues.append(Issue("warn", "runaway", f"patch changed line count by {delta}"))

    score = max(0.0, min(1.0, score))
    return Verdict(level=level, score=score, issues=issues, result=applied, notes=notes)


def verify_edits(
    edits: Sequence[Edit], source: str, *, lang: str = "python"
) -> Verdict:
    from .protocol import format_edits

    return verify_output(format_edits(edits), source, lang=lang)
