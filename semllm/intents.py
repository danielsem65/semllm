"""Intent quality assessment and repair.

The miner takes commit messages as intents. That works surprisingly often and
fails in a specific, damaging way: real commit messages describe *work*, not
*instructions*. "Improve generic typing further" is a description. Training on
description-to-specific-patch pairs teaches the model to guess, because many
patches are consistent with the description and the model cannot tell which.

Two responses live here:

* :func:`score_intent` classifies an intent as specific or vague, so the problem
  is measured rather than guessed at.
* :func:`derive_intent` builds a specific intent from the *structure of the
  diff* alone, with no model and no network. It is mechanical and sometimes
  clunky, but it turns an unlearnable target into a learnable one.

The good repair uses a teacher model. This module is the fallback that costs
nothing and runs offline.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# Words that mark a message as describing activity rather than requesting an edit.
VAGUE_MARKERS = (
    "further", "improvement", "cleanup", "clean up", "misc", "refactor",
    "update", "improve", "better", "various", "some", "minor", "general",
    "typing", "type hint", "style", "format", "formatting", "docs", "doc",
    "polish", "tweak", "adjust", "bump", "lint", "pyright", "mypy", "flake8",
    "black", "ruff", "typing further", "and more", "etc", "assorted",
    "small", "little", "touch", "pass", "rename things", "rework",
)

# Tokens that look like a real code symbol.
_SNAKE = re.compile(r"\b[a-z][a-z0-9]*_[a-z0-9_]+\b")
_CAMEL = re.compile(r"\b[A-Z][a-z]+[A-Z][A-Za-z]*\b")
_CALL = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\s*\(")
_DOTTED = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_]*\b")
_QUOTED = re.compile(r"[`'\"]([^`'\"]+)[`'\"]")


@dataclass
class IntentScore:
    specific: bool
    reasons: list[str]
    symbols: list[str]

    @property
    def reason(self) -> str:
        return "; ".join(self.reasons) if self.reasons else "specific"


def extract_symbols(text: str) -> list[str]:
    found: list[str] = []
    for rx in (_QUOTED, _CALL, _SNAKE, _DOTTED, _CAMEL):
        for m in rx.finditer(text):
            tok = (m.group(1) if rx is _QUOTED else m.group(0)).strip()
            tok = tok.split("(")[0].strip()
            if len(tok) >= 4 and tok.lower() not in {
                "python", "github", "readme", "license", "import", "return",
                "def", "self", "none", "true", "false", "class",
            }:
                found.append(tok)
    out: list[str] = []
    for tok in found:
        if tok not in out:
            out.append(tok)
    return out[:6]


def score_intent(intent: str) -> IntentScore:
    """Classify an intent as specific or vague, with reasons."""
    reasons: list[str] = []
    low = intent.lower()
    symbols = extract_symbols(intent)

    hits = [w for w in VAGUE_MARKERS if w in low]
    if hits:
        reasons.append(f"vague markers {hits[:3]}")

    if not symbols:
        reasons.append("names no code symbol")

    if len(intent) < 18:
        reasons.append(f"too short ({len(intent)} chars)")

    if re.match(r"^(fix|update|improve|refactor|clean)\b", low) and not symbols:
        reasons.append("generic leading verb with no target")

    return IntentScore(specific=not reasons, reasons=reasons, symbols=symbols)


_DEF_RX = re.compile(r"^\s*(?:async\s+)?(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
_IMPORT_RX = re.compile(r"^\s*(?:from\s+([.\w]+)\s+)?import\s+([\w, ]+)")
_RETURN_RX = re.compile(r"^\s*return\b")
_IF_RX = re.compile(r"^\s*(if|elif|while|for|try|except|with|else|finally)\b")
_ASSIGN_RX = re.compile(r"^\s*(?:self\.)?([A-Za-z_][A-Za-z0-9_]*)\s*[:=]")


def enclosing_symbols(before: str, edits: list, limit: int = 3) -> list[tuple[int, str]]:
    """Find def/class names whose body encloses the edited lines.

    Returns ``(line, name)`` pairs sorted by proximity to the first edit.
    """
    lines = before.splitlines()
    if not lines:
        return []
    anchors = sorted({e["start"] if isinstance(e, dict) else e.start for e in edits})
    if not anchors:
        return []
    first = anchors[0]

    stack: list[tuple[int, str]] = []
    for i, ln in enumerate(lines, 1):
        m = _DEF_RX.match(ln)
        if m:
            indent = len(ln) - len(ln.lstrip())
            while stack and stack[-1][1].count(":") * 4 >= indent and len(stack) > 1:
                stack.pop()
            stack.append((i, m.group(2)))
    if not stack:
        return []

    best: list[tuple[int, int, str]] = []
    for line, name in stack:
        if line <= first:
            dist = first - line
            best.append((dist, line, name))
    best.sort()
    seen: set[str] = set()
    out: list[tuple[int, str]] = []
    for _d, line, name in best:
        if name in seen:
            continue
        seen.add(name)
        out.append((line, name))
        if len(out) >= limit:
            break
    return out


def classify_edits(before: str, edits: list) -> list[str]:
    """Describe what the ops do, mechanically."""
    kinds: list[str] = []
    lines = before.splitlines()
    for e in edits:
        d = e if isinstance(e, dict) else e.__dict__
        op = d["op"]
        if op == "insert":
            body = d.get("text", "")
            if _IMPORT_RX.match(body):
                kinds.append("add-import")
            elif _DEF_RX.match(body):
                kinds.append("add-definition")
            else:
                kinds.append("add-lines")
        elif op == "delete":
            body = lines[d["start"] - 1] if 0 < d["start"] <= len(lines) else ""
            if _DEF_RX.match(body):
                kinds.append("remove-definition")
            else:
                kinds.append("remove-lines")
        else:
            body = d.get("text", "")
            if _DEF_RX.match(body):
                kinds.append("rewrite-definition")
            elif _RETURN_RX.match(body):
                kinds.append("change-return")
            elif _IF_RX.match(body):
                kinds.append("add-or-change-control-flow")
            elif _ASSIGN_RX.match(body):
                kinds.append("change-assignment")
            else:
                kinds.append("rewrite")
    out: list[str] = []
    for k in kinds:
        if k not in out:
            out.append(k)
    return out


_VERB = {
    "add-import": "Import",
    "add-definition": "Add",
    "add-lines": "Add",
    "remove-definition": "Remove",
    "remove-lines": "Remove",
    "rewrite-definition": "Rewrite",
    "change-return": "Change the return value of",
    "add-or-change-control-flow": "Adjust control flow in",
    "change-assignment": "Update the assignment in",
    "rewrite": "Update",
}


def derive_intent(before: str, edits: list, *, fallback: str = "") -> tuple[str, bool]:
    """Build a specific intent from diff structure. Returns (intent, is_derived)."""
    syms = enclosing_symbols(before, edits)
    kinds = classify_edits(before, edits)
    if not kinds or not syms:
        return (fallback or "Update this file."), False

    verb = _VERBOB = _VERB.get(kinds[0], "Update")
    names = ", ".join(f"`{n}`" for _l, n in syms)
    plural = "s" if len(syms) > 1 else ""
    return f"{verb} {names}{plural}.", True


def pick_verb(kinds: list[str]) -> str:
    for k in kinds:
        if k in _VERB:
            return _VERB[k]
    return "Update"
