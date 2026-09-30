"""Apply edit-protocol operations to source text and produce a diff."""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Sequence

from .protocol import Edit, Issue, has_errors, validate


@dataclass
class ApplyResult:
    ok: bool
    source: str
    issues: list[Issue]
    applied: int = 0
    diff: str = ""

    @property
    def changed(self) -> bool:
        return self.ok and self.source != self._original

    _original: str = ""


def _insert_at(lines: list[str], at: int, text: str) -> list[str]:
    idx = max(0, min(len(lines), at - 1))
    block = text.split("\n")
    return lines[:idx] + block + lines[idx:]


def apply_edits(source: str, edits: Sequence[Edit], *, allow_invalid: bool = False) -> ApplyResult:
    """Apply edits to ``source``.

    ``insert`` places text immediately before ``at``. ``replace`` and ``delete``
    operate on the inclusive 1-based range ``start..end``. Edits are applied from
    the bottom of the file upward so that earlier line numbers stay valid.
    """
    original_lines = source.splitlines()
    issues = validate(edits, len(original_lines))

    if has_errors(issues) and not allow_invalid:
        return ApplyResult(
            ok=False, source=source, issues=issues, applied=0, diff="", _original=source
        )

    lines = list(original_lines)
    ordered = sorted(edits, key=lambda e: (e.start, e.end), reverse=True)
    applied = 0
    for e in ordered:
        if e.op == "insert":
            lines = _insert_at(lines, e.start, e.text)
            applied += 1
        elif e.op == "delete":
            s = max(0, e.start - 1)
            t = min(len(lines), e.end)
            if s < t:
                del lines[s:t]
                applied += 1
        elif e.op == "replace":
            s = max(0, e.start - 1)
            t = min(len(lines), e.end)
            block = e.text.split("\n")
            lines = lines[:s] + block + lines[t:]
            applied += 1

    new_source = "\n".join(lines)
    if original_lines:
        new_source += "\n" if source.endswith("\n") or not new_source else ""

    diff = "".join(
        difflib.unified_diff(
            source.splitlines(keepends=True),
            new_source.splitlines(keepends=True),
            fromfile="a",
            tofile="b",
            n=3,
        )
    )

    return ApplyResult(
        ok=True,
        source=new_source,
        issues=issues,
        applied=applied,
        diff=diff,
        _original=source,
    )


def gold_diff(before: str, after: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile="gold-before",
            tofile="gold-after",
            n=3,
        )
    )
