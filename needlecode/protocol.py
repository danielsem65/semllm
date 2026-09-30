"""Wire format, parser and validator for the Needle edit protocol.

The protocol is a typed edit language. A model never emits free-form code; it
emits a small set of line-oriented operations against a numbered view of a file.
This collapses the output space enough for a ~1B model to be competent and makes
every output mechanically verifiable.

Wire format
-----------
    <edits>
    {"op":"insert","at":12,"text":"x = 1\ny = 2"}
    {"op":"replace","start":42,"end":43,"text":"..."}
    {"op":"delete","start":7,"end":9}
    </edits>

Each op has a fixed key set. Newlines inside ``text`` are escaped as ``\\n`` so
that one edit occupies exactly one physical line, which is what makes the GBNF
grammar in :mod:`needlecode.grammar` tractable.

Line numbers are 1-based and inclusive, matching how files are displayed to
humans and to the model.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

OPEN_TAG = "<edits>"
CLOSE_TAG = "</edits>"

OP_KEYS: dict[str, tuple[str, ...]] = {
    "insert": ("op", "at", "text"),
    "replace": ("op", "start", "end", "text"),
    "delete": ("op", "start", "end"),
}

_FENCE_RE = re.compile(r"^```[a-zA-Z0-9_+-]*\s*$")
_LINE_RE = re.compile(r"^(\d+)[|:\t ]")


class ProtocolError(ValueError):
    """Raised when model output cannot be coerced into the edit protocol."""


@dataclass(frozen=True)
class Edit:
    op: str
    start: int
    end: int
    text: str = ""

    def to_dict(self) -> dict[str, Any]:
        if self.op == "insert":
            return {"op": "insert", "at": self.start, "text": self.text}
        d: dict[str, Any] = {"op": self.op, "start": self.start, "end": self.end}
        if self.op == "replace":
            d["text"] = self.text
        return d

    def to_wire(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, separators=(",", ":"))

    @property
    def end_exclusive(self) -> int:
        return self.end + 1 if self.op in ("replace", "delete") else self.start


@dataclass
class ParseResult:
    edits: list[Edit] = field(default_factory=list)
    ok: bool = False
    truncated: bool = False
    errors: list[str] = field(default_factory=list)


def format_edits(edits: Sequence[Edit], *, fenced: bool = False) -> str:
    body = "\n".join(e.to_wire() for e in edits)
    out = f"{OPEN_TAG}\n{body}\n{CLOSE_TAG}"
    if fenced:
        out = f"```json\n{out}\n```"
    return out


def _strip_fences(raw: str) -> str:
    lines = [ln for ln in raw.splitlines() if not _FENCE_RE.match(ln.strip())]
    return "\n".join(lines)


def _coerce_obj(obj: dict[str, Any]) -> Edit:
    op = obj.get("op")
    if op not in OP_KEYS:
        raise ProtocolError(f"unknown op {op!r}")
    if op == "insert":
        at = int(obj["at"])
        return Edit(op="insert", start=at, end=at, text=str(obj.get("text", "")))
    start = int(obj["start"])
    end = int(obj["end"])
    text = str(obj["text"]) if op == "replace" else ""
    return Edit(op=op, start=start, end=end, text=text)


def parse_edits(raw: str) -> ParseResult:
    """Parse model output into edits, tolerating the usual small-model damage.

    Tolerated: markdown fences, a missing close tag, a truncated final line,
    single-quoted JSON, trailing commas, and blank lines. Anything that cannot be
    recovered is reported in ``errors`` rather than raised, so a partial answer
    can still be scored.
    """
    res = ParseResult()
    if not raw or not raw.strip():
        res.errors.append("empty output")
        return res

    body = _strip_fences(raw)
    if OPEN_TAG in body:
        body = body.split(OPEN_TAG, 1)[1]
    if CLOSE_TAG in body:
        body = body.split(CLOSE_TAG, 1)[0]

    rows: list[str] = []
    for ln in body.splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("{"):
            rows.append(s)
        elif rows:
            rows[-1] += s
    if not rows:
        res.errors.append("no candidate edit rows found")
        return res

    if not body.rstrip().endswith(("}", '"')):
        res.truncated = True

    for i, row in enumerate(rows):
        if res.truncated and i == len(rows) - 1:
            res.errors.append(f"dropped truncated trailing edit: {row[:60]!r}")
            continue
        candidate = row
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            fixed = re.sub(r",\s*([}\]])", r"\1", candidate)
            fixed = re.sub(r"(?<!\\)'", '"', fixed)
            try:
                obj = json.loads(fixed)
            except json.JSONDecodeError as exc:
                res.errors.append(f"row {i}: {exc.msg}")
                continue
        if not isinstance(obj, dict):
            res.errors.append(f"row {i}: not an object")
            continue
        try:
            res.edits.append(_coerce_obj(obj))
        except (ProtocolError, KeyError, ValueError, TypeError) as exc:
            res.errors.append(f"row {i}: {exc}")

    res.ok = bool(res.edits) and not res.errors
    return res


def with_line_numbers(source: str, *, width: int = 4) -> str:
    lines = source.splitlines()
    w = max(width, len(str(len(lines))))
    return "\n".join(f"{i:>{w}} {ln}" for i, ln in enumerate(lines, 1))


def strip_line_numbers(block: str) -> str:
    out: list[str] = []
    for ln in block.splitlines():
        out.append(_LINE_RE.sub("", ln, count=1))
    return "\n".join(out)


@dataclass
class Issue:
    level: str
    code: str
    detail: str

    def __str__(self) -> str:
        return f"[{self.level}] {self.code}: {self.detail}"


def validate(edits: Sequence[Edit], n_lines: int) -> list[Issue]:
    """Structural checks that do not require executing anything."""
    issues: list[Issue] = []
    if not edits:
        issues.append(Issue("warn", "empty", "no edits produced"))
        return issues

    for i, e in enumerate(edits):
        if e.op not in OP_KEYS:
            issues.append(Issue("error", "unknown_op", f"edit {i}: {e.op}"))
            continue
        if e.start < 1:
            issues.append(Issue("error", "range_low", f"edit {i}: start {e.start} < 1"))
        if e.op in ("replace", "delete"):
            if e.end < e.start:
                issues.append(
                    Issue("error", "range_inverted", f"edit {i}: end {e.end} < start {e.start}")
                )
            if e.end > n_lines:
                issues.append(
                    Issue("error", "range_high", f"edit {i}: end {e.end} > file length {n_lines}")
                )
        else:
            if e.start > n_lines + 1:
                issues.append(
                    Issue("error", "insert_past_eof", f"edit {i}: at {e.start} > {n_lines + 1}")
                )
        if e.op in ("insert", "replace") and not e.text.strip():
            issues.append(Issue("warn", "empty_text", f"edit {i}: blank text"))

    spans = [
        (e.start, e.end_exclusive, i) for i, e in enumerate(edits) if e.op in ("replace", "delete")
    ]
    spans.sort()
    for (s1, e1, i1), (s2, e2, i2) in zip(spans, spans[1:]):
        if s2 < e1:
            issues.append(Issue("error", "overlap", f"edits {i1} and {i2} overlap"))
    return issues


def has_errors(issues: Iterable[Issue]) -> bool:
    return any(i.level == "error" for i in issues)
