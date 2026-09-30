"""Turn a before/after pair into gold edit operations.

Uses :class:`difflib.SequenceMatcher` over line lists rather than parsing unified
diff text, because the caller already has both revisions in hand and opcodes map
directly onto the line numbers the model is shown.

The result is ground truth in exactly the wire format the model is trained to
emit, which is the point: the benchmark and the training targets come from the
same converter, so a score on the benchmark means something about the protocol
and not just about matching a diff renderer.
"""

from __future__ import annotations

import difflib
from dataclasses import dataclass
from typing import Sequence

from semllm.protocol import Edit

# Hunk-level noise that makes a commit useless as a training target.
MAX_CHANGED_LINES = 40
MIN_CHANGED_LINES = 1


@dataclass
class GoldExample:
    path: str
    before: str
    after: str
    intent: str
    edits: list[Edit]
    commit: str = ""
    n_lines_before: int = 0

    @property
    def n_changed(self) -> int:
        return sum(max(e.end - e.start + 1, 1) for e in self.edits)


def opcodes_to_edits(before_lines: Sequence[str], after_lines: Sequence[str]) -> list[Edit]:
    """Convert SequenceMatcher opcodes into non-overlapping line edits.

    1-based inclusive coordinates, matching the numbered view handed to the model.
    An ``insert`` is placed immediately before the line it precedes; a ``replace``
    covers the deleted span and carries the replacement text.
    """
    edits: list[Edit] = []
    sm = difflib.SequenceMatcher(a=list(before_lines), b=list(after_lines), autojunk=False)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        if tag == "insert":
            at = i1 + 1
            text = "\n".join(after_lines[j1:j2])
            if at <= 1:
                edits.append(Edit("insert", 1, 1, text))
            else:
                edits.append(Edit("insert", at, at, text))
        elif tag == "delete":
            if i2 > i1:
                edits.append(Edit("delete", i1 + 1, i2))
        elif tag == "replace":
            text = "\n".join(after_lines[j1:j2])
            if text.strip():
                edits.append(Edit("replace", i1 + 1, i2, text))
            else:
                if i2 > i1:
                    edits.append(Edit("delete", i1 + 1, i2))
                if j2 > j1:
                    edits.append(Edit("insert", i1 + 1, i1 + 1, text))
    return edits


def build_gold(
    path: str, before: str, after: str, intent: str, *, commit: str = ""
) -> GoldExample | None:
    """Build a gold example, or return ``None`` if the commit is unsuitable."""
    before_lines = before.splitlines()
    after_lines = after.splitlines()
    if not before_lines or not after_lines:
        return None
    if before == after:
        return None

    edits = opcodes_to_edits(before_lines, after_lines)
    if not edits:
        return None

    changed = sum(
        (e.end - e.start + 1) if e.op in ("replace", "delete") else len(e.text.split("\n"))
        for e in edits
    )
    if changed < MIN_CHANGED_LINES or changed > MAX_CHANGED_LINES:
        return None

    return GoldExample(
        path=path,
        before=before,
        after=after,
        intent=intent.strip(),
        edits=edits,
        commit=commit,
        n_lines_before=len(before_lines),
    )


def intent_from_message(message: str, *, min_len: int = 12, max_len: int = 200) -> str | None:
    """Turn a commit message into an instruction, dropping the unusable ones.

    A large fraction of real commit messages are noise: ``fix``, ``wip``,
    ``bump version``, merge markers. Those make worse training targets than no
    data at all, because the model learns to guess rather than to read.
    """
    if not message:
        return None
    first = message.strip().splitlines()[0].strip()
    if not first:
        return None
    low = first.lower()
    banned = (
        "merge ", "revert", "bump ", "wip", "fixup", "squash", "bumpversion",
        "initial commit", "update readme", "add readme", "fix typo", "typo",
        "release", "version bump", "fix broken", "minor", "temp", "test",
    )
    if any(low.startswith(b) or low == b.strip() for b in banned):
        return None
    if len(first) < min_len or len(first) > max_len:
        return None
    if not any(ch.isalpha() for ch in first):
        return None
    return first[0].upper() + first[1:]
