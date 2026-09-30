"""Prompt construction for the edit task.

The prompt has three parts and nothing else: the system contract, a numbered
view of the file, and the intent. Retrieval is expected to have already happened
upstream, so the block is a window of a file rather than the whole file.

Keeping the prompt this flat is deliberate. Every token spent describing the
task is a token stolen from the file, and on a 1B model the marginal value of
prose instructions is close to zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .grammar import EDIT_SYSTEM
from .protocol import with_line_numbers


@dataclass
class EditTask:
    path: str
    source: str
    intent: str
    lang: str = "python"
    window: tuple[int, int] | None = None
    extra_context: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def total_lines(self) -> int:
        return len(self.source.splitlines())

    def windowed_source(self, *, pad: int = 0) -> str:
        if self.window is None:
            return self.source
        lo = max(1, self.window[0] - pad)
        hi = min(self.total_lines, self.window[1] + pad)
        return "\n".join(self.source.splitlines()[lo - 1 : hi])

    def render(self, *, pad: int = 3, numbered: bool = True) -> str:
        body = self.windowed_source(pad=pad)
        if numbered:
            lo = 1 if self.window is None else max(1, self.window[0] - pad)
            body = with_line_numbers(body, width=max(4, len(str(self.total_lines))))
            body = body.replace(
                f"   {lo} ", f"   {lo} ", 1
            )
        parts = [f"<file path={self.path}>", body, "</file>"]
        if self.extra_context.strip():
            parts += ["<context>", self.extra_context.strip(), "</context>"]
        parts += [f"<intent>{self.intent.strip()}</intent>", "Emit the edits now."]
        return "\n".join(parts)


def render_batch(tasks: Sequence[EditTask], **kw) -> list[str]:
    return [t.render(**kw) for t in tasks]


def extraction_task(schema_name: str, text: str, *, instruction: str = "") -> EditTask:
    return EditTask(
        path=schema_name,
        source=text,
        intent=instruction or f"Extract the structured record named {schema_name}.",
        lang="text",
    )
