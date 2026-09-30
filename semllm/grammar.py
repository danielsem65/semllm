"""GBNF grammars for constrained decoding.

The point of this module is the same as the point of Needle: never let the model
emit a token that cannot be part of a valid answer. Structure is constrained
exactly; the free-text ``text`` payload is constrained only to be correctly
escaped, because fully constraining arbitrary source code is not possible and
would exclude the correct answer more often than it would exclude a wrong one.

The split matters. Getting ``{"op":"rep"`` wrong is impossible. Getting the code
inside ``text`` wrong is still possible, and that is what the verification ladder
and the confidence head are for.
"""

from __future__ import annotations

INT = '[1-9] | [1-9][0-9] | [1-9][0-9][0-9] | [1-9][0-9][0-9][0-9] | [1-9][0-9][0-9][0-9][0-9]'

_STRING_BODY = (
    '( [^"\\\\\\n]'
    ' | "\\\\" ( ["\\\\/bfnrt] | "u" [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] [0-9a-fA-F] )'
    " )*"
)

EDIT_INSERT = '"{\\"op\\":\\"insert\\",\\"at\\": " number ", \\"text\\": " string "}"'
EDIT_REPLACE = '"{\\"op\\":\\"replace\\",\\"start\\": " number ", \\"end\\": " number ", \\"text\\": " string "}"'
EDIT_DELETE = '"{\\"op\\":\\"delete\\",\\"start\\": " number ", \\"end\\": " number "}"'


def edits_grammar(max_edits: int = 8, *, allow_empty: bool = False) -> str:
    """Grammar for a full ``<edits>`` block.

    One edit per physical line is enforced by excluding a raw newline from the
    string body, so ``\\n`` escapes carry the line structure instead.
    """
    body = f"edit (\"\\n\" edit){{0,{max(1, max_edits - 1)}}}"
    if allow_empty:
        return "\n".join(
            [
                'root ::= "<edits>" "\\n" body? "</edits>"',
                "body ::= edit+",
                "edit ::= " + " | ".join([EDIT_INSERT, EDIT_REPLACE, EDIT_DELETE]),
                f"number ::= ({INT})",
                f'string ::= "\\"" {_STRING_BODY} "\\""',
            ]
        )
    return "\n".join(
        [
            'root ::= "<edits>" "\\n" edit+ "</edits>"',
            "edit ::= " + " | ".join([EDIT_INSERT, EDIT_REPLACE, EDIT_DELETE]),
            f"number ::= ({INT})",
            f'string ::= "\\"" {_STRING_BODY} "\\""',
        ]
    )


def intent_grammar(max_chars: int = 240) -> str:
    """Grammar for a short one-line natural-language intent."""
    nl = "\\n"
    return "\n".join(
        [
            f'root ::= "<intent>" [^{nl}]{{1,{max_chars}}} "</intent>"',
        ]
    )


def to_chatml(user: str, system: str | None = None) -> str:
    """Render a ChatML prompt with the thinking block pre-closed.

    MiniCPM5 is a hybrid-reasoning model and will open a ``<think>`` block by
    default. Pre-closing it keeps the model in no-think mode, which is what an
    edit-emitting model wants: the answer is a patch, not an essay about a patch.
    """
    parts: list[str] = []
    if system:
        parts.append(f"<|im_start|>system\n{system}<|im_end|>")
    parts.append(f"<|im_start|>user\n{user}<|im_end|>")
    parts.append("<|im_start|>assistant\n<think>\n</think>\n")
    return "\n".join(parts)


EDIT_SYSTEM = (
    "You are a code editing engine. You never explain. You never write prose. "
    "You read a numbered file and an intent, and you reply with one or more edit "
    "operations inside an <edits> block. Line numbers are 1-based and inclusive. "
    "Prefer the smallest edit that fully satisfies the intent."
)
