"""Minimal GGUF metadata reader.

Only enough of the format to recover metadata values, principally
``tokenizer.chat_template``. Avoids a dependency and works on a partially
downloaded file by streaming, which matters on a flaky connection.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"

UINT8, INT8, UINT16, INT16, UINT32, INT32, FLOAT32, BOOL, STRING, ARRAY, UINT64, INT64, FLOAT64 = range(13)

_FMT = {
    UINT8: "<B", INT8: "<b", UINT16: "<H", INT16: "<h", UINT32: "<I", INT32: "<i",
    FLOAT32: "<f", UINT64: "<Q", INT64: "<q", FLOAT64: "<d",
}


class R:
    def __init__(self, f: BinaryIO):
        self.f = f

    def raw(self, n: int) -> bytes:
        return self.f.read(n)

    def scalar(self, t: int) -> Any:
        if t == BOOL:
            return bool(self.f.read(1)[0])
        if t == STRING:
            n = struct.unpack("<Q", self.f.read(8))[0]
            return self.f.read(n).decode("utf-8", "replace")
        fmt = _FMT.get(t)
        if fmt is None:
            raise ValueError(f"unsupported scalar type {t}")
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]

    def value(self, t: int) -> Any:
        if t == ARRAY:
            et = struct.unpack("<I", self.f.read(4))[0]
            n = struct.unpack("<Q", self.f.read(8))[0]
            if et == STRING:
                return [self.scalar(STRING) for _ in range(n)]
            if et in _FMT or et == BOOL:
                return [self.value(et) for _ in range(n)]
            raise ValueError(f"unsupported array element type {et}")
        return self.scalar(t)


def read_metadata(path: str | Path, *, limit: int | None = None) -> dict[str, Any]:
    p = Path(path)
    with p.open("rb") as f:
        r = R(f)
        if r.raw(4) != GGUF_MAGIC:
            raise ValueError(f"{p} is not a GGUF file")
        version = struct.unpack("<I", r.raw(4))[0]
        tensor_count = struct.unpack("<Q", r.raw(8))[0]
        kv_count = struct.unpack("<Q", r.raw(8))[0]
        out: dict[str, Any] = {
            "__version__": version, "__tensors__": tensor_count, "__kv__": kv_count
        }
        for _ in range(kv_count):
            klen = struct.unpack("<Q", r.raw(8))[0]
            key = r.raw(klen).decode("utf-8", "replace")
            vtype = struct.unpack("<I", r.raw(4))[0]
            try:
                out[key] = r.value(vtype)
            except Exception as exc:
                out[key] = f"<unreadable: {exc}>"
                break
            if limit and len(out) >= limit:
                break
        return out


def main() -> None:
    path = sys.argv[1]
    want = sys.argv[2:] or ["tokenizer.chat_template"]
    md = read_metadata(path)
    for key in want:
        val = md.get(key)
        if isinstance(val, list) and len(val) > 40:
            print(f"=== {key} (list of {len(val)}) ===")
            print(val[:40])
        else:
            print(f"=== {key} ===")
            print(val)


if __name__ == "__main__":
    main()
