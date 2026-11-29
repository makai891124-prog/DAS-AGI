"""Minimal GGUF v3 reader (metadata, tensor directory, ternary dequantization).

Only what DASMind needs: the file is memory-mapped, nothing is copied until a
tensor is explicitly dequantized.  Ternary block formats follow the PrismML
llama.cpp fork (``ggml-common.h`` / ``ggml-quants.c``):

* ``Q2_0``  (type 42):  {fp16 d; uint8 qs[16]}  group 64
* ``PQ2_0`` (type 142): {fp16 d; uint8 qs[32]}  group 128

Element ``j`` of a block is ``(qs[j // 4] >> (2 * (j % 4))) & 3`` and decodes to
``(q - 1) * d`` (code 3 is unused by ternary models).
"""
from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GGUF_MAGIC = b"GGUF"

T_F32, T_F16, T_Q8_0, T_BF16, T_Q2_0, T_PQ2_0 = 0, 1, 8, 30, 42, 142

# type id -> (name, elements per block, bytes per block)
TYPE_INFO = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    8: ("Q8_0", 32, 34),
    30: ("BF16", 1, 2),
    42: ("Q2_0", 64, 18),
    142: ("PQ2_0", 128, 34),
}

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


@dataclass
class TensorInfo:
    name: str
    shape: tuple  # ggml order: shape[0] is the contiguous (row-length) dimension
    type: int
    offset: int  # absolute offset in file

    @property
    def type_name(self) -> str:
        return TYPE_INFO.get(self.type, (f"type{self.type}", 0, 0))[0]

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def n_bytes(self) -> int:
        _, blk, bs = TYPE_INFO[self.type]
        return self.n_elements // blk * bs


class GGUFFile:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._fh = open(self.path, "rb")
        self.mm = mmap.mmap(self._fh.fileno(), 0, access=mmap.ACCESS_READ)
        self.pos = 0
        if self.mm[:4] != GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file")
        self.pos = 4
        self.version = self._u32()
        if self.version < 2:
            raise ValueError(f"unsupported GGUF version {self.version}")
        n_tensors = self._u64()
        n_kv = self._u64()
        self.metadata: dict = {}
        for _ in range(n_kv):
            key = self._str()
            vtype = self._u32()
            self.metadata[key] = self._value(vtype)
        infos = []
        for _ in range(n_tensors):
            name = self._str()
            nd = self._u32()
            shape = tuple(self._u64() for _ in range(nd))
            ttype = self._u32()
            off = self._u64()
            infos.append((name, shape, ttype, off))
        align = int(self.metadata.get("general.alignment", 32))
        self.data_offset = (self.pos + align - 1) // align * align
        self.tensors = {n: TensorInfo(n, s, t, self.data_offset + o) for n, s, t, o in infos}

    # -- primitive readers -------------------------------------------------
    def _unpack(self, fmt):
        v = struct.unpack_from(fmt, self.mm, self.pos)[0]
        self.pos += struct.calcsize(fmt)
        return v

    def _u32(self):
        return self._unpack("<I")

    def _u64(self):
        return self._unpack("<Q")

    def _str(self):
        n = self._u64()
        s = bytes(self.mm[self.pos:self.pos + n]).decode("utf-8", errors="replace")
        self.pos += n
        return s

    def _value(self, vtype):
        if vtype in _SCALAR:
            return self._unpack(_SCALAR[vtype])
        if vtype == 8:
            return self._str()
        if vtype == 9:
            itype = self._u32()
            n = self._u64()
            if itype in _SCALAR and itype != 7:
                dt = np.dtype(_SCALAR[itype])
                arr = np.frombuffer(self.mm, dtype=dt, count=n, offset=self.pos).copy()
                self.pos += n * dt.itemsize
                return arr
            return [self._value(itype) for _ in range(n)]
        raise ValueError(f"unknown GGUF value type {vtype}")

    # -- tensor access -----------------------------------------------------
    def raw(self, name: str) -> np.ndarray:
        t = self.tensors[name]
        return np.frombuffer(self.mm, dtype=np.uint8, count=t.n_bytes, offset=t.offset)

    def ternary_codes(self, name: str):
        """Return (codes uint8 [rows, cols] in {0,1,2}, scales fp32 [rows, cols/group])."""
        t = self.tensors[name]
        _, blk, bs = TYPE_INFO[t.type]
        if t.type not in (T_Q2_0, T_PQ2_0):
            raise TypeError(f"{name} is {t.type_name}, not a ternary block type")
        cols = t.shape[0]
        rows = t.n_elements // cols
        b = self.raw(name).reshape(rows, cols // blk, bs)
        d = b[:, :, :2].copy().view(np.float16)[..., 0].astype(np.float32)
        qs = b[:, :, 2:]
        q = np.stack([(qs >> (2 * k)) & 3 for k in range(4)], axis=-1).reshape(rows, cols)
        return q, d

    def dequantize(self, name: str) -> np.ndarray:
        """Dequantize to float32 with numpy row-major shape [rows, cols]."""
        t = self.tensors[name]
        cols = t.shape[0]
        rows = t.n_elements // cols
        if t.type == T_F32:
            return np.frombuffer(self.mm, dtype=np.float32, count=t.n_elements, offset=t.offset).reshape(rows, cols).copy()
        if t.type == T_F16:
            return np.frombuffer(self.mm, dtype=np.float16, count=t.n_elements, offset=t.offset).astype(np.float32).reshape(rows, cols)
        if t.type == T_BF16:
            u = np.frombuffer(self.mm, dtype=np.uint16, count=t.n_elements, offset=t.offset).astype(np.uint32) << 16
            return u.view(np.float32).reshape(rows, cols)
        if t.type == T_Q8_0:
            b = self.raw(name).reshape(-1, 34)
            d = b[:, :2].copy().view(np.float16).astype(np.float32)
            q = b[:, 2:].view(np.int8).astype(np.float32)
            return (q * d).reshape(rows, cols)
        if t.type in (T_Q2_0, T_PQ2_0):
            q, d = self.ternary_codes(name)
            blk = TYPE_INFO[t.type][1]
            w = (q.astype(np.float32) - 1.0).reshape(rows, cols // blk, blk) * d[:, :, None]
            return w.reshape(rows, cols)
        raise TypeError(f"cannot dequantize {name} of type {t.type_name}")

    def close(self):
        try:
            self.mm.close()
        finally:
            self._fh.close()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def summarize(path: str | Path) -> dict:
    with GGUFFile(path) as g:
        md = {k: (v if not isinstance(v, (np.ndarray, list)) else f"<array len={len(v)}>") for k, v in g.metadata.items()}
        types: dict = {}
        for t in g.tensors.values():
            types[t.type_name] = types.get(t.type_name, 0) + 1
        return {"version": g.version, "metadata": md, "tensor_types": types, "n_tensors": len(g.tensors)}


if __name__ == "__main__":
    import json
    import sys

    s = summarize(sys.argv[1])
    print(json.dumps(s, indent=1, ensure_ascii=False, default=str))
