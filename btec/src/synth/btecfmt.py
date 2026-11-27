"""``.btec`` v2 container: 64-byte header + fixed 64-bit micro-op frames.

Header (little-endian)::

    0  8s magic "BTEC2\\0\\0\\0"   8  u16 version=2      10 u8 arity (2|3)  11 u8 0
    12 u16 planes                14 u16 positions (256 when planes>0, else 0)
    16 u32 scalar_inputs         20 u32 input_bits     24 u32 n_vec
    28 u32 n_pool                32 u32 n_scal         36 u16 classes     38 u16 group
    40 u32 crc32(frames)         44 u32 0              48 16s schema

Frame ``[63:62] op | [61:54] LUT8 | [53:36] A | [35:18] B | [17:0] C``.

* op 0 ``VEC``:  vector wire ``V[n] = LUT(A, B, C)`` where operand = ``id<<6 | shift`` reads
  ``V[id][p + shift]`` (0 past position 255).  Vector wires 0..planes-1 are the input
  planes; plane ``c`` position ``p`` is cell bit ``p*planes + c``.
* op 1 ``POOL``: scalar wire = OR of ``V[A>>6][B : B+C]``.
* op 2 ``SCAL``: scalar wire = ``LUT(S[A], S[B], S[C])``.  Scalar wires are the first
  ``scalar_inputs`` cell bits, then POOL outputs, then SCAL outputs (implicit SSA).
* LUT output is bit ``a | b<<1 | c<<2`` of the LUT8 byte.

The last ``classes*group`` scalar wires are the class groups; score = popcount,
prediction = argmax with ties to the lowest class.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MAGIC = b"BTEC2\0\0\0"
HEAD = struct.Struct("<8sHBBHHIIIIIHHII16s")
POSITIONS = 256
MAX_VEC = 1 << 12
MAX_SCALAR = 1 << 18
OP_VEC, OP_POOL, OP_SCAL = 0, 1, 2
assert HEAD.size == 64


@dataclass
class Program:
    input_bits: int
    classes: int
    group: int
    planes: int = 0
    scalar_inputs: int = 0
    arity: int = 2
    schema: str = ""
    vec: np.ndarray = field(default_factory=lambda: np.zeros((0, 7), np.int64))   # lut,a,sa,b,sb,c,sc
    pool: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int64))  # v,start,length
    scal: np.ndarray = field(default_factory=lambda: np.zeros((0, 4), np.int64))  # lut,a,b,c

    @property
    def positions(self):
        return POSITIONS if self.planes else 0

    @property
    def n_scalar(self):
        return self.scalar_inputs + len(self.pool) + len(self.scal)

    @property
    def n_frames(self):
        return len(self.vec) + len(self.pool) + len(self.scal)

    def validate(self):
        v, p, s = (np.asarray(x, np.int64) for x in (self.vec, self.pool, self.scal))
        if self.arity not in (2, 3) or not 1 <= self.classes <= 16 or self.group < 1:
            raise ValueError("bad arity/classes/group")
        if self.input_bits % 8 or self.scalar_inputs > self.input_bits:
            raise ValueError("bad input_bits/scalar_inputs")
        if self.planes * POSITIONS > self.input_bits or (self.planes == 0 and len(v)):
            raise ValueError("vector planes exceed the cell")
        if self.planes + len(v) > MAX_VEC or self.n_scalar > MAX_SCALAR:
            raise ValueError("program too large for 12-bit vector / 18-bit scalar ids")
        if len(v):
            ids = self.planes + np.arange(len(v))
            if (v[:, 0] > 255).any() or (v[:, 0] < 0).any():
                raise ValueError("bad VEC lut")
            for col in (1, 3, 5):
                if (v[:, col] < 0).any() or (v[:, col] >= ids).any():
                    raise ValueError("VEC operand is not an earlier vector wire")
                if (v[:, col + 1] < 0).any() or (v[:, col + 1] > 63).any():
                    raise ValueError("VEC shift outside 0..63")
        n_vec = self.planes + len(v)
        if len(p) and ((p[:, 0] < 0).any() or (p[:, 0] >= n_vec).any()):
            raise ValueError("POOL vector id out of range")
        if len(p) and ((p[:, 2] < 1).any() or (p[:, 1] < 0).any() or (p[:, 1] + p[:, 2] > POSITIONS).any()):
            raise ValueError("POOL window outside 0..256")
        if len(s):
            ids = self.scalar_inputs + len(p) + np.arange(len(s))
            if (s[:, 0] > 255).any() or (s[:, 0] < 0).any():
                raise ValueError("bad SCAL lut")
            for col in (1, 2, 3):
                if (s[:, col] < 0).any() or (s[:, col] >= ids).any():
                    raise ValueError("SCAL operand is not an earlier scalar wire")
        if self.classes * self.group > self.n_scalar:
            raise ValueError("not enough scalar wires for the output groups")
        return self

    def frames(self) -> np.ndarray:
        self.validate()
        u = lambda a: np.asarray(a, dtype=np.uint64)
        out = []
        if len(self.vec):
            v = u(self.vec)
            opnd = lambda i: (v[:, i] << u(6)) | v[:, i + 1]
            out.append((u(OP_VEC) << u(62)) | (v[:, 0] << u(54)) | (opnd(1) << u(36))
                       | (opnd(3) << u(18)) | opnd(5))
        if len(self.pool):
            p = u(self.pool)
            out.append((u(OP_POOL) << u(62)) | ((p[:, 0] << u(6)) << u(36)) | (p[:, 1] << u(18)) | p[:, 2])
        if len(self.scal):
            s = u(self.scal)
            out.append((u(OP_SCAL) << u(62)) | (s[:, 0] << u(54)) | (s[:, 1] << u(36))
                       | (s[:, 2] << u(18)) | s[:, 3])
        return np.concatenate(out).astype("<u8") if out else np.zeros(0, "<u8")

    def to_bytes(self) -> bytes:
        body = self.frames().tobytes()
        head = HEAD.pack(MAGIC, 2, self.arity, 0, self.planes, self.positions, self.scalar_inputs,
                         self.input_bits, len(self.vec), len(self.pool), len(self.scal), self.classes,
                         self.group, zlib.crc32(body) & 0xFFFFFFFF, 0, self.schema.encode()[:16])
        return head + body

    def save(self, path) -> int:
        data = self.to_bytes()
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(data)
        return len(data)


def from_bytes(data: bytes) -> Program:
    if len(data) < 64:
        raise ValueError("truncated .btec header")
    (magic, version, arity, _, planes, positions, scalar_inputs, input_bits, n_vec, n_pool, n_scal,
     classes, group, crc, _, schema) = HEAD.unpack_from(data, 0)
    if magic != MAGIC or version != 2:
        raise ValueError("not a BTEC v2 file")
    n = n_vec + n_pool + n_scal
    body = data[64:]
    if len(body) != 8 * n or zlib.crc32(body) & 0xFFFFFFFF != crc:
        raise ValueError("frame payload length/CRC mismatch")
    if positions != (POSITIONS if planes else 0):
        raise ValueError("positions must be 256 for vector programs")
    f = np.frombuffer(body, dtype="<u8").astype(np.uint64)
    op = (f >> np.uint64(62)).astype(np.int64)
    expect = np.concatenate([np.full(n_vec, OP_VEC), np.full(n_pool, OP_POOL), np.full(n_scal, OP_SCAL)])
    if not np.array_equal(op, expect):
        raise ValueError("frames are not in canonical VEC*, POOL*, SCAL* order")
    lut = ((f >> np.uint64(54)) & np.uint64(0xFF)).astype(np.int64)
    a = ((f >> np.uint64(36)) & np.uint64(0x3FFFF)).astype(np.int64)
    b = ((f >> np.uint64(18)) & np.uint64(0x3FFFF)).astype(np.int64)
    c = (f & np.uint64(0x3FFFF)).astype(np.int64)
    sl_v, sl_p, sl_s = slice(0, n_vec), slice(n_vec, n_vec + n_pool), slice(n_vec + n_pool, n)
    vec = np.stack([lut[sl_v], a[sl_v] >> 6, a[sl_v] & 63, b[sl_v] >> 6, b[sl_v] & 63,
                    c[sl_v] >> 6, c[sl_v] & 63], 1)
    pool = np.stack([a[sl_p] >> 6, b[sl_p], c[sl_p]], 1)
    scal = np.stack([lut[sl_s], a[sl_s], b[sl_s], c[sl_s]], 1)
    return Program(input_bits, classes, group, planes, scalar_inputs, arity,
                   schema.rstrip(b"\0").decode(), vec, pool, scal).validate()


def load(path) -> Program:
    return from_bytes(Path(path).read_bytes())


def lut_bits(luts) -> np.ndarray:
    luts = np.asarray(luts, dtype=np.int64)
    return ((luts[..., None] >> np.arange(8)) & 1).astype(np.uint8)


def _shift(x: np.ndarray, s: int) -> np.ndarray:
    if s == 0:
        return x
    out = np.zeros_like(x)
    out[:, : POSITIONS - s] = x[:, s:]
    return out


def scal_levels(prog: Program) -> np.ndarray:
    """Topological level of every SCAL op (ops in one level are mutually independent)."""
    base = prog.scalar_inputs + len(prog.pool)
    level = np.zeros(prog.n_scalar, dtype=np.int64)
    s = np.asarray(prog.scal, np.int64)
    for i in range(len(s)):
        level[base + i] = 1 + max(level[s[i, 1]], level[s[i, 2]], level[s[i, 3]])
    return level[base:]


def scores(prog: Program, cells: np.ndarray, chunk: int = 1024, _levels=None) -> np.ndarray:
    """Exact NumPy reference evaluator -> (N, classes) popcount scores."""
    cells = np.asarray(cells, dtype=np.uint8)
    levels = scal_levels(prog) if _levels is None else _levels
    groups = [np.nonzero(levels == L)[0] for L in np.unique(levels)]
    vlut, slut = lut_bits(prog.vec[:, 0]), lut_bits(prog.scal[:, 0])
    out = np.zeros((len(cells), prog.classes), dtype=np.int64)
    base = prog.scalar_inputs + len(prog.pool)
    for lo in range(0, len(cells), chunk):
        bits = np.unpackbits(cells[lo : lo + chunk], axis=1, bitorder="little")[:, : prog.input_bits]
        n = bits.shape[0]
        vec = [bits[:, c : POSITIONS * prog.planes : prog.planes] for c in range(prog.planes)]
        for i, (lut, a, sa, b, sb, c, sc) in enumerate(prog.vec):
            idx = _shift(vec[a], sa) | (_shift(vec[b], sb) << 1) | (_shift(vec[c], sc) << 2)
            vec.append(vlut[i][idx])
        wires = np.zeros((n, prog.n_scalar), dtype=np.uint8)
        wires[:, : prog.scalar_inputs] = bits[:, : prog.scalar_inputs]
        for j, (v, start, length) in enumerate(prog.pool):
            wires[:, prog.scalar_inputs + j] = vec[v][:, start : start + length].any(1)
        for g in groups:
            ops = prog.scal[g]
            idx = wires[:, ops[:, 1]] | (wires[:, ops[:, 2]] << 1) | (wires[:, ops[:, 3]] << 2)
            wires[:, base + g] = slut[g, idx]
        outs = wires[:, prog.n_scalar - prog.classes * prog.group :].reshape(n, prog.classes, prog.group)
        out[lo : lo + n] = outs.sum(-1)
    return out


def predict(prog: Program, cells: np.ndarray, **kw) -> np.ndarray:
    return scores(prog, cells, **kw).argmax(1).astype(np.uint8)  # argmax -> lowest index on ties
