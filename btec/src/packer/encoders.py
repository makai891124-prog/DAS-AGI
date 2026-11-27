"""Deterministic bit-cell encoders.  No tokenizer, no learned vocabulary.

Bit ``i`` of a cell lives in byte ``i >> 3`` at bit ``i & 7`` (little-endian bit
order).  Row stride is always a multiple of 8 bytes so the native runtime can
read whole 64-bit words.
"""
from __future__ import annotations

import numpy as np

DNA_CODE = {"A": 0, "C": 1, "G": 2, "T": 3}
DNA_BASES = "ACGT"


def row_bytes(cell_bits: int) -> int:
    return ((cell_bits + 63) // 64) * 8


def pack_bits(bits: np.ndarray) -> np.ndarray:
    """(N, B) {0,1} -> (N, row_bytes(B)) uint8, little-endian bit order."""
    bits = np.asarray(bits, dtype=np.uint8)
    n, b = bits.shape
    out = np.zeros((n, row_bytes(b)), dtype=np.uint8)
    packed = np.packbits(bits, axis=1, bitorder="little")
    out[:, : packed.shape[1]] = packed
    return out


def unpack_bits(cells: np.ndarray, cell_bits: int) -> np.ndarray:
    return np.unpackbits(np.asarray(cells, dtype=np.uint8), axis=1, bitorder="little")[:, :cell_bits]


def encode_dna(seqs, cell_bits: int = 512):
    """2-bit per base (A=00, C=01, G=10, T=11); base i -> bits 2i (low) and 2i+1 (high).

    Sequences are truncated/zero-padded to ``cell_bits // 2`` bases.  Symbols
    outside ACGT (e.g. ``N``) have no 2-bit code; they are written as ``00`` and
    counted in the returned ``ambiguous`` total so the loss is never silent.
    """
    width = cell_bits // 2
    lut = np.zeros(256, dtype=np.uint8)
    valid = np.zeros(256, dtype=bool)
    for base, code in DNA_CODE.items():
        for ch in (base, base.lower()):
            lut[ord(ch)] = code
            valid[ord(ch)] = True
    n = len(seqs)
    codes = np.zeros((n, width), dtype=np.uint8)
    present = np.zeros((n, width), dtype=bool)
    ambiguous = 0
    for i, s in enumerate(seqs):
        raw = np.frombuffer(s.encode("ascii")[:width], dtype=np.uint8)
        codes[i, : raw.size] = lut[raw]
        present[i, : raw.size] = True
        ambiguous += int((~valid[raw]).sum())
    bits = np.zeros((n, cell_bits), dtype=np.uint8)
    bits[:, 0::2] = codes & 1
    bits[:, 1::2] = codes >> 1
    return pack_bits(bits), {"ambiguous_bases": ambiguous, "bases_per_cell": width,
                             "max_len": int(max((len(s) for s in seqs), default=0))}


def decode_dna(cells: np.ndarray, length: int) -> list[str]:
    bits = unpack_bits(cells, 2 * length)
    codes = bits[:, 0::2] | (bits[:, 1::2] << 1)
    table = np.frombuffer(DNA_BASES.encode(), dtype=np.uint8)
    return [table[row].tobytes().decode() for row in codes]


def fit_thermometer(x: np.ndarray, levels: int = 16) -> np.ndarray:
    """Per-feature quantile thresholds at k/(levels+1), k=1..levels (training data only)."""
    q = np.arange(1, levels + 1, dtype=np.float64) / (levels + 1)
    return np.quantile(np.asarray(x, dtype=np.float64), q, axis=0).T.copy()  # (F, levels)


def encode_thermometer(x: np.ndarray, thresholds: np.ndarray):
    """Feature f, level k -> bit f*levels + k = [x_f > t_{f,k}]."""
    x = np.asarray(x, dtype=np.float64)
    f, levels = thresholds.shape
    bits = (x[:, :, None] > thresholds[None, :, :]).reshape(x.shape[0], f * levels)
    return pack_bits(bits.astype(np.uint8))


def encode_wafer(maps, side: int = 64):
    """WM-811K die map (0 background, 1 pass, 2 fail) -> nearest resize -> 2 bits/die."""
    n = len(maps)
    bits = np.zeros((n, side * side * 2), dtype=np.uint8)
    for i, m in enumerate(maps):
        m = np.asarray(m, dtype=np.uint8)
        if m.ndim != 2 or m.size == 0:
            raise ValueError("wafer map must be a non-empty 2-D array")
        if m.max(initial=0) > 2:
            raise ValueError("wafer map values must be 0, 1 or 2")
        r = (np.arange(side) * m.shape[0]) // side
        c = (np.arange(side) * m.shape[1]) // side
        code = m[r][:, c].reshape(-1)
        bits[i, 0::2] = code & 1
        bits[i, 1::2] = code >> 1
    return pack_bits(bits)


def encode_can(frames):
    """Raw CAN frame -> 128-bit cell.

    bits 0..28 identifier, bit 29 extended-id flag, bits 32..35 DLC,
    bits 64..127 data bytes 0..7 (byte j at bits 64+8j).
    ``frames`` is an iterable of ``(can_id, extended, dlc, data_bytes)``.
    """
    frames = list(frames)
    out = np.zeros((len(frames), 16), dtype=np.uint8)
    for i, (can_id, extended, dlc, data) in enumerate(frames):
        limit = (1 << 29) if extended else (1 << 11)
        if not 0 <= can_id < limit or not 0 <= dlc <= 8 or len(data) > 8:
            raise ValueError(f"invalid CAN frame {i}")
        head = can_id | (int(bool(extended)) << 29) | (dlc << 32)
        out[i, :8] = np.frombuffer(int(head).to_bytes(8, "little"), dtype=np.uint8)
        out[i, 8 : 8 + len(data)] = np.frombuffer(bytes(data), dtype=np.uint8)
    return out


def parse_hcrl_csv_line(line: str):
    """HCRL Car-Hacking CSV row: ``timestamp,ID(hex),DLC,D0..D{DLC-1},flag`` -> (frame, flag)."""
    parts = [p.strip() for p in line.strip().split(",")]
    can_id = int(parts[1], 16)
    dlc = int(parts[2])
    data = bytes(int(v, 16) for v in parts[3 : 3 + dlc])
    flag = parts[3 + dlc] if len(parts) > 3 + dlc else ""
    return (can_id, can_id >= (1 << 11), dlc, data), flag
