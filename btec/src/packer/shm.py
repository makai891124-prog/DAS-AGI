"""Page-aligned bit-cell slabs in POSIX shared memory (``shm_open`` + ``mmap``) or files.

Layout (little-endian), identical for ``/dev/shm``-style slots and ``.bits`` files::

    0   8s  magic  b"BTECSHM1"
    8   u32 version (1)
    12  u32 header_bytes   (one VM page, 16 KiB on Apple silicon)
    16  u64 rows
    24  u32 cell_bits
    28  u32 row_bytes      (multiple of 8)
    32  u64 data_offset    (page aligned)
    40  u64 label_offset   (page aligned, one uint8 label per row)
    48  u32 n_classes
    52  u32 meta_len
    56  24s schema         (ASCII, NUL padded)
    80  meta JSON          (meta_len bytes)
"""
from __future__ import annotations

import json
import mmap
import os
import re
import struct
from multiprocessing import resource_tracker, shared_memory
from pathlib import Path

import numpy as np

MAGIC = b"BTECSHM1"
HEAD = struct.Struct("<8sIIQIIQQII24s")
PAGE = max(4096, os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096)
_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,30}$")


def _align(n: int) -> int:
    return (n + PAGE - 1) // PAGE * PAGE


def layout(rows: int, row_bytes: int):
    data_offset = PAGE
    label_offset = data_offset + _align(max(1, rows * row_bytes))
    return data_offset, label_offset, label_offset + _align(max(1, rows))


def _header(rows, cell_bits, row_bytes, n_classes, schema, meta):
    blob = json.dumps(meta, sort_keys=True, separators=(",", ":")).encode()
    if HEAD.size + len(blob) > PAGE:
        raise ValueError("slab metadata does not fit in the header page")
    data_offset, label_offset, total = layout(rows, row_bytes)
    head = HEAD.pack(MAGIC, 1, PAGE, rows, cell_bits, row_bytes, data_offset, label_offset,
                     n_classes, len(blob), schema.encode("ascii")[:24])
    return head + blob, data_offset, label_offset, total


def _check(cells, labels, cell_bits):
    cells = np.ascontiguousarray(cells, dtype=np.uint8)
    labels = np.ascontiguousarray(labels, dtype=np.uint8).reshape(-1)
    if cells.ndim != 2 or cells.shape[0] != labels.shape[0]:
        raise ValueError("cells must be (rows, row_bytes) with one label per row")
    if cells.shape[1] % 8 or cells.shape[1] * 8 < cell_bits:
        raise ValueError("row_bytes must be a multiple of 8 covering cell_bits")
    return cells, labels


def _fill(buf, cells, labels, cell_bits, n_classes, schema, meta):
    head, data_offset, label_offset, _ = _header(len(labels), cell_bits, cells.shape[1],
                                                 n_classes, schema, meta)
    buf[: len(head)] = head
    view = np.frombuffer(buf, dtype=np.uint8)
    view[data_offset : data_offset + cells.size] = cells.reshape(-1)
    view[label_offset : label_offset + labels.size] = labels


def shm_name(slot: str) -> str:
    if not _NAME.match(slot):
        raise ValueError("slot names are 1-30 chars of [A-Za-z0-9_.-] (POSIX limit 31 with '/')")
    return slot


def create_slot(slot, cells, labels, *, cell_bits, n_classes, schema, meta=None):
    """Create (or replace) a persistent POSIX shared-memory slab named ``/slot``."""
    slot = shm_name(slot)
    cells, labels = _check(cells, labels, cell_bits)
    total = layout(len(labels), cells.shape[1])[2]
    release_slot(slot)
    shm = shared_memory.SharedMemory(name=slot, create=True, size=total)
    resource_tracker.unregister(shm._name, "shared_memory")  # keep it alive after exit
    try:
        _fill(shm.buf, cells, labels, cell_bits, n_classes, schema, meta or {})
    finally:
        shm.close()
    return {"slot": slot, "posix_name": "/" + slot, "rows": len(labels), "bytes": total,
            "row_bytes": cells.shape[1], "cell_bits": cell_bits}


def write_file(path, cells, labels, *, cell_bits, n_classes, schema, meta=None):
    cells, labels = _check(cells, labels, cell_bits)
    total = layout(len(labels), cells.shape[1])[2]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as fh:
        fh.truncate(total)
    with open(tmp, "r+b") as fh, mmap.mmap(fh.fileno(), total) as mm:
        _fill(mm, cells, labels, cell_bits, n_classes, schema, meta or {})
        mm.flush()
    os.replace(tmp, path)
    return {"path": str(path), "rows": len(labels), "bytes": total}


def release_slot(slot) -> bool:
    try:
        shm = shared_memory.SharedMemory(name=shm_name(slot))
    except FileNotFoundError:
        return False
    shm.close()
    shm.unlink()  # also balances the tracker registration made by the attach above
    return True


class Slab:
    """Zero-copy read view over a slot or ``.bits`` file."""

    def __init__(self, source):
        self._shm = None
        self._mm = None
        if isinstance(source, (str, os.PathLike)) and os.path.exists(source):
            with open(source, "rb") as fh:
                self._mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
            buf = self._mm
            self.source = str(source)
        else:
            self._shm = shared_memory.SharedMemory(name=shm_name(str(source)))
            resource_tracker.unregister(self._shm._name, "shared_memory")  # attach must not unlink
            buf = self._shm.buf
            self.source = "/" + str(source)
        (magic, version, header_bytes, rows, cell_bits, row_bytes, data_offset, label_offset,
         n_classes, meta_len, schema) = HEAD.unpack_from(buf, 0)
        if magic != MAGIC or version != 1 or row_bytes % 8 or row_bytes * 8 < cell_bits:
            self.close()
            raise ValueError(f"{source}: not a BTEC slab")
        self.rows, self.cell_bits, self.row_bytes, self.n_classes = rows, cell_bits, row_bytes, n_classes
        self.schema = schema.rstrip(b"\0").decode()
        self.meta = json.loads(bytes(buf[HEAD.size : HEAD.size + meta_len]) or b"{}")
        raw = np.frombuffer(buf, dtype=np.uint8)
        self.cells = raw[data_offset : data_offset + rows * row_bytes].reshape(rows, row_bytes)
        self.labels = raw[label_offset : label_offset + rows]

    def close(self):
        """Drop the mapping; if callers still hold array views it is unmapped on GC instead."""
        self.cells = self.labels = None
        for attr in ("_shm", "_mm"):
            handle = getattr(self, attr)
            if handle is not None:
                try:
                    handle.close()
                except BufferError:
                    pass
                setattr(self, attr, None)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
