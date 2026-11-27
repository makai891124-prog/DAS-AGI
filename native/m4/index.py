"""Opt-in exact nearest-neighbor recall over packed 512-byte fingerprints/BTEC tapes."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
from threading import Lock
from weakref import finalize

import numpy as np


@lru_cache(maxsize=1)
def _library():
    lib = C.CDLL(str(Path(__file__).resolve().parents[1] / "build/libdas_m4.dylib"))
    ptr, size = C.c_void_p, C.c_size_t
    for name, result, args in (
        ("m4_has_bmopa", C.c_bool, []),
        ("m4_neon", None, [ptr, size, ptr, size, ptr]),
        ("m4_sme", C.c_int, [ptr, size, ptr, size, ptr]),
        ("m4_luti4", None, [ptr, ptr, size, ptr]),
        ("m4_metal_open", ptr, [ptr, C.c_uint32, ptr]),
        ("m4_metal_search", C.c_int, [ptr, ptr, size, ptr, ptr]),
        ("m4_metal_close", None, [ptr]),
    ):
        fn = getattr(lib, name)
        fn.argtypes, fn.restype = args, result
    return lib


def _rows(data, limit):
    a = np.asarray(data)
    if a.dtype != np.uint8 or a.ndim != 2 or a.shape[1] != 512 or not 1 <= len(a) <= limit:
        raise ValueError(f"expected 1..{limit} packed 512-byte uint8 rows")
    return np.require(a, requirements=["C", "A"])


def _aligned_words(a):
    return np.require(a.view(np.uint32), requirements=["C", "A"])


def _tiles(a, width):
    words = _aligned_words(a)
    full, tail = divmod(len(a), width)
    out = np.empty((full+bool(tail), 128, width), dtype=np.uint32)
    out[:full] = words[:full*width].reshape(full,width,128).transpose(0,2,1)
    if tail:
        out[-1,:,:tail] = words[full*width:].T
        out[-1,:,tail:] = 0
    return out


class HammingIndex:
    """Immutable snapshot. Return uint32 [row ID, distance] per query, lowest ID on ties."""

    def __init__(self, records, backend="neon"):
        if backend not in ("neon", "sme2", "metal"):
            raise ValueError("choose neon, sme2 or metal explicitly")
        a = _rows(records, 1_000_000)
        self._lib = _library()
        self._backend, self._count = backend, len(a)
        self._lock, self._closed = Lock(), False
        self._release = None
        if backend == "neon":
            self._data = a.copy()
        elif backend == "sme2":
            if not self._lib.m4_has_bmopa():
                raise RuntimeError("SME2 and SME_BI32I32 are required")
            self._data = _tiles(a, 16)
        else:
            data = _tiles(a, 32)
            err = C.create_string_buffer(512)
            self._handle = self._lib.m4_metal_open(data.ctypes.data, len(a), err)
            if not self._handle:
                raise RuntimeError(err.value.decode())
            self._release = finalize(self, self._lib.m4_metal_close, self._handle)

    def search(self, queries):
        q = _rows(queries, 1024)
        out = np.empty((len(q),2), dtype=np.uint32)
        with self._lock:
            if self._closed:
                raise RuntimeError("index is closed")
            if self._backend == "metal":
                err = C.create_string_buffer(512)
                if self._lib.m4_metal_search(self._handle, q.ctypes.data, len(q), out.ctypes.data, err):
                    raise RuntimeError(err.value.decode())
            elif self._backend == "sme2":
                words = _aligned_words(q)
                if self._lib.m4_sme(self._data.ctypes.data, self._count, words.ctypes.data,
                                    len(q), out.ctypes.data):
                    raise RuntimeError("this tile layout requires 512-bit streaming vectors")
            else:
                self._lib.m4_neon(self._data.ctypes.data, self._count, q.ctypes.data,
                                  len(q), out.ctypes.data)
        return out

    def close(self):
        with self._lock:
            if self._release is not None:
                self._release()
            self._data = None
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class NibbleRule:
    """Compile exactly four binary features to a ZT0 table. First feature is bit 3."""
    def __init__(self, pattern):
        from native.program import decision_table

        if pattern["n"] != 4:
            raise ValueError("LUTI4 requires a four-feature pattern")
        self._lib = _library()
        if not self._lib.m4_has_bmopa():
            raise RuntimeError("this M4 profile requires SME2 and SME_BI32I32")
        self._table = decision_table(pattern).astype(np.uint32)

    def labels_from_features(self, features):
        x = np.asarray(features)
        if (x.ndim != 2 or x.shape[1] != 4 or not 1 <= len(x) <= 4194304
                or not ((x==0) | (x==1)).all()):
            raise ValueError("expected 1..4194304 rows of four binary features")
        nibbles = x.astype(np.uint8,copy=False) @ np.array([8,4,2,1],np.uint8)
        packed = nibbles[::2].copy()
        packed[:len(nibbles)//2] |= nibbles[1::2] << 4
        return self.labels(packed,len(x))

    def labels(self, packed, count):
        """Two samples per byte, low nibble first; an odd final high nibble is ignored."""
        a = np.asarray(packed)
        if (type(count) is not int or not 1 <= count <= 4194304 or a.dtype != np.uint8
                or a.shape != ((count+1)//2,)):
            raise ValueError("expected one uint8 per two labels, for 1..4194304 labels")
        a = np.ascontiguousarray(a)
        out = np.empty(count,dtype=np.uint8)
        self._lib.m4_luti4(self._table.ctypes.data, a.ctypes.data, count, out.ctypes.data)
        return out
