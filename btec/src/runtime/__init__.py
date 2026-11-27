"""ctypes bridge to ``build/libbtec2.dylib`` (built by ``make`` in the ``btec/`` directory)."""
from __future__ import annotations

import ctypes as C
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LIB = ROOT / "build" / "libbtec2.dylib"
BACKENDS = {"single": 0, "single-mt": 1, "batch": 2, "metal": 3}
STATS = ("input_bits", "classes", "group", "planes", "scalar_inputs", "file_bytes", "vec_frames", "pool_frames",
         "scal_frames", "single_vec", "single_pool", "single_scal", "net_ops", "net_slots", "net_ops_raw",
         "net_adder_ops")
_lib = None


def lib(build: bool = True):
    global _lib
    if _lib is None:
        if build:
            subprocess.run(["make", "-s", "-C", str(ROOT), "all"], check=True)
        L = C.CDLL(str(LIB))
        u8p, u32p, u64p = C.POINTER(C.c_uint8), C.POINTER(C.c_uint32), C.POINTER(C.c_uint64)
        L.btec2_load.restype = C.c_void_p
        L.btec2_load.argtypes = [C.c_char_p, C.c_int, C.c_char_p, C.c_size_t]
        L.btec2_load_bytes.restype = C.c_void_p
        L.btec2_load_bytes.argtypes = [C.c_char_p, C.c_size_t, C.c_int, C.c_char_p, C.c_size_t]
        L.btec2_free.argtypes = [C.c_void_p]
        L.btec2_stats.argtypes = [C.c_void_p, u64p, C.c_int]
        L.btec2_predict.argtypes = [C.c_void_p, C.c_int, u8p, C.c_uint64, C.c_uint32, u8p, C.c_int, C.c_char_p,
                                    C.c_size_t]
        L.btec2_scores_single.argtypes = [C.c_void_p, u8p, C.c_uint64, C.c_uint32, u32p]
        L.btec2_scores_net.argtypes = [C.c_void_p, u8p, C.c_uint64, C.c_uint32, u32p]
        L.btec2_latency.argtypes = [C.c_void_p, u8p, C.c_uint64, C.c_uint32, C.c_uint64, C.c_int, u64p]
        L.btec2_now_ns.restype = C.c_uint64
        _lib = L
    return _lib


def _ptr(a, t=C.c_uint8):
    return a.ctypes.data_as(C.POINTER(t))


def _cells(cells):
    cells = np.asarray(cells)
    if cells.dtype != np.uint8 or cells.ndim != 2 or not cells.flags.c_contiguous:
        cells = np.ascontiguousarray(cells, dtype=np.uint8)
    return cells


class Runtime:
    """A loaded, lowered ``.btec`` model.  ``source`` is a path or the raw file bytes."""

    def __init__(self, source, build_net: bool = True):
        L = lib()
        err = C.create_string_buffer(512)
        if isinstance(source, (bytes, bytearray)):
            self._h = L.btec2_load_bytes(bytes(source), len(source), int(build_net), err, 512)
        else:
            self._h = L.btec2_load(str(source).encode(), int(build_net), err, 512)
        if not self._h:
            raise ValueError(err.value.decode())
        out = (C.c_uint64 * 16)()
        L.btec2_stats(self._h, out, 16)
        self.stats = dict(zip(STATS, map(int, out)))
        self.classes = self.stats["classes"]

    def close(self):
        if getattr(self, "_h", None):
            lib().btec2_free(self._h)
            self._h = None

    __del__ = close

    def predict(self, cells, backend: str = "batch", threads: int = 0) -> np.ndarray:
        cells = _cells(cells)
        preds = np.zeros(len(cells), np.uint8)
        err = C.create_string_buffer(512)
        rc = lib().btec2_predict(self._h, BACKENDS[backend], _ptr(cells), len(cells), cells.shape[1], _ptr(preds),
                                 threads, err, 512)
        if rc:
            raise RuntimeError(err.value.decode())
        return preds

    def scores(self, cells, path: str = "single") -> np.ndarray:
        cells = _cells(cells)
        out = np.zeros((len(cells), self.classes), np.uint32)
        fn = lib().btec2_scores_single if path == "single" else lib().btec2_scores_net
        if fn(self._h, _ptr(cells), len(cells), cells.shape[1], _ptr(out, C.c_uint32)):
            raise RuntimeError("scoring failed")
        return out

    def latency(self, cells, calls: int = 200_000, hot: bool = False) -> dict:
        cells = _cells(cells)
        out = (C.c_uint64 * 6)()
        lib().btec2_latency(self._h, _ptr(cells), len(cells), cells.shape[1], calls, int(hot), out)
        total, n, lo, p50, p99, _ = map(int, out)
        return {"mode": "hot_same_row" if hot else "stream_rows", "calls": n, "total_ns": total,
                "mean_ns": total / max(n, 1), "min_call_ns": lo, "p50_call_ns": p50, "p99_call_ns": p99}


def now_ns() -> int:
    return int(lib().btec2_now_ns())
