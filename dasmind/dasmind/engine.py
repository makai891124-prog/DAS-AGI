"""ctypes front-end for the native ternary kernel."""
from __future__ import annotations

import ctypes as C
import math
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

from .gguf import GGUFFile

KERNEL_SRC = Path(__file__).with_name("kernel") / "dasmind_kernel.cpp"
CFLAGS = ["-O3", "-std=c++20", "-shared", "-fPIC", "-fvisibility=hidden"]


def has_i8mm() -> bool:
    """The kernel needs Armv8.6 I8MM (SMMLA/USMMLA/USDOT): Apple M2 or newer, Graviton3, ..."""
    import platform
    if platform.machine() not in ("arm64", "aarch64"):
        return False
    if sys.platform == "darwin":
        r = subprocess.run(["sysctl", "-n", "hw.optional.arm.FEAT_I8MM"], capture_output=True, text=True)
        return r.stdout.strip() == "1"
    try:
        return " i8mm" in Path("/proc/cpuinfo").read_text()
    except OSError:
        return False


def arch_flags(cxx: str) -> list[str]:
    if os.environ.get("DASMIND_ARCH_FLAGS"):
        return os.environ["DASMIND_ARCH_FLAGS"].split()
    if sys.platform == "darwin":
        brand = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout
        if "M4" in brand:
            probe = subprocess.run([cxx, "-mcpu=apple-m4", "-x", "c++", "-E", "-"], input=b"", capture_output=True)
            if probe.returncode == 0:
                return ["-mcpu=apple-m4"]
    return ["-march=armv8.6-a+i8mm+dotprod+fp16"]


def cache_dir() -> Path:
    from .models import home
    return home()


def build_kernel(force: bool = False, verbose: bool = False) -> Path:
    """Compile the kernel with clang++ (cached by source mtime)."""
    out = cache_dir() / "lib" / ("libdasmind.dylib" if sys.platform == "darwin" else "libdasmind.so")
    if out.exists() and not force and out.stat().st_mtime >= KERNEL_SRC.stat().st_mtime:
        return out
    if not has_i8mm():
        raise RuntimeError("DASMind's kernel needs an ARM64 CPU with I8MM (Apple M2 or newer, AWS Graviton3, ...)")
    out.parent.mkdir(parents=True, exist_ok=True)
    cxx = os.environ.get("CXX", "clang++")
    flags = [*CFLAGS, *arch_flags(cxx)]
    if sys.platform != "darwin":
        flags.append("-pthread")
    cmd = [cxx, *flags, "-o", str(out) + ".tmp", str(KERNEL_SRC)]
    if verbose:
        print(" ".join(cmd), file=sys.stderr)
    subprocess.run(cmd, check=True)
    os.replace(str(out) + ".tmp", out)
    return out


def yarn_inv_freq(head_dim: int, base: float, factor: float, orig_ctx: int, beta_fast: float = 32.0,
                  beta_slow: float = 1.0) -> tuple[np.ndarray, float]:
    """YaRN frequencies and attention factor, matching transformers' ``_compute_yarn_parameters``."""
    dim = head_dim
    pos_freqs = base ** (np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim))
    inv_extra = (1.0 / pos_freqs).astype(np.float32)
    inv_inter = (1.0 / (np.float32(factor) * pos_freqs)).astype(np.float32)

    def corr_dim(rot):
        return (dim * math.log(orig_ctx / (rot * 2 * math.pi))) / (2 * math.log(base))

    low = max(math.floor(corr_dim(beta_fast)), 0)
    high = min(math.ceil(corr_dim(beta_slow)), dim - 1)
    if low == high:
        high += 0.001
    ramp = np.clip((np.arange(dim // 2, dtype=np.float32) - low) / (high - low), 0, 1).astype(np.float32)
    extra_factor = (1 - ramp).astype(np.float32)
    inv = (inv_inter * (1 - extra_factor) + inv_extra * extra_factor).astype(np.float32)
    attn = 0.1 * math.log(factor) + 1.0 if factor > 1 else 1.0
    return inv, float(attn)


def rope_params(g: GGUFFile) -> tuple[np.ndarray, float]:
    md = g.metadata
    a = md["general.architecture"]
    hd = int(md.get(f"{a}.attention.key_length", md[f"{a}.embedding_length"] // md[f"{a}.attention.head_count"]))
    base = float(md.get(f"{a}.rope.freq_base", 10000.0))
    if md.get(f"{a}.rope.scaling.type") == "yarn":
        return yarn_inv_freq(hd, base, float(md[f"{a}.rope.scaling.factor"]),
                             int(md[f"{a}.rope.scaling.original_context_length"]))
    inv = (1.0 / base ** (np.arange(0, hd, 2, dtype=np.float32) / np.float32(hd))).astype(np.float32)
    return inv, 1.0


class KernelError(RuntimeError):
    pass


class Engine:
    """Native ternary Qwen3 engine.  Not thread-safe; use ``lock`` to serialize."""

    def __init__(self, gguf_path: str | Path, n_threads: int = 0, n_seq: int = 1, ctx: int = 4096):
        self.lib = C.CDLL(str(build_kernel()))
        L = self.lib
        L.dm_create.restype = C.c_void_p
        L.dm_create.argtypes = [C.c_char_p, C.c_int, C.POINTER(C.c_float), C.c_int, C.c_float, C.c_char_p, C.c_int]
        L.dm_free.argtypes = [C.c_void_p]
        L.dm_info.argtypes = [C.c_void_p, C.POINTER(C.c_int64)]
        L.dm_set_threads.argtypes = [C.c_void_p, C.c_int]
        L.dm_kv_alloc.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_char_p, C.c_int]
        L.dm_kv_copy.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int]
        ip = C.POINTER(C.c_int)
        L.dm_decode.argtypes = [C.c_void_p, C.c_int, ip, ip, ip, C.c_int, ip, C.POINTER(C.c_float), ip, C.c_char_p,
                                C.c_int]
        L.dm_last_ms.restype = C.c_double
        L.dm_last_ms.argtypes = [C.c_void_p]
        L.dm_bench_matmul.restype = C.c_double
        L.dm_bench_matmul.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int]
        L.dm_sample.argtypes = [C.POINTER(C.c_float), C.c_int, C.c_float, C.c_int, C.c_float, C.c_float,
                                C.POINTER(C.c_uint64), ip, C.c_int, C.c_float, C.c_float]
        L.dm_hamming_topk.argtypes = [C.POINTER(C.c_uint64), C.c_int, C.c_int, C.POINTER(C.c_uint64), C.c_int, ip, ip]
        L.dm_profile.argtypes = [C.c_void_p, C.POINTER(C.c_double), C.c_int]
        self.path = Path(gguf_path)
        with GGUFFile(self.path) as g:
            inv, attn = rope_params(g)
        self.inv_freq, self.attn_factor = inv, attn
        err = C.create_string_buffer(512)
        inv_c = np.ascontiguousarray(inv, dtype=np.float32)
        h = L.dm_create(str(self.path).encode(), int(n_threads), inv_c.ctypes.data_as(C.POINTER(C.c_float)), len(inv_c),
                        C.c_float(attn), err, 512)
        if not h:
            raise KernelError(err.value.decode(errors="replace"))
        self.h = C.c_void_p(h)
        info = (C.c_int64 * 10)()
        L.dm_info(self.h, info)
        (self.n_vocab, self.dim, self.n_layer, self.n_head, self.n_kv, self.head_dim, self.ffn, self.ctx_train,
         self.n_threads, self.weight_bytes) = list(info)
        self.lock = threading.RLock()
        self.n_seq = 0
        self.ctx = 0
        self.alloc_kv(n_seq, ctx)

    # ------------------------------------------------------------------
    def alloc_kv(self, n_seq: int, ctx: int):
        err = C.create_string_buffer(256)
        if self.lib.dm_kv_alloc(self.h, int(n_seq), int(ctx), err, 256) != 0:
            raise KernelError(err.value.decode())
        self.n_seq, self.ctx = n_seq, ctx

    def kv_bytes(self) -> int:
        return 2 * self.n_layer * self.n_seq * self.n_kv * self.ctx * self.head_dim * 2

    def set_threads(self, n: int) -> int:
        self.n_threads = self.lib.dm_set_threads(self.h, int(n))
        return self.n_threads

    def kv_copy(self, src: int, dst: int, n: int):
        if self.lib.dm_kv_copy(self.h, src, dst, n) != 0:
            raise KernelError("kv_copy out of range")

    def decode(self, seq, tok, pos, out_rows, want_logits: bool = True):
        """Low-level batched step.  Returns (logits [len(out_rows), vocab] or None, argmax ids)."""
        n = len(tok)
        seq_a = np.ascontiguousarray(seq, dtype=np.int32)
        tok_a = np.ascontiguousarray(tok, dtype=np.int32)
        pos_a = np.ascontiguousarray(pos, dtype=np.int32)
        out_a = np.ascontiguousarray(out_rows, dtype=np.int32)
        logits = np.empty((len(out_a), self.n_vocab), dtype=np.float32) if want_logits and len(out_a) else None
        am = np.empty(max(len(out_a), 1), dtype=np.int32)
        err = C.create_string_buffer(256)
        ip = C.POINTER(C.c_int)
        rc = self.lib.dm_decode(self.h, n, seq_a.ctypes.data_as(ip), tok_a.ctypes.data_as(ip), pos_a.ctypes.data_as(ip),
                                len(out_a), out_a.ctypes.data_as(ip),
                                logits.ctypes.data_as(C.POINTER(C.c_float)) if logits is not None else None,
                                am.ctypes.data_as(ip), err, 256)
        if rc != 0:
            raise KernelError(err.value.decode())
        return logits, am[:len(out_a)]

    def prefill(self, seq: int, tokens, start: int = 0, chunk: int = 256, want_logits: bool = True,
                all_logits: bool = False):
        """Feed tokens at positions start.. ; returns logits of the last token (or all)."""
        tokens = list(tokens)
        outs, ams = [], []
        last = None
        for i in range(0, len(tokens), chunk):
            part = tokens[i:i + chunk]
            n = len(part)
            pos = np.arange(start + i, start + i + n, dtype=np.int32)
            rows = list(range(n)) if all_logits else ([n - 1] if i + chunk >= len(tokens) else [])
            lg, am = self.decode([seq] * n, part, pos, rows, want_logits)
            if all_logits:
                outs.append(lg)
                ams.append(am)
            elif rows:
                last = (lg, am)
        if all_logits:
            return (np.concatenate(outs) if want_logits else None), np.concatenate(ams)
        return last

    PROFILE_STAGES = ("embed", "qkv", "rope_kv", "attn", "o", "gate_up", "swiglu_q", "down", "head", "norm_q")

    def profile(self, reset: bool = True) -> dict:
        """Accumulated milliseconds per forward stage since the last reset."""
        buf = (C.c_double * len(self.PROFILE_STAGES))()
        self.lib.dm_profile(self.h, buf, int(reset))
        return dict(zip(self.PROFILE_STAGES, list(buf)))

    def bench_matmul(self, which: int, n_tokens: int = 1, iters: int = 50) -> float:
        """Microseconds per call for one weight matrix (0=qkv 1=o 2=gate_up 3=down 4=lm_head)."""
        return self.lib.dm_bench_matmul(self.h, which, n_tokens, iters)

    def sample(self, logits: np.ndarray, temp=0.7, top_k=20, top_p=0.85, min_p=0.0, rng_state=None, recent=(),
               rep_penalty=1.0, presence_penalty=0.0) -> int:
        lg = np.ascontiguousarray(logits, dtype=np.float32)
        st = rng_state if rng_state is not None else (C.c_uint64 * 1)(0x9E3779B97F4A7C15)
        rec = np.ascontiguousarray(list(recent), dtype=np.int32)
        return self.lib.dm_sample(lg.ctypes.data_as(C.POINTER(C.c_float)), lg.shape[-1], C.c_float(temp), int(top_k),
                                  C.c_float(top_p), C.c_float(min_p), st, rec.ctypes.data_as(C.POINTER(C.c_int)),
                                  len(rec), C.c_float(rep_penalty), C.c_float(presence_penalty))

    def close(self):
        if getattr(self, "h", None):
            self.lib.dm_free(self.h)
            self.h = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


def hamming_topk(lib, db: np.ndarray, q: np.ndarray, k: int):
    """NEON popcount top-k over uint64 codes [n, words]."""
    n, words = db.shape
    k = min(k, n)
    idx = np.empty(k, dtype=np.int32)
    dist = np.empty(k, dtype=np.int32)
    if n == 0 or k == 0:
        return idx[:0], dist[:0]
    db = np.ascontiguousarray(db, dtype=np.uint64)
    q = np.ascontiguousarray(q, dtype=np.uint64)
    m = lib.dm_hamming_topk(db.ctypes.data_as(C.POINTER(C.c_uint64)), n, words, q.ctypes.data_as(C.POINTER(C.c_uint64)),
                            k, idx.ctypes.data_as(C.POINTER(C.c_int)), dist.ctypes.data_as(C.POINTER(C.c_int)))
    return idx[:m], dist[:m]
