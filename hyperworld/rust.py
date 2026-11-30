"""ctypes bridge to the Rust port (``rust/``): scans, exp / quadratic features and the HwSeq loss gradient.

The shared library is ``rust/target/release/hyperworld.{dll,so,dylib}`` (``cargo build --release`` in ``rust/``) or the
file named by ``HW_RUST_LIB``.  Tensors are exchanged as C-contiguous numpy arrays of float32 / float64 laid out like the
torch tensors of the Python package (``[B, T, K, 4]`` for quaternion states).  ``RAYON_NUM_THREADS`` selects the number
of worker threads and must be set before the first call.

    from hyperworld import rust
    if rust.available():
        h = rust.prefix_product(a)          # a: (B, T, K, 4) float32 / float64 numpy array
"""

from __future__ import annotations

import ctypes as C
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CRATE = ROOT / "rust"

_lib = None
_err = None


def _candidates():
    env = os.environ.get("HW_RUST_LIB")
    if env:
        yield Path(env)
    name = {"win32": "hyperworld.dll", "darwin": "libhyperworld.dylib"}.get(sys.platform, "libhyperworld.so")
    yield CRATE / "target" / "release" / name


def build(quiet: bool = True) -> bool:
    """``cargo build --release`` in ``rust/``; returns True when the library exists afterwards."""
    try:
        subprocess.run(["cargo", "build", "--release"], cwd=CRATE, check=True,
                       stdout=subprocess.DEVNULL if quiet else None, stderr=subprocess.DEVNULL if quiet else None)
    except (OSError, subprocess.CalledProcessError) as e:  # pragma: no cover - depends on the toolchain
        global _err
        _err = f"cargo build failed: {e}"
        return False
    return _load() is not None


_I64, _I32, _P, _D = C.c_int64, C.c_int32, C.c_void_p, C.c_double
_SIGS = {
    "hw_prefix_product": [_P, _I64, _I64, _I64, _I32, _I32, _P],
    "hw_linear_scan_fwd": [_P, _P, _P, _I64, _I64, _I64, _I32, _I32, _P],
    "hw_linear_scan_bwd": [_P, _P, _P, _P, _I64, _I64, _I64, _I32, _I32, _P, _P, _P],
    "hw_qexp_fwd": [_P, _I64, _P],
    "hw_qexp_bwd": [_P, _P, _I64, _P],
    "hw_quad_fwd": [_P, _I64, _P],
    "hw_quad_bwd": [_P, _P, _I64, _P],
    "hw_sign_cumprod": [_P, _I64, _I64, _I64, _P],
    "hw_model_loss_grad": [_I32, _I64, _I64, _I64, _I64, _P, _P, _P, _P, _I64, _I64, _I32, _P, _P],
}


def _load():
    global _lib, _err
    if _lib is not None:
        return _lib
    for path in _candidates():
        if path.exists():
            try:
                _lib = C.CDLL(str(path))
            except OSError as e:  # pragma: no cover
                _err = str(e)
                continue
            _lib.hw_abi_version.restype = C.c_int32
            _lib.hw_num_threads.restype = C.c_int32
            _lib.hw_model_num_params.restype = C.c_int64
            _lib.hw_model_num_params.argtypes = [C.c_int32] + [C.c_int64] * 4
            for name, sig in _SIGS.items():
                for sfx in ("f32", "f64"):
                    fn = getattr(_lib, f"{name}_{sfx}")
                    fn.restype, fn.argtypes = C.c_int32, sig
            _lib.hw_adamw_clip_f64.restype = C.c_int32
            _lib.hw_adamw_clip_f64.argtypes = [_P, _P, _I64, _D, _I32, _D, _P]
            return _lib
    _err = _err or "rust library not built (cd rust && cargo build --release)"
    return None


def available() -> bool:
    return _load() is not None


def build_error() -> str | None:
    return _err


def num_threads() -> int:
    return int(_load().hw_num_threads())


def _suffix(x: np.ndarray) -> str:
    if x.dtype == np.float32:
        return "f32"
    if x.dtype == np.float64:
        return "f64"
    raise TypeError(f"float32 or float64 expected, got {x.dtype}")


def _c(x, like=None):
    dt = like.dtype if like is not None else None
    return np.ascontiguousarray(x, dtype=dt)


def _p(x):
    return None if x is None else x.ctypes.data_as(C.c_void_p)


def _call(name, suffix, *args):
    rc = getattr(_load(), f"{name}_{suffix}")(*args)
    if rc != 0:
        raise ValueError(f"{name}_{suffix} returned {rc}")


def prefix_product(a: np.ndarray, par: int = 0, segments: int = 0) -> np.ndarray:
    """``h_t = a_t h_{t-1}`` from the identity; ``a``: (B, T, K, 4).  ``par``: 0 auto, 1 serial, 2 force parallel."""
    a = _c(a)
    B, T, K, _ = a.shape
    out = np.empty_like(a)
    _call("hw_prefix_product", _suffix(a), _p(a), B, T, K, par, segments, _p(out))
    return out


def linear_scan(c: np.ndarray, b: np.ndarray | None, h0: np.ndarray, par: int = 0, segments: int = 0) -> np.ndarray:
    """``h_t = c_t h_{t-1} + b_t`` with state ``h0`` of shape (B, K, 4)."""
    c = _c(c)
    b = None if b is None else _c(b, c)
    h0 = _c(h0, c)
    B, T, K, _ = c.shape
    out = np.empty_like(c)
    _call("hw_linear_scan_fwd", _suffix(c), _p(c), _p(b), _p(h0), B, T, K, par, segments, _p(out))
    return out


def linear_scan_bwd(c, h, h0, gh, par: int = 0, segments: int = 0):
    """Returns ``(dc, db, dh0)`` of the linear scan."""
    c = _c(c)
    h, gh, h0 = _c(h, c), _c(gh, c), _c(h0, c)
    B, T, K, _ = c.shape
    dc, db, dh0 = np.empty_like(c), np.empty_like(c), np.empty_like(h0)
    _call("hw_linear_scan_bwd", _suffix(c), _p(c), _p(h), _p(h0), _p(gh), B, T, K, par, segments, _p(dc), _p(db), _p(dh0))
    return dc, db, dh0


def qexp(g: np.ndarray) -> np.ndarray:
    g = _c(g)
    out = np.empty(g.shape[:-1] + (4,), g.dtype)
    _call("hw_qexp_fwd", _suffix(g), _p(g), g.size // 3, _p(out))
    return out


def qexp_bwd(gq: np.ndarray, g: np.ndarray) -> np.ndarray:
    g = _c(g)
    gq = _c(gq, g)
    out = np.empty_like(g)
    _call("hw_qexp_bwd", _suffix(g), _p(gq), _p(g), g.size // 3, _p(out))
    return out


def quad(q: np.ndarray) -> np.ndarray:
    q = _c(q)
    out = np.empty(q.shape[:-1] + (10,), q.dtype)
    _call("hw_quad_fwd", _suffix(q), _p(q), q.size // 4, _p(out))
    return out


def quad_bwd(gf: np.ndarray, q: np.ndarray) -> np.ndarray:
    q = _c(q)
    gf = _c(gf, q)
    out = np.empty_like(q)
    _call("hw_quad_bwd", _suffix(q), _p(gf), _p(q), q.size // 4, _p(out))
    return out


def sign_cumprod(sig: np.ndarray) -> np.ndarray:
    """Running product of +-1 signs along axis 1 of a (B, T, K) array."""
    sig = _c(sig)
    B, T, K = sig.shape
    out = np.empty_like(sig)
    _call("hw_sign_cumprod", _suffix(sig), _p(sig), B, T, K, _p(out))
    return out


def model_num_params(dim: int, v: int, c: int, ks: int, kq: int) -> int:
    n = _load().hw_model_num_params(dim, v, c, ks, kq)
    if n < 0:
        raise ValueError("invalid model configuration")
    return int(n)


def flatten_state_dict(module) -> np.ndarray:
    """Flatten a ``HyperWorldSeq`` / ``OctoWorldSeq`` into the parameter layout of the Rust model."""
    sd = module.state_dict()
    keys = []
    if getattr(module, "ks", 0):
        keys += ["sign_gen.weight", "sign_gen.bias"]
    keys += ["quat_gen.weight", "quat_gen.bias"] if "quat_gen.weight" in sd else ["gen.weight", "gen.bias"]
    keys += ["head.weight", "head.bias"]
    return np.concatenate([sd[k].detach().cpu().double().numpy().ravel() for k in keys])


def model_loss_grad(dim, params, tok, lens, labels, v, c, ks, kq, mode: int = 0):
    """Mean cross-entropy at the last token and the gradient w.r.t. the flat parameter vector.

    ``tok``: (B, T) uint8 token ids (0 = padding), ``lens`` / ``labels``: (B,).  Returns ``(loss, n_correct, grad)``.
    """
    params = np.ascontiguousarray(params)
    sfx = _suffix(params)
    tok = np.ascontiguousarray(tok, dtype=np.uint8)
    lens = np.ascontiguousarray(lens, dtype=np.int64)
    labels = np.ascontiguousarray(labels, dtype=np.int64)
    B, T = tok.shape
    grad = np.empty_like(params)
    stats = np.zeros(2, np.float64)
    _call("hw_model_loss_grad", sfx, dim, v, c, ks, kq, _p(params), _p(tok), _p(lens), _p(labels), B, T, mode, _p(grad),
          _p(stats))
    return stats[0] / B, int(stats[1]), grad


def adamw_clip(p: np.ndarray, g: np.ndarray, lr: float, steps: int, max_norm: float):
    """Clip ``g`` to ``max_norm`` and apply ``steps`` AdamW updates with it; returns ``(p, unclipped_norm)``."""
    p, g = np.array(p, np.float64), np.array(g, np.float64)
    norm = C.c_double()
    rc = _load().hw_adamw_clip_f64(_p(p), _p(g), p.size, lr, steps, max_norm, C.addressof(norm))
    if rc != 0:
        raise ValueError(f"hw_adamw_clip_f64 returned {rc}")
    return p, norm.value
