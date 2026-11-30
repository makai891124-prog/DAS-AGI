"""Fused CUDA primitives for the quaternion HyperWorld models (JIT-built, Windows and Linux).

The extension is compiled on first use with ``torch.utils.cpp_extension.load``.  On Windows the MSVC
environment is imported from ``vcvars64.bat`` when ``cl`` is not already on PATH.

Public API (all differentiable, float32 or float64, CUDA tensors, last dim 4 = (w, x, y, z)):

``linear_scan(c, b, h0)``     h_t = c_t * h_{t-1} + b_t  (Hamilton product),  c, b: (B, T, K, 4), h0: (B, K, 4)
``prefix_product(a)``         h_t = a_t ... a_1  (left order, h_0 = 1); the pure group scan
``reset_scan(a, lam, anchor)`` h_t = lam_t a_t h_{t-1} + (1 - lam_t) anchor_t,  h_0 = 1
``qexp(g, live=None, k=1)``   exp of a pure quaternion, optional per-group identity mask
``quad_features(q)``          upper triangle of q q^T, 10 numbers
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent
_EXT = None
_ERR: str | None = None


def _vcvars_bat() -> Path | None:
    pf = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    vswhere = Path(pf) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
    if vswhere.exists():
        out = subprocess.run(
            [str(vswhere), "-latest", "-products", "*", "-requires",
             "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
            capture_output=True, text=True,
        ).stdout.strip()
        if out:
            bat = Path(out) / "VC" / "Auxiliary" / "Build" / "vcvars64.bat"
            if bat.exists():
                return bat
    return None


def _import_msvc_env() -> None:
    """Make ``cl`` available to the extension build by importing the vcvars64 environment."""
    if shutil.which("cl"):
        return
    bat = _vcvars_bat()
    if bat is None:
        raise RuntimeError("MSVC (cl.exe) not found: install the VS Build Tools C++ workload")
    out = subprocess.run(f'cmd /c "call "{bat}" >nul 2>&1 && set"', capture_output=True, text=True,
                         errors="replace").stdout
    for line in out.splitlines():
        k, sep, v = line.partition("=")
        if sep and k:
            os.environ[k] = v
    os.environ["DISTUTILS_USE_SDK"] = "1"
    os.environ["MSSdk"] = "1"
    if not shutil.which("cl"):
        raise RuntimeError("vcvars64.bat did not expose cl.exe")


def load(verbose: bool = False):
    """Build (first call) and return the extension module; raises if CUDA or a compiler is missing."""
    global _EXT, _ERR
    if _EXT is not None:
        return _EXT
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")
    try:
        from torch.utils.cpp_extension import load as jit_load

        major, minor = torch.cuda.get_device_capability()
        os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        cflags, cuflags = [], ["-O3", "--expt-relaxed-constexpr"]
        if sys.platform == "win32":
            _import_msvc_env()
            os.environ["VSLANG"] = "1033"  # English cl banner so torch can parse the compiler version
            cflags += ["/O2", "/std:c++17"]
            # recent MSVC toolsets are newer than what the pinned nvcc whitelists
            cuflags += ["-allow-unsupported-compiler", "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"]
        else:
            cflags += ["-O3"]
        build = _HERE / "_build"
        build.mkdir(exist_ok=True)
        with warnings.catch_warnings():
            # torch cannot decode the localized cl banner on some Windows locales; harmless for the build
            warnings.filterwarnings("ignore", message="Error checking compiler version")
            _EXT = jit_load(
                name=f"hyperworld_cuda_sm{major}{minor}",
                sources=[str(_HERE / "hw_ext.cpp"), str(_HERE / "hw_kernels.cu")],
                extra_include_paths=[str(_HERE)],
                extra_cflags=cflags,
                extra_cuda_cflags=cuflags,
                build_directory=str(build),
                verbose=verbose,
            )
    except Exception as e:  # keep the reason for ``available()`` diagnostics
        _ERR = f"{type(e).__name__}: {e}"
        raise
    return _EXT


def available() -> bool:
    """True when the extension can be built and loaded on this machine."""
    if _EXT is not None:
        return True
    if _ERR is not None or not torch.cuda.is_available():
        return False
    try:
        load()
    except Exception:
        return False
    return True


def build_error() -> str | None:
    return _ERR


def _conj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def _qmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ), -1)


class _LinearScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, c, b, h0, segments):
        ext = load()
        c, h0 = c.contiguous(), h0.contiguous()
        b = b.contiguous() if b is not None else None
        h = ext.scan_fwd(c, b, h0, segments)
        ctx.save_for_backward(c, h, h0)
        ctx.has_b, ctx.segments = b is not None, segments
        return h

    @staticmethod
    def backward(ctx, gh):
        c, h, h0 = ctx.saved_tensors
        dc, G = load().scan_bwd(c, h, h0, gh.contiguous(), ctx.segments)
        dh0 = _qmul(_conj(c[:, 0]), G[:, 0])
        return dc, (G if ctx.has_b else None), dh0, None


def linear_scan(c: torch.Tensor, b: torch.Tensor | None, h0: torch.Tensor, segments: int = 0) -> torch.Tensor:
    """h_t = c_t * h_{t-1} + b_t, h_{-1} = h0.  ``segments`` = 0 picks the chunk count automatically."""
    return _LinearScan.apply(c, b, h0, segments)


def _identity(shape, like: torch.Tensor) -> torch.Tensor:
    h0 = like.new_zeros(*shape, 4)
    h0[..., 0] = 1.0
    return h0


def prefix_product(a: torch.Tensor, segments: int = 0, order: str = "left") -> torch.Tensor:
    """Running quaternion product.  ``left``: P_t = a_t ... a_1;  ``right``: P_t = a_1 ... a_t."""
    if order == "right":
        return _conj(prefix_product(_conj(a), segments, "left"))
    return linear_scan(a, None, _identity((a.shape[0], a.shape[2]), a), segments)


def reset_scan(a: torch.Tensor, lam: torch.Tensor, anchor: torch.Tensor, segments: int = 0) -> torch.Tensor:
    """h_t = lam_t a_t h_{t-1} + (1 - lam_t) anchor_t with h_0 = 1; lam has a trailing size-1 dim."""
    return linear_scan(lam * a, (1 - lam) * anchor, _identity((a.shape[0], a.shape[2]), a), segments)


class _SignCumprod(torch.autograd.Function):
    @staticmethod
    def forward(ctx, sig):
        s = 1 - 2 * (torch.cumsum((sig < 0).to(sig.dtype), 1) % 2)
        ctx.save_for_backward(sig, s)
        return s

    @staticmethod
    def backward(ctx, g):
        # d s_t / d sig_k = s_t * sig_k for t >= k because 1 / sig_k = sig_k
        sig, s = ctx.saved_tensors
        return sig * torch.flip(torch.cumsum(torch.flip(g * s, (1,)), 1), (1,))


def sign_cumprod(sig: torch.Tensor) -> torch.Tensor:
    """Running product of +-1 values along dim 1 (the commutative sign channel), as a parity count.

    Unlike ``torch.cumprod`` it needs no zero check in backward, so it can be captured in a CUDA graph.
    """
    return _SignCumprod.apply(sig)


def scalar_affine_scan(c: torch.Tensor, b: torch.Tensor, s0: float = 1.0, segments: int = 0) -> torch.Tensor:
    """s_t = c_t s_{t-1} + b_t for real scalars c, b: (B, T, K), via real quaternions; returns (B, T, K)."""
    pad = lambda x: torch.nn.functional.pad(x.unsqueeze(-1), (0, 3))
    h0 = pad(torch.full_like(c[:, 0], s0))
    return linear_scan(pad(c), pad(b), h0, segments)[..., 0]


class _QExp(torch.autograd.Function):
    @staticmethod
    def forward(ctx, g, live, k):
        g = g.contiguous()
        ctx.save_for_backward(g, live)
        ctx.k = k
        return load().qexp_fwd(g, live, k)

    @staticmethod
    def backward(ctx, gq):
        g, live = ctx.saved_tensors
        return load().qexp_bwd(gq.contiguous(), g, live, ctx.k), None, None


def qexp(g: torch.Tensor, live: torch.Tensor | None = None, k: int = 1) -> torch.Tensor:
    """exp of pure quaternions g (..., 3) -> unit quaternions (..., 4).

    ``live`` holds one flag per ``k`` consecutive quaternions (flattened); a False flag forces the
    identity and a zero gradient, matching ``torch.where(live, qexp(g), identity)``.
    """
    return _QExp.apply(g, None if live is None else live.reshape(-1).to(torch.uint8), k)


class _Quad(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q):
        q = q.contiguous()
        ctx.save_for_backward(q)
        return load().quad_fwd(q)

    @staticmethod
    def backward(ctx, gf):
        (q,) = ctx.saved_tensors
        return load().quad_bwd(gf.contiguous(), q)


def quad_features(q: torch.Tensor) -> torch.Tensor:
    """Upper triangle of q q^T (10 numbers, ``torch.triu_indices`` order)."""
    return _Quad.apply(q)
