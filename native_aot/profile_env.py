import os
import sys
from pathlib import Path


PROFILE = Path(__file__).resolve().parent
ROOT = PROFILE.parent
VENV = ROOT / ".venv-aot"
WORK = VENV / "work"
OUT = WORK / "build"
BINARY = OUT / "das-aot"


def environment(work):
    if Path(sys.prefix).resolve() != VENV or VENV.is_symlink():
        raise SystemExit("Run with .venv-aot/bin/python (see native_aot/README.md)")
    for name in ("tmp", "home", "cache"):
        (work / name).mkdir(parents=True, exist_ok=True)
    return {
        "PATH": os.pathsep.join((str(VENV / "bin"), "/usr/bin", "/bin")),
        "VIRTUAL_ENV": str(VENV),
        "TMPDIR": str(work / "tmp"),
        "HOME": str(work / "home"),
        "XDG_CACHE_HOME": str(work / "cache"),
        "NUITKA_CACHE_DIR": str(work / "cache"),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "42",
        "LANG": "en_US.UTF-8",
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
