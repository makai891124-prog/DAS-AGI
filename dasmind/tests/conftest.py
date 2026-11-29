import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dasmind import models  # noqa: E402
from dasmind.engine import has_i8mm  # noqa: E402


def _installed(name):
    return all(models.is_installed(rf) for rf in models.TOKENIZER_FILES[:1]) and models.is_installed(models.MODELS[name])


needs_kernel = pytest.mark.skipif(not has_i8mm(), reason="needs an ARM64 CPU with I8MM")
needs_model = pytest.mark.skipif(not (has_i8mm() and _installed(models.DEFAULT_MODEL)),
                                 reason="default model not downloaded (dasmind download)")
