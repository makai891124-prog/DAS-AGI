"""Optional in-process CPU bridge: no external process or model runtime per batch."""
import ctypes
import os
from pathlib import Path
import sys

from .program import compile_pattern


class Runtime:
    def __init__(self, library=None):
        suffix = ".dylib" if sys.platform == "darwin" else ".so"
        default = Path(__file__).parent / "build" / ("libbtec"+suffix)
        self.library = ctypes.CDLL(str(library or os.environ.get("BTEC_LIB") or default))
        self.fn = self.library.btec_once_v1
        self.fn.argtypes = [ctypes.c_char_p,ctypes.c_size_t,ctypes.c_char_p,
                            ctypes.POINTER(ctypes.c_char),ctypes.c_size_t,ctypes.c_int]
        self.fn.restype = ctypes.c_int

    def once(self, code: bytes, data: bytes, *, fused_q8=False) -> bytes:
        if not (0 < len(data) <= 16384*512 and len(data)%512 == 0):
            raise ValueError("expected 1..16384 packed tapes")
        out = ctypes.create_string_buffer(len(data))
        result = self.fn(code,len(code),data,out,len(data),fused_q8)
        if result:
            reasons = {1:"unsupported endianness",2:"invalid buffer size",3:"work budget exceeded",
                       4:"program is not canonical Q8",5:"allocation failed"}
            raise RuntimeError(f"BTEC: {reasons[result]}")
        return out.raw


class PatternPredictor:
    """Compile a LocalAGI pattern once; return its labels for a dense binary feature batch."""
    def __init__(self, pattern, runtime=None):
        self.code = compile_pattern(pattern)
        self.n = pattern["n"]
        self.runtime = runtime or Runtime()

    def labels(self, features):
        import numpy as np

        X = np.asarray(features)
        if (X.ndim != 2 or X.shape[1] != self.n or not 1 <= len(X) <= 16384*256
                or not ((X == 0) | (X == 1)).all()):
            raise ValueError(f"expected a nonempty binary batch with {self.n} columns, at most 4194304 rows")
        tapes = (len(X)+255)//256
        buf = np.zeros((tapes,16,32),dtype=np.uint8)
        x = np.zeros((tapes*256,self.n),dtype=np.uint8)
        x[:len(X)] = X
        buf[:,:self.n,:] = np.packbits(x.reshape(tapes,256,self.n).transpose(0,2,1),
                                        axis=2,bitorder="little")
        out = self.runtime.once(self.code,buf.tobytes())
        plane = np.frombuffer(out,dtype=np.uint8).reshape(tapes,16,32)[:,self.n]
        return np.unpackbits(plane,bitorder="little")[:len(X)]
