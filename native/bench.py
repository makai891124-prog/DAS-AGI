"""Reproduce the Q8 comparison. All backends consume identical, already-packed bytes."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import random
import statistics
import subprocess
import tempfile
import time

import numpy as np

from das_agi.order_audit import evaluate_length
from native.program import pack_planes, q8_program
from native.runtime import PatternPredictor, Runtime


def numpy_q8(data, count_flips=False):
    a = np.frombuffer(data, dtype="<u4").reshape(-1,16,8).copy()
    x, y, sign = (a[:,k] for k in range(3))
    flips = 0
    for k in range(4,16):
        tok = a[:,k]
        if count_flips:
            # Two sign writes flip y&t and x; the x/y writes flip ~t and t.
            flips += sum(int(v).bit_count() for v in (y & tok).flat)
            flips += sum(int(v).bit_count() for v in x.flat) + tok.size*32
        sign ^= x ^ (y & tok)
        x ^= ~tok
        y ^= tok
    return a.tobytes(), flips


def elapsed(fn):
    t = time.perf_counter_ns()
    value = fn()
    return value, (time.perf_counter_ns()-t)/1e6


def benchmark(binary, metal, repeats):
    code = q8_program(12)
    runtime = Runtime()
    samples = []
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)/"q8.btec"
        p.write_bytes(code)
        for tapes in (16,512,8192):
            arr = np.random.default_rng(42).integers(0,2**32,(tapes,16,8),dtype="<u4")
            arr[:,:4] = 0
            data = arr.tobytes()
            expected, flips = numpy_q8(data,True)
            backends = ["numpy","abi","abi-q8","1","4","q8"] + (["metal"] if metal else [])
            times = {b: [] for b in backends}
            order_rng = random.Random(127)
            for rep in range(repeats+1):
                order_rng.shuffle(backends)
                for b in backends:
                    if b == "numpy":
                        (out,_), wall = elapsed(lambda: numpy_q8(data))
                        entry = dict(wall_ms=wall)
                    elif b.startswith("abi"):
                        out, wall = elapsed(lambda: runtime.once(code,data,fused_q8=(b=="abi-q8")))
                        entry = dict(wall_ms=wall)
                    else:
                        res, wall = elapsed(lambda: subprocess.run(
                            [binary,p,"once","1",b],input=data,capture_output=True,check=True,timeout=30))
                        out = res.stdout
                        stats = json.loads(res.stderr)
                        entry = dict(wall_ms=wall,dispatch_ms=stats["dispatch_ms"])
                        if b == "metal":
                            entry["gpu_ms"] = stats["gpu_ms"]
                    if out != expected:
                        raise RuntimeError(f"tape mismatch on {b}")
                    if rep:
                        times[b].append(entry)
            samples.append(dict(tapes=tapes, words=256*tapes, written_bit_flips=flips,
                                sha256=hashlib.sha256(expected).hexdigest(),
                                ms_median={b:{k:statistics.median(v[k] for v in runs)
                                               for k in runs[0]} for b,runs in times.items()},
                                samples=times))
    rows = list(itertools.product((0,1), repeat=12))
    _, pack_ms = elapsed(lambda: pack_planes(rows,4))
    audit, audit_ms = elapsed(lambda: evaluate_length(12))
    from das_agi.spectral import SpectralLearner
    train = np.array(list(itertools.product((0,1), repeat=5)))
    model = SpectralLearner().fit(train, train[:,0]^train[:,2]^train[:,4])
    predictor, compile_ms = elapsed(lambda: PatternPredictor(
        dict(n=model.n,bias=model.bias,weights=model.weights),runtime))
    patterns = {}
    for batch in (1,256,8192):
        X = np.random.default_rng(16).integers(0,2,(batch,5),dtype=np.uint8)
        teacher, student, specialized = [], [], []
        for i in range(repeats+1):
            want, t = elapsed(lambda: model.predict(X)>=.5)
            got, s = elapsed(lambda: predictor.labels(X))
            direct, z = elapsed(lambda: X[:,0]^X[:,2]^X[:,4])
            if not np.array_equal(want,got) or not np.array_equal(want,direct):
                raise RuntimeError("exported labels differ from trained model")
            if i:
                teacher.append(t); student.append(s); specialized.append(z)
        patterns[batch] = dict(teacher_ms=statistics.median(teacher),
                               student_ms=statistics.median(student),
                               known_formula_ms=statistics.median(specialized),all_equal=True)
    return dict(task="12 left i/j actions, packed Q8", seed=42, discarded_warmups=1,
                repeats=repeats, results=samples, original_audit=audit,
                original_audit_ms=audit_ms, pack_4096_rows_ms=pack_ms,
                pattern_compile_ms=compile_ms, pattern_frames=len(predictor.code)//8,
                pattern_batches=patterns)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, default=Path("native/build/btec"))
    parser.add_argument("--metal", action="store_true")
    parser.add_argument("--repeats", type=int, default=7)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    print(json.dumps(benchmark(args.binary.resolve(), args.metal, args.repeats),indent=2))
