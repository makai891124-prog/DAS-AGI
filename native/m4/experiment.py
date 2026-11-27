"""Reproduce the exact-recall latency sweep and held-out digits experiment locally."""
import argparse
import gc
import hashlib
import json
import platform
import random
import subprocess
from time import perf_counter_ns

import numpy as np

from .index import HammingIndex, NibbleRule

BACKENDS = ("numpy", "neon", "sme2", "metal")


def timed(fn):
    start = perf_counter_ns()
    value = fn()
    return value, (perf_counter_ns()-start)/1e6


def stats(samples):
    return dict(p50=float(np.median(samples)), p95=float(np.percentile(samples,95)),
                samples_ms=samples)


def numpy_search(db, queries):
    words = db.view(np.uint64)
    out = []
    for q in queries.view(np.uint64):
        pair = (4097,0)
        for i in range(0,len(words),8192):
            ds = np.bitwise_count(words[i:i+8192] ^ q).sum(axis=1,dtype=np.uint16)
            j = int(ds.argmin())
            pair = min(pair,(int(ds[j]),i+j))
        out.append(pair[::-1])
    return np.array(out, dtype=np.uint32)


def sweep(rows, repeats, seed):
    rng = np.random.default_rng(seed)
    db = rng.integers(0,256,(rows,512),dtype=np.uint8)
    sizes = [1] if rows == 1_000_000 else [1,16,48]
    q = rng.integers(0,256,(max(sizes),512),dtype=np.uint8)
    want = numpy_search(db,q)
    order = list(BACKENDS)
    random.Random(seed+rows).shuffle(order)
    runs = {}
    for name in order:
        idx = None
        if name == "numpy":
            setup = 0.0
            search = lambda x: numpy_search(db,x)
        else:
            idx, setup = timed(lambda: HammingIndex(db,name))
            search = idx.search
        cases = {}
        for n in sizes:
            times = []
            for rep in range(repeats+1):
                result, wall = timed(lambda: search(q[:n]))
                np.testing.assert_array_equal(result, want[:n])
                if rep:
                    times.append(wall)
            cases[n] = stats(times)
        runs[name] = dict(index_ms=setup, query_ms=cases)
        if idx is not None:
            idx.close()
        gc.collect()
    return dict(rows=rows,record_bytes=512,backend_order=order,measurements=runs,
                oracle_sha256=hashlib.sha256(want.tobytes()).hexdigest())


def encode(x, single=False):
    thresholds = np.array([8]) if single else np.arange(1,17)
    payload = np.packbits(x[:,:,None] >= thresholds, axis=None, bitorder="little")
    out = np.zeros((len(x),512),dtype=np.uint8)
    out[:,:8*len(thresholds)] = payload.reshape(len(x),-1)
    return out


def digits(seed, repeats, measure):
    from scipy.spatial.distance import cdist
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    x,y = load_digits(return_X_y=True)
    train,test = train_test_split(np.arange(len(y)),test_size=.25,stratify=y,random_state=seed)
    t,truth = x[test],y[test]
    results = []
    for n in (128,512,len(train)):
        # A seeded stratified split for each size (not necessarily nested).
        ids = train if n == len(train) else train_test_split(
            train,train_size=n,stratify=y[train],random_state=seed)[0]
        bank,labels = x[ids],y[ids]
        ref_d = cdist(t,bank,metric="cityblock")
        ref = ref_d.argmin(axis=1)
        oracle = np.column_stack((ref,ref_d[np.arange(len(t)),ref])).astype(np.uint32)
        bin_ref = cdist(t>=8,bank>=8,metric="hamming").argmin(axis=1)
        entry = dict(train=n,test=len(test),l1_correct=int((labels[ref]==truth).sum()),
                     l2_correct=int((labels[cdist(t,bank,"sqeuclidean").argmin(axis=1)]==truth).sum()),
                     one_bit_correct=int((labels[bin_ref]==truth).sum()), backends={})
        # All timings here start with raw query pixels and end with labels.
        def direct():
            return labels[cdist(t,bank,"cityblock").argmin(axis=1)]

        if measure:
            entry["scipy_l1_raw_ms"] = stats([timed(direct)[1] for _ in range(repeats+1)][1:])
        for name in BACKENDS[1:]:
            idx, setup = timed(lambda: HammingIndex(encode(bank),name))
            with idx:
                pred = idx.search(encode(t))
                np.testing.assert_array_equal(oracle, pred)
                def classify():
                    return labels[idx.search(encode(t))[:,0]]
                detail = dict(correct=int((labels[pred[:,0]]==truth).sum()),
                              exact_ids_and_distances=int(np.all(pred==oracle,axis=1).sum()),
                              setup_ms=setup)
                if measure:
                    times = []
                    for rep in range(repeats+1):
                        got, wall = timed(classify)
                        np.testing.assert_array_equal(got, labels[ref])
                        if rep:
                            times.append(wall)
                    detail["raw_ms"] = stats(times)
                entry["backends"][name] = detail
        results.append(entry)
    return dict(split_seed=seed, results=results)


def rules(repeats, seed):
    from das_agi.spectral import SpectralLearner
    from native.runtime import PatternPredictor
    x = ((np.arange(16)[:,None] >> np.arange(3,-1,-1)) & 1).astype(np.uint8)
    train = np.array([0,1,2,3,4,5,7,8,10,11,12,14])
    target = x[:,0]^x[:,2]
    model = SpectralLearner().fit(x[train],target[train])
    table = (model.predict(x)>=.5).astype(np.uint8)
    pattern = dict(n=4,bias=model.bias,weights=model.weights)
    rule, setup = timed(lambda: NibbleRule(pattern))
    old = PatternPredictor(pattern)
    rng = np.random.default_rng(seed)
    runs = {}
    for n in (1,256,8192):
        ids = rng.integers(0,16,n,dtype=np.uint8)
        raw = x[ids]
        packed = ids[::2].copy()
        packed[:n//2] |= ids[1::2]<<4
        def numpy_packed():
            out = np.empty(n,dtype=np.uint8)
            out[::2] = table[packed & 15]
            out[1::2] = table[packed[:n//2] >> 4]
            return out
        paths = {"teacher_raw": lambda: model.predict(raw)>=.5,
                 "btec_raw": lambda: old.labels(raw),
                 "luti4_raw": lambda: rule.labels_from_features(raw),
                 "luti4_packed": lambda: rule.labels(packed,n),
                 "numpy_packed": numpy_packed,
                 "known_formula_raw": lambda: raw[:,0]^raw[:,2]}
        times = {key:[] for key in paths}
        order = list(paths)
        for rep in range(repeats+1):
            rng.shuffle(order)
            for key in order:
                got, elapsed = timed(paths[key])
                np.testing.assert_array_equal(got,table[ids])
                if rep:
                    times[key].append(elapsed)
        runs[n] = {key:stats(vals) for key,vals in times.items()}
    test = np.setdiff1d(np.arange(16),train)
    return dict(train_keys=train.tolist(),test_keys=test.tolist(),teacher_test_correct=int(
                (table[test]==target[test]).sum()),luti4_test_correct=int(
                (rule.labels_from_features(x[test])==target[test]).sum()), table=table.tolist(),
                setup_ms=setup, query_ms=runs)


def main():
    import scipy
    import sklearn
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--million", action="store_true", help="also scan 512 MB per single query")
    p.add_argument("--repeats", type=int, default=21)
    args = p.parse_args()
    if args.repeats < 1:
        p.error("repeats must be positive")
    def sysctl(key):
        return subprocess.check_output(["sysctl","-n",key],text=True).strip()
    meta = {k:sysctl(k) for k in ("machdep.cpu.brand_string","hw.memsize","hw.perflevel0.physicalcpu",
                                   "hw.perflevel1.physicalcpu","hw.perflevel0.l2cachesize",
                                   "hw.optional.arm.FEAT_SME2","hw.optional.arm.SME_BI32I32",
                                   "hw.optional.arm.sme_max_svl_b")}
    sizes = [4096,32768] + ([1_000_000] if args.million else [])
    output = dict(hardware=meta, macos=platform.mac_ver()[0], python=platform.python_version(),
                  numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                  compiler=subprocess.check_output(["xcrun","clang++","--version"],text=True).splitlines()[0],
                  repeats=args.repeats,warmups=1,random_seed=81,
                  scans=[sweep(n,args.repeats,81) for n in sizes],
                  digits=[digits(seed,args.repeats,seed==23) for seed in (23,47,83)],
                  rules=rules(args.repeats,81))
    print(json.dumps(output,indent=2,allow_nan=False))


if __name__ == "__main__":
    main()
