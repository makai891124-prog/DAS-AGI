"""BTEC MCP server (stdio, JSON-RPC 2.0, newline-delimited; no third-party dependency).

Tools:
  btec_pack_bitstream(dataset, schema, shm_slot, split="train", file=None)
  btec_synthesize_circuit(shm_slot, layers, gates_per_layer, epochs, ...)
  btec_execute_benchmark(btec_path, test_shm_slot, backend="all", ...)
  btec_decompile_symbolic_rules(btec_path, top_k=10, val_shm_slot=None, test_shm_slot=None)

Run:  python src/mcp_server.py      (logs go to stderr; stdout carries protocol messages only)
"""
from __future__ import annotations

import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
sys.path.insert(0, str(SRC))

from packer import datasets, shm  # noqa: E402
from synth import btecfmt  # noqa: E402

RUNS = Path(os.environ.get("BTEC_RUNS", ROOT / "runs"))
PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER = {"name": "btec", "version": "0.2.0"}
_NAME = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")


def log(*parts):
    print("[btec-mcp]", *parts, file=sys.stderr, flush=True)


def _schema(props: dict, required: list[str]) -> dict:
    return {"type": "object", "properties": props, "required": required, "additionalProperties": False}


TOOLS = [
    {
        "name": "btec_pack_bitstream",
        "description": "Deterministically encode a pinned scientific dataset split into fixed-width bit cells "
                       "(no tokenizer) and write them to a page-aligned POSIX shared-memory slab /<shm_slot>.",
        "inputSchema": _schema({
            "dataset": {"type": "string", "enum": sorted({d for d, _ in datasets.SCHEMAS.values()})},
            "schema": {"type": "string", "enum": sorted(datasets.SCHEMAS)},
            "shm_slot": {"type": "string", "pattern": "^[A-Za-z0-9_.-]{1,30}$"},
            "split": {"type": "string", "enum": ["train", "val", "test"], "default": "train"},
            "file": {"type": "string", "description": "optional .bits file to write as well"},
        }, ["dataset", "schema", "shm_slot"]),
    },
    {
        "name": "btec_synthesize_circuit",
        "description": "Train a DiffLogic relaxation (16 two-input gates, softmax) on a packed slab, select on "
                       "validation, collapse with argmax and export a fixed 64-bit-frame .btec microcode file.",
        "inputSchema": _schema({
            "shm_slot": {"type": "string"},
            "layers": {"type": "integer", "minimum": 1, "maximum": 8},
            "gates_per_layer": {"type": "integer", "minimum": 16, "maximum": 65536},
            "epochs": {"type": "integer", "minimum": 1, "maximum": 500},
            "val_shm_slot": {"type": "string", "description": "default: seeded 10% carve-out of shm_slot"},
            "name": {"type": "string", "pattern": "^[A-Za-z0-9_.-]{1,64}$"},
            "conv": {"type": "array", "description": "optional conv-tree front end for plane schemas, e.g. "
                     "[{\"kernels\":32,\"depth\":3,\"field\":8}]", "items": {"type": "object"}},
            "pool": {"type": "object", "description": "OR-pool {window, stride} (conv models only)"},
            "batch": {"type": "integer", "default": 256},
            "lr": {"type": "number", "default": 0.01},
            "seed": {"type": "integer", "default": 0},
            "extra": {"type": "object", "description": "extra BTECNet cfg keys (tau, gumbel, aug_shift, residual_z)"},
        }, ["shm_slot", "layers", "gates_per_layer", "epochs"]),
    },
    {
        "name": "btec_execute_benchmark",
        "description": "Run a .btec model on a slab with the float-free C++20/NEON runtime (and Metal), "
                       "reporting accuracy, macro-F1, backend agreement, single-sample latency and throughput.",
        "inputSchema": _schema({
            "btec_path": {"type": "string"},
            "test_shm_slot": {"type": "string", "description": "shm slot name or .bits file path"},
            "backend": {"type": "string", "enum": ["single", "single-mt", "batch", "metal", "all"],
                        "default": "all"},
            "threads": {"type": "integer", "default": 0},
            "min_rows": {"type": "integer", "default": 1000000},
            "latency_calls": {"type": "integer", "default": 200000},
            "verify_reference": {"type": "boolean", "default": True},
        }, ["btec_path", "test_shm_slot"]),
    },
    {
        "name": "btec_decompile_symbolic_rules",
        "description": "Decompile a .btec circuit into minimised DNF/CNF rules (IUPAC DNA motifs or physics "
                       "feature intervals) ranked on validation and confirmed on test (support, lift, Fisher p).",
        "inputSchema": _schema({
            "btec_path": {"type": "string"},
            "top_k": {"type": "integer", "minimum": 1, "maximum": 200, "default": 10},
            "val_shm_slot": {"type": "string"},
            "test_shm_slot": {"type": "string"},
        }, ["btec_path"]),
    },
]


# ------------------------------------------------------------------------------ tools --------
def _model_path(path: str) -> Path:
    p = Path(path)
    if not p.is_absolute() and not p.exists():
        p = RUNS / p
    if not p.exists():
        raise FileNotFoundError(f"model {path} not found")
    return p


@contextlib.contextmanager
def _slab(source: str):
    s = shm.Slab(source)
    try:
        yield s
    finally:
        s.close()


def _copy(source: str):
    with _slab(source) as s:
        return s.cells.copy(), s.labels.copy(), s.schema, s.n_classes, s.cell_bits, dict(s.meta)


def pack_bitstream(dataset, schema, shm_slot, split="train", file=None):
    return datasets.pack(dataset, schema, slot=shm_slot, split=split, path=file)


def synthesize_circuit(shm_slot, layers, gates_per_layer, epochs, val_shm_slot=None, name=None, conv=None,
                       pool=None, batch=256, lr=0.01, seed=0, extra=None):
    import torch
    from synth.train import accuracy, train
    cells, y, schema, k, cell_bits, meta = _copy(shm_slot)
    if val_shm_slot:
        vc, vy, vschema, *_ = _copy(val_shm_slot)
        if vschema != schema:
            raise ValueError(f"val slab schema {vschema} != {schema}")
        tc, ty = cells, y
    else:
        perm = np.random.default_rng(seed).permutation(len(y))
        n_val = max(1, len(y) // 10)
        vc, vy, tc, ty = cells[perm[:n_val]], y[perm[:n_val]], cells[perm[n_val:]], y[perm[n_val:]]
    width = int(gates_per_layer) // k * k
    if width < k:
        raise ValueError("gates_per_layer must be >= number of classes")
    cfg = {"classes": int(k), "fc": [int(gates_per_layer)] * (int(layers) - 1) + [width], "seed": int(seed),
           **(extra or {})}
    planes = int(meta.get("planes", 0))
    if conv:
        if not planes:
            raise ValueError("conv front end needs a plane schema (e.g. dna2b512)")
        cfg.update(planes=planes, conv=list(conv), pool=dict(pool or {"window": 16, "stride": 8}))
    else:
        cfg.update(planes=0, scalar_inputs=int(cell_bits))
    name = name or f"{schema}_{int(time.time())}"
    if not _NAME.match(name):
        raise ValueError("bad model name")
    t0 = time.time()
    model, hist = train(cfg, tc, ty, vc, vy, epochs=int(epochs), batch=int(batch), lr=float(lr), seed=int(seed),
                        log=lambda m: log(m))
    prog = model.to_program(schema, int(cell_bits))
    RUNS.mkdir(parents=True, exist_ok=True)
    path = RUNS / f"{name}.btec"
    size = prog.save(path)
    torch.save({"cfg": cfg, "state": model.state_dict(), "history": hist}, RUNS / f"{name}.pt")
    best = max(hist, key=lambda r: r["val_hard_acc"])
    ref_val = accuracy(btecfmt.scores(prog, vc), vy)
    return {"btec_path": str(path), "bytes": size, "frames": prog.n_frames, "cfg": cfg,
            "best_epoch": best["epoch"], "val_hard_acc": best["val_hard_acc"],
            "val_acc_reference_evaluator": ref_val, "train_seconds": round(time.time() - t0, 1),
            "gates": model.gate_histogram()}


def _binary() -> Path:
    exe = ROOT / "build" / "btec_run"
    if not exe.exists():
        subprocess.run(["make", "-s", "-C", str(ROOT)], check=True, stdout=sys.stderr, stderr=sys.stderr)
    return exe


def macro_f1(y, p, k):
    f1 = []
    for c in range(k):
        tp = int(((p == c) & (y == c)).sum())
        fp = int(((p == c) & (y != c)).sum())
        fn = int(((p != c) & (y == c)).sum())
        f1.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return float(np.mean(f1))


def execute_benchmark(btec_path, test_shm_slot, backend="all", threads=0, min_rows=1000000,
                      latency_calls=200000, verify_reference=True):
    model = _model_path(btec_path)
    with tempfile.TemporaryDirectory() as tmp:
        preds_file = Path(tmp) / "preds.u8"
        cmd = [str(_binary()), str(model), str(test_shm_slot), "--backend", backend, "--threads", str(int(threads)),
               "--min-rows", str(int(min_rows)), "--latency-calls", str(int(latency_calls)),
               "--preds", str(preds_file)]
        run = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        if run.returncode:
            raise RuntimeError(f"btec_run failed ({run.returncode}): {run.stderr.strip()}")
        lines = [json.loads(x) for x in run.stdout.splitlines() if x.strip()]
        preds = np.fromfile(preds_file, np.uint8)
    with _slab(test_shm_slot) as s:
        y, k = s.labels.copy(), s.n_classes
        cells = s.cells.copy() if verify_reference else None
    out = {"header": lines[0], "latency": [x for x in lines if "latency" in x],
           "backends": [x for x in lines if "backend" in x]}
    for lat in out["latency"]:
        lat["us_per_call"] = lat["ps_per_call"] / 1e6
    for b in out["backends"]:
        if "accuracy_ppm" in b:
            b["accuracy"] = b["accuracy_ppm"] / 1e6
    out["accuracy"] = float((preds == y).mean())
    out["macro_f1"] = macro_f1(y, preds, k)
    out["all_backends_agree"] = all(b.get("matches_first", False) for b in out["backends"] if "error" not in b)
    if verify_reference:
        ref = btecfmt.predict(btecfmt.load(model), cells)
        out["matches_python_reference"] = bool(np.array_equal(ref, preds))
    return out


def decompile_symbolic_rules(btec_path, top_k=10, val_shm_slot=None, test_shm_slot=None):
    from synth import decompile
    prog = btecfmt.load(_model_path(btec_path))
    meta, val, test = {}, None, None
    for key, source in (("val", val_shm_slot), ("test", test_shm_slot)):
        if source:
            cells, y, schema, _, _, m = _copy(source)
            if schema != prog.schema:
                raise ValueError(f"{key} slab schema {schema} != model schema {prog.schema}")
            meta = meta or m
            if key == "val":
                val = (cells, y)
            else:
                test = (cells, y)
    if not meta and prog.schema == "jet16x16t256":
        meta = {"features": datasets.JET_FEATURES, "levels": 16, "classes": datasets.JET_CLASSES,
                "thresholds": datasets.jet_thresholds().tolist()}
    if val is None and test is not None:
        val = test  # ranking falls back to the only split given; reported as such
    res = decompile.decompile(prog, meta=meta, schema=prog.schema, val=val, test=test, top_k=int(top_k))
    if val is test and test is not None:
        res["ranking_split"] = "test (no val slab given)"
    return res


HANDLERS = {
    "btec_pack_bitstream": pack_bitstream,
    "btec_synthesize_circuit": synthesize_circuit,
    "btec_execute_benchmark": execute_benchmark,
    "btec_decompile_symbolic_rules": decompile_symbolic_rules,
}


# ------------------------------------------------------------------------------ protocol -----
def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    return x


def handle(msg: dict):
    method, mid = msg.get("method"), msg.get("id")
    if mid is None:  # notification
        return None
    if method == "initialize":
        asked = (msg.get("params") or {}).get("protocolVersion")
        version = asked if asked in PROTOCOLS else PROTOCOLS[0]
        return {"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": version, "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": SERVER,
            "instructions": "Pack -> synthesize -> execute -> decompile. Datasets are fetched from pinned, "
                            "SHA-256-verified sources on first use."}}
    if method == "ping":
        return {"jsonrpc": "2.0", "id": mid, "result": {}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        params = msg.get("params") or {}
        name, args = params.get("name"), params.get("arguments") or {}
        if name not in HANDLERS:
            return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": f"unknown tool {name}"}}
        try:
            with contextlib.redirect_stdout(sys.stderr):  # keep stdout clean for JSON-RPC
                data = _jsonable(HANDLERS[name](**args))
            return {"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": json.dumps(data, ensure_ascii=False)}],
                "structuredContent": data, "isError": False}}
        except Exception as exc:  # tool errors are reported in-band per MCP
            log(traceback.format_exc())
            return {"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": f"{type(exc).__name__}: {exc}"}], "isError": True}}
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"method not found: {method}"}}


def serve(stdin=sys.stdin, stdout=sys.stdout):
    log("ready", SERVER)
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            reply = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
        else:
            if isinstance(msg, list):
                reply = [r for r in map(handle, msg) if r is not None] or None
            else:
                reply = handle(msg)
        if reply is not None:
            stdout.write(json.dumps(reply, ensure_ascii=False) + "\n")
            stdout.flush()


if __name__ == "__main__":
    serve()
