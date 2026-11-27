"""Drive src/mcp_server.py with the official MCP Python SDK client (pip install mcp) over stdio.

    <venv-with-mcp>/bin/python experiments/mcp_client_check.py --model runs/MODEL.btec \
        [--server-python python3] [--synth-epochs 1]      # -> results/mcp_client_check.json

The server runs under ``--server-python`` (needs numpy/torch); this client only needs ``mcp``.
All four tools are called end to end on DNA: pack (train/val/test slots), synthesize a small
circuit, benchmark the given model, decompile its rules.  Slots are released afterwards.
"""
import argparse
import asyncio
import importlib.metadata
import json
import shutil
import time
from multiprocessing import shared_memory
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]
SLOTS = {"train": "btec_mcpc_train", "val": "btec_mcpc_val", "test": "btec_mcpc_test"}


def release(slot) -> bool:
    try:
        seg = shared_memory.SharedMemory(name=slot)
    except FileNotFoundError:
        return False
    seg.close()
    seg.unlink()
    return True


def brief(x, depth=0):
    """Keep the transcript readable: truncate long lists/strings."""
    if isinstance(x, dict):
        return {k: brief(v, depth + 1) for k, v in x.items()}
    if isinstance(x, list):
        return [brief(v, depth + 1) for v in x[:5]] + ([f"... {len(x) - 5} more"] if len(x) > 5 else [])
    if isinstance(x, str):
        x = x.replace(str(ROOT) + "/", "")  # no machine-specific absolute paths in the published transcript
        return x[:400] + "..." if len(x) > 400 else x
    return x


async def call(session, log, name, args):
    t0 = time.time()
    res = await session.call_tool(name, args)
    data = res.structured_content if res.structured_content is not None else res.content[0].text
    log.append({"tool": name, "arguments": brief(args), "isError": res.is_error, "seconds": round(time.time() - t0, 2),
                "result": brief(data)})
    if res.is_error:
        raise RuntimeError(f"{name}: {res.content[0].text}")
    return data


async def main(a):
    params = StdioServerParameters(command=a.server_python, args=[str(ROOT / "src" / "mcp_server.py")], cwd=str(ROOT))
    out = {"client": f"mcp (official Python SDK) {importlib.metadata.version('mcp')}", "calls": []}
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            init = await session.initialize()
            out["negotiated_protocol"] = init.protocol_version
            out["server_info"] = init.server_info.model_dump()
            tools = (await session.list_tools()).tools
            out["tools"] = [{"name": t.name, "required": t.input_schema.get("required")} for t in tools]
            try:
                for split, slot in SLOTS.items():
                    await call(session, out["calls"], "btec_pack_bitstream",
                               {"dataset": "human_nontata_promoters", "schema": "dna2b512", "shm_slot": slot, "split": split})
                syn = await call(session, out["calls"], "btec_synthesize_circuit",
                                 {"shm_slot": SLOTS["train"], "val_shm_slot": SLOTS["val"], "layers": 2,
                                  "gates_per_layer": 1000, "epochs": a.synth_epochs, "name": "mcp_client_check",
                                  "batch": 256})
                for model in (syn["btec_path"], a.model):
                    await call(session, out["calls"], "btec_execute_benchmark",
                               {"btec_path": model, "test_shm_slot": SLOTS["test"], "backend": "all",
                                "min_rows": 300000, "latency_calls": 300000})
                await call(session, out["calls"], "btec_decompile_symbolic_rules",
                           {"btec_path": a.model, "top_k": 5, "val_shm_slot": SLOTS["val"],
                            "test_shm_slot": SLOTS["test"]})
                try:
                    await session.call_tool("btec_no_such_tool", {})
                    out["unknown_tool"] = "accepted (unexpected)"
                except Exception as exc:  # the server answers JSON-RPC -32602
                    out["unknown_tool"] = f"{type(exc).__name__}: {exc}"
            finally:
                out["released_slots"] = {s: release(s) for s in SLOTS.values()}
    for ext in (".btec", ".pt"):
        (ROOT / "runs" / f"mcp_client_check{ext}").unlink(missing_ok=True)
    dst = ROOT / "results" / "mcp_client_check.json"
    dst.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({"tools": [t["name"] for t in out["tools"]], "calls": [(c["tool"], c["isError"], c["seconds"])
                      for c in out["calls"]], "unknown_tool": out["unknown_tool"]}, indent=1))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--server-python", default=shutil.which("python3"))
    p.add_argument("--synth-epochs", type=int, default=1)
    asyncio.run(main(p.parse_args()))
