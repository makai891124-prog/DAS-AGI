"""Verify build evidence and compare three offline, fresh-process CLI workloads."""

import json
import re
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from aot_inventory import COMMANDS
from build import verify_report
from profile_env import BINARY, OUT, ROOT, WORK, environment


CASES = {
    "local_validate": ["-m", "das_agi.local_validate"],
    "order_audit": ["-m", "das_agi.order_audit"],
    "help": ["run_local_agi.py", "--help"],
}
RESULTS = WORK / "validation"


def run(command, good=True, warm_python_cache=False):
    with tempfile.TemporaryDirectory(dir=WORK, prefix="cli-") as directory:
        cwd = Path(directory)
        env = environment(cwd)
        env["PYTHONPATH"] = str(ROOT)
        # Keep normal .pyc startup benefits for the baseline without writing
        # beside sources; measurement pairs all read the same warm cache.
        env["PYTHONPYCACHEPREFIX"] = str(WORK / "pycache")
        if warm_python_cache:
            del env["PYTHONDONTWRITEBYTECODE"]
        start = time.perf_counter_ns()
        proc = subprocess.run(command, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=120)
        elapsed = (time.perf_counter_ns() - start) / 1e6
    if good != (proc.returncode == 0):
        raise RuntimeError(f"Unexpected exit {proc.returncode}\n"
                           + (proc.stdout + proc.stderr).decode(errors="replace")[-1800:])
    return elapsed, proc.stdout, proc.stderr


def check_output(case, text):
    if case == "local_validate":
        if (text.count("[PASS]") != 32 or "[FAIL]" in text
                or "LOCAL AGI VALIDATE: 32/32 passed (100.0%) — Grade S" not in text):
            raise ValueError("Offline validation did not pass all 32 checks")
    elif case == "order_audit":
        rows = json.loads(text)["rows"]
        got = [(r["length"], r["words"], r["clifford_correct"],
                r["xor_best_correct"], r["xor_quotient_correct"]) for r in rows]
        want = [(n, 2**n, 2**n, best, 2**n)
                for n, best in zip((0, 1, 2, 4, 8, 12), (1, 2, 3, 10, 136, 2080))]
        if got != want:
            raise ValueError(f"Unexpected Q8 rows: {got}")
    elif not re.search(r"usage: run_local_agi\.py\b", text) or "--interactive" not in text:
        raise ValueError("Missing original argparse help")


def main():
    environment(WORK)
    print(f"report: {verify_report(OUT / 'report.xml')} compiled units")
    listed = run([BINARY, "--list"])[1].decode().splitlines()
    if listed != sorted(COMMANDS):
        raise ValueError("CLI allowlist mismatch")
    run([BINARY, "-m", "pathlib"], good=False)
    proof = json.loads(run([BINARY, "--probe"])[1])
    if (proof["function_type"] != "compiled_function"
            or not {"das_agi.order_audit", "das_agi.local_validate", "das_agi.core"}
            .issubset(proof["compiled_loaded"])):
        raise ValueError(f"Native probe failed: {proof}")
    print("probe:", proof)
    RESULTS.mkdir(exist_ok=True)
    timings = {}
    for case, args in CASES.items():
        python_args = [str(ROOT / args[0]), *args[1:]] if case == "help" else args
        commands = {"python": [sys.executable, *python_args], "aot": [BINARY, *args]}
        samples = {kind: [] for kind in commands}
        reference = None
        for i in range(9):  # First pair warms the OS cache; alternate the next eight.
            for kind in (("python", "aot") if i % 2 == 0 else ("aot", "python")):
                ms, stdout, stderr = run(commands[kind], warm_python_cache=(i == 0 and kind == "python"))
                if i == 0:
                    (RESULTS / f"{case}.{kind}.out").write_bytes(stdout)
                check_output(case, stdout.decode("utf-8"))
                if reference is None:
                    reference = (stdout, stderr)
                elif (stdout, stderr) != reference:
                    raise ValueError(f"{case}: output differs ({kind}, pair {i})")
                if i:
                    samples[kind].append(ms)
        timings[case] = samples
        med = {k: statistics.median(v) for k, v in samples.items()}
        print(f"{case}: Python {med['python']:.3f} ms; AOT {med['aot']:.3f} ms; "
              f"ratio {med['python']/med['aot']:.3f}x")
    (RESULTS / "samples-ms.json").write_text(json.dumps(timings, indent=2) + "\n")


if __name__ == "__main__":
    main()
