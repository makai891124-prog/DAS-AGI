"""Build and check one accelerated executable. Never import project modules here."""

import argparse
import os
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

from aot_inventory import COMMANDS, MODULES
from profile_env import BINARY, OUT, PROFILE, ROOT, WORK, environment


def verify_report(report):
    # Nuitka 2.8 spells its UTF-8 declaration "utf8"; Expat otherwise
    # rejects non-ASCII source paths despite the underlying bytes being UTF-8.
    root = ET.parse(report, parser=ET.XMLParser(encoding="UTF-8")).getroot()
    if root.get("mode") != "accelerated" or root.get("completion") != "yes":
        raise ValueError("Missing complete accelerated build")
    nodes = root.findall("module")
    actual = {node.attrib["name"]: node.attrib["kind"] for node in nodes}
    expected = MODULES | {"__main__", "aot_inventory"}
    if actual.keys() != expected:
        raise ValueError(f"Bad report: missing={sorted(expected - actual.keys())}, "
                         f"extra={sorted(actual.keys() - expected)}")
    others = {name: kind for name, kind in actual.items()
              if kind not in {"CompiledPythonPackage", "CompiledPythonModule", "PythonMainModule"}}
    if others:
        raise ValueError(f"Non-native modules: {others}")
    return len(actual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, choices=(1, 2, 3), default=2)
    args = parser.parse_args()
    env = environment(WORK)
    env["PYTHONPATH"] = os.pathsep.join(map(str, (PROFILE, ROOT)))
    OUT.mkdir(exist_ok=True)
    report = OUT / "report.xml"
    command = [
        sys.executable, "-B", "-m", "nuitka", "--mode=accelerated", "--nofollow-imports",
        "--file-reference-choice=original", "--static-libpython=no", "--lto=no",
        "--no-deployment-flag=self-execution",  # -m is this launcher's CLI, not CPython's.
        f"--jobs={args.jobs}", "--disable-cache=all", "--remove-output",
        f"--user-plugin={PROFILE / 'entry_plugin.py'}", f"--output-dir={OUT}",
        f"--output-filename={BINARY.name}", f"--report={report}",
        *("--include-module=" + name for name in sorted(
            (MODULES - {"das_agi", "hyperworld"}) | {"aot_inventory"})),
        str(PROFILE / "launcher.py"),
    ]
    start = time.perf_counter()
    subprocess.run(command, cwd=OUT, env=env, stdin=subprocess.DEVNULL, check=True)
    count = verify_report(report)
    print(f"{count} compiled units = {len(MODULES)} first-party + 2 profile; "
          f"{len(COMMANDS)} entries; {BINARY.stat().st_size} bytes; {time.perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
