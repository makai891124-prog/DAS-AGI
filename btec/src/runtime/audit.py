"""Gate-1 machine-code audit: disassemble the runtime objects and count floating-point instructions.

``python src/runtime/audit.py [build/kernels.o ...]`` prints JSON.  The hot inference kernels must contain
zero ``fadd/fmul/fmla/fcvt`` and, stricter, zero instructions of any FP/SIMD-float class anywhere in the
kernel object (mnemonics are classified without Apple's ``.4s``-style arrangement suffix).  Conditional
branches are listed per function so reviewers can check that they depend only on program sizes / row counts.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOT = ("single_scores", "single_predict", "transpose64", "net_block", "net_block_counts")
REQUIRED = ("fadd", "fmul", "fmla", "fcvt")
# Any AArch64 scalar/SIMD floating-point data-processing or conversion mnemonic.
FP = re.compile(r"^(f(abd|abs|acge|acgt|add|addp|cadd|ccmp|ccmpe|cmeq|cmge|cmgt|cmle|cmlt|cmp|cmpe|csel|cvt\w*|div|"
                r"jcvtzs|madd|max\w*|min\w*|mla\w*|mls\w*|mov|msub|mul\w*|neg|nmadd|nmsub|nmul|recp\w*|rint\w*|"
                r"rsqrt\w*|sqrt|sub|dot|mopa|mops)|[su]cvtf|bf(cvt\w*|dot|mlal\w*|mmla))$")
BRANCH = re.compile(r"^(b\.\w+|cbz|cbnz|tbz|tbnz)$")
SHADER_FP = re.compile(r"\b(float\d?|half\d?|bfloat\d?|double|fma|fract|sqrt|exp|log|sin|cos)\b")


def objdump() -> list[str]:
    for cand in (["xcrun", "llvm-objdump"], ["llvm-objdump"], ["objdump"]):
        if shutil.which(cand[0]):
            try:
                subprocess.run(cand + ["--version"], check=True, capture_output=True)
                return cand
            except (subprocess.CalledProcessError, OSError):
                continue
    raise RuntimeError("llvm-objdump not found")


def disassemble(obj: Path) -> dict[str, list[str]]:
    out = subprocess.run(objdump() + ["-d", "--no-show-raw-insn", str(obj)], check=True, capture_output=True,
                         text=True).stdout
    funcs, cur = {}, None
    for line in out.splitlines():
        m = re.match(r"^[0-9a-f]+ <(.+)>:$", line)
        if m:
            cur = m.group(1)
            funcs[cur] = []
        elif cur and re.match(r"^\s+[0-9a-f]+:\s", line):
            funcs[cur].append(line.split(":", 1)[1].strip())
    return funcs


def demangle(names):
    try:
        out = subprocess.run(["xcrun", "c++filt"], input="\n".join(names), capture_output=True, text=True,
                             check=True).stdout.splitlines()
        return dict(zip(names, out))
    except (OSError, subprocess.CalledProcessError):
        return {n: n for n in names}


def audit_object(obj: Path) -> dict:
    funcs = disassemble(obj)
    names = demangle(list(funcs))
    report = {}
    for raw, insns in funcs.items():
        if not insns:
            continue
        raw_mnem = [i.split()[0] for i in insns]
        # Apple llvm-objdump prints the vector arrangement as a mnemonic suffix ("fadd.4s", "bsl.16b");
        # classify on the base mnemonic.  Conditional branches keep their "b.cond" form.
        mnem = [m if BRANCH.match(m) else m.split(".", 1)[0] for m in raw_mnem]
        fp = sorted(r for r, m in zip(raw_mnem, mnem) if FP.match(m))
        report[names[raw]] = {
            "instructions": len(insns),
            "required_fp": {r: sum(m.startswith(r) for m in mnem) for r in REQUIRED},
            "any_fp": len(fp),
            "fp_mnemonics": sorted(set(fp)),
            "cond_branches": sum(bool(BRANCH.match(m)) for m in mnem),
            "bsl_bit_bif": sum(m in ("bsl", "bit", "bif") for m in mnem),
            "eor3": sum(m == "eor3" for m in mnem),
            "tbl": sum(m in ("tbl", "tbx") for m in mnem),
            "cnt": sum(m == "cnt" for m in mnem),
            "hot": any(h + "(" in names[raw] for h in HOT),
        }
    return report


def audit(objs=None, shader=True) -> dict:
    objs = [Path(o) for o in (objs or [ROOT / "build" / "kernels.o"])]
    result = {"tool": " ".join(objdump()), "objects": {}}
    hot_required = hot_any = obj_any = 0
    for o in objs:
        rep = audit_object(o)
        result["objects"][o.name] = rep
        for f in rep.values():
            obj_any += f["any_fp"]
            if f["hot"]:
                hot_required += sum(f["required_fp"].values())
                hot_any += f["any_fp"]
    result["hot_functions"] = sorted({n for r in result["objects"].values() for n, f in r.items() if f["hot"]})
    result["hot_required_fp_total"] = hot_required
    result["hot_any_fp_total"] = hot_any
    # Stricter than the named hot set: objdump may label a function by an aliasing local symbol (ltmp0),
    # so every function in the kernel object must be FP-free as well.
    result["object_any_fp_total"] = obj_any
    if shader:
        src = (ROOT / "src" / "runtime" / "metal.mm").read_text()
        body = src.split('R"MSL(', 1)[1].split(')MSL"', 1)[0]
        result["metal_shader_fp_tokens"] = sorted(set(SHADER_FP.findall(body)))
    result["gate1_pass"] = (hot_required == 0 and hot_any == 0 and obj_any == 0
                            and not result.get("metal_shader_fp_tokens"))
    return result


if __name__ == "__main__":
    print(json.dumps(audit(sys.argv[1:] or None), indent=1))
