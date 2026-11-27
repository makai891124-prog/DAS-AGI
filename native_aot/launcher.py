import importlib
import importlib.util
import json
import sys
from pathlib import Path

from aot_inventory import COMMANDS, MODULES


def probe():
    # No eager import of optional research, model or autonomous modules.
    for name in ("das_agi.local_validate", "das_agi.order_audit"):
        importlib.import_module(name)
    loaded = sorted(MODULES.intersection(sys.modules))
    for name in loaded:
        if not hasattr(sys.modules[name], "__compiled__"):
            raise SystemExit(f"Python source fallback: {name}")
    from das_agi.order_audit import evaluate_length
    print(json.dumps({"compiled_loaded": loaded, "function_type": type(evaluate_length).__name__}))


def main(args):
    if args == ["--probe"]:
        return probe()
    if args == ["--list"]:
        print("\n".join(sorted(COMMANDS)))
        return
    if args[:1] == ["-m"] and len(args) >= 2:
        name, rest = args[1], args[2:]
    elif args and args[0].endswith(".py") and args[0][:-3] in COMMANDS:
        name, rest = args[0][:-3], args[1:]
    else:
        raise SystemExit("usage: das-aot {-m qualified.module | script.py} [args...] | --list | --probe")
    if name not in COMMANDS:
        raise SystemExit("entry point not in native_aot allowlist")
    spec = importlib.util.find_spec(name)
    if spec is None or getattr(spec.loader, "__name__", "") != "nuitka_module_loader":
        raise SystemExit(f"No compiled entry point for {name}")
    path = Path(__file__).resolve().parents[1].joinpath(*name.split(".")).with_suffix(".py")
    sys.argv[:] = [str(path), *rest]
    sys._das_aot_entry = name
    importlib.import_module(name)


if __name__ == "__main__":
    main(sys.argv[1:])
