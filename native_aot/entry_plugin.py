"""Compile each CLI's original top-level guard body once, in its own module."""

import re
from pathlib import Path

from nuitka.plugins.PluginBase import NuitkaPluginBase

from aot_inventory import COMMANDS, MODULES


ROOT = Path(__file__).resolve().parents[1]
GUARD = re.compile(r"""^if __name__ == (['"])__main__\1:$""", re.MULTILINE)


class EntryPlugin(NuitkaPluginBase):
    plugin_name = "project-aot-entries"

    def onModuleEncounter(self, using_module_name, module_name, module_filename, module_kind):
        if str(module_name) in {"das_agi", "hyperworld"}:
            return True, "Allow only the named package initializer, not its descendants"
        if str(module_name) not in MODULES | {"__main__", "aot_inventory"}:
            return False, "Outside the project AOT inventory"

    def onModuleSourceCode(self, module_name, source_filename, source_code):
        name = str(module_name)
        if name in MODULES:
            path = ROOT.joinpath(*name.split("."))
            expected = path / "__init__.py" if name in ("das_agi", "hyperworld") else path.with_suffix(".py")
            if Path(source_filename).resolve() != expected:
                raise ValueError(f"Unexpected source for {name}")
        if name not in COMMANDS:
            return source_code
        # A regular import does not enter the guard. Keeping the body at module
        # scope also preserves scripts that assign globals or have no main().
        code, count = GUARD.subn(
            """if __name__ == "__main__" or getattr(__import__("sys"), "_das_aot_entry", None) == __name__:""",
            source_code,
        )
        if count != 1:
            raise ValueError(f"Expected exactly one top-level __main__ guard in {name}")
        return code
