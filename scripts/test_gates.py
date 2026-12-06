"""Which gated test groups a change needs on a pull request (`scripts/test_gates.json`).

Some test modules are heavy corpora: a benchmark, a property suite, the capability record. On a pull request they run only
when the change can affect them; the nightly workflow runs every one (`MINERVA_TEST_TIER=extended`), so nothing is
ever unchecked for more than a day. The root `conftest.py` deselects a gated module unless its gate is named in
`MINERVA_TEST_GATES` (comma separated) or the tier is `extended`.

A gate is triggered by a changed file when the file is

* one of the gate's test modules, or matches one of its `paths` (regular expressions: reports, stored results);
* a source file the gate's `roots` import, directly or through other modules of this repository (a static scan of
  the syntax tree: `closure`);
* a source file of the engine or the handbook that no gate imports (`ops.py`, `service.py`: the registry every
  operation goes through): it could change any of them, so it triggers every gate; or
* a shared file (`SHARED`: lockfiles, the root conftest, this file and its table, the CI workflow, a test helper).

Everything is a function of the changed paths and of the repository tree: `python3 scripts/test_gates.py` reads the
changed paths from standard input (one per line) and prints the gate names, comma separated (`--all`: every gate).
Python standard library only, so the `changes` job runs it without installing anything.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from functools import cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "scripts" / "test_gates.json"
# Importable top-level packages of this repository and where their sources live.
SOURCES = {
    "minerva_engine": ROOT / "packages" / "engine" / "src",
    "minerva_knowledge": ROOT / "packages" / "knowledge" / "src",
}
# A change here can alter any gated test (a file read by name is also data: `data/` of the handbook is a source dir).
SHARED = re.compile(
    r"^(uv\.lock|pyproject\.toml|conftest\.py|scripts/test_gates\.(py|json)|\.github/workflows/ci\.yml"
    r"|packages/[^/]+/tests/(conftest|helpers?|bench/.*)\.py|packages/[^/]+/pyproject\.toml)$"
)


@cache
def table() -> dict[str, dict[str, Any]]:
    data = json.loads(TABLE.read_text(encoding="utf-8"))
    gates: dict[str, dict[str, Any]] = data["gates"]
    return gates


def module_file(dotted: str) -> Path | None:
    """The source file of a dotted module (a package gives its `__init__.py`), or None if it is not ours."""
    top, _, rest = dotted.partition(".")
    base = SOURCES.get(top)
    if base is None:
        return None
    path = base / top / Path(*rest.split(".")) if rest else base / top
    if path.with_suffix(".py").is_file():
        return path.with_suffix(".py")
    if (path / "__init__.py").is_file():
        return path / "__init__.py"
    return None


def _imports(path: Path, package: str) -> set[str]:
    """Dotted names a file imports, anywhere in it (function bodies too), relative imports resolved."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                base_parts = parts[: len(parts) - (node.level - 1)]
                base = ".".join(base_parts + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            names.add(base)
            names.update(f"{base}.{alias.name}" for alias in node.names)
    return names


def closure(roots: list[str]) -> set[Path]:
    """The source files a gate depends on: its roots, and the *areas* (subpackages) they import, transitively.

    The engine's top-level modules (`ops.py`, `service.py`, `verify.py`, ...) and the packages' `__init__.py` are the
    shared core: every area uses them and they import every area back, so following them would make every gate
    depend on everything. They are not followed and not part of any closure (except a root named explicitly, which is
    included but not followed); a change to one triggers every gate (`triggered`). A root package brings its whole
    directory; an area is followed through every import in its files, function bodies included.
    """
    seen: set[Path] = set()
    todo = list(roots)
    explicit = set(roots)
    while todo:
        dotted = todo.pop()
        path = module_file(dotted)
        if path is None or path in seen:
            continue
        top = dotted.split(".")[0]
        area = path.parent != SOURCES[top] / top
        if not area and dotted not in explicit:
            continue  # the shared core
        seen.add(path)
        if not area:
            continue  # an explicit top-level root: included, not followed
        if path.name == "__init__.py":
            package = dotted
            todo.extend(
                f"{dotted}.{p.stem}" for p in path.parent.glob("*.py") if p.name != "__init__.py"
            )
            todo.extend(
                f"{dotted}.{p.name}"
                for p in path.parent.iterdir()
                if p.is_dir() and p.name != "__pycache__"
            )
        else:
            package = dotted.rpartition(".")[0]
        parts = dotted.split(".")
        todo.extend(
            ".".join(parts[:i]) for i in range(2, len(parts))
        )  # the packages above, in the same area
        todo.extend(_imports(path, package))
    return seen


@cache
def gate_files(name: str) -> frozenset[str]:
    """Repository-relative paths of the sources a gate's roots reach (plus its data directories under `paths`)."""
    return frozenset(p.relative_to(ROOT).as_posix() for p in closure(table()[name]["roots"]))


@cache
def all_gate_files() -> frozenset[str]:
    return frozenset().union(*(gate_files(g) for g in table()))


def source_prefixes() -> tuple[str, ...]:
    return tuple(p.relative_to(ROOT).as_posix() + "/" for p in SOURCES.values())


def triggered(changed: list[str]) -> list[str]:
    """The gates a change needs, in table order."""
    needed: set[str] = set()
    gates = table()
    for file in changed:
        if SHARED.match(file):
            return list(gates)
        hit = False
        for name, spec in gates.items():
            if spec.get("any_source") and file.startswith(source_prefixes()):
                needed.add(name)
            if (
                file in {m.split("::")[0] for m in spec["modules"]}
                or file in gate_files(name)
                or any(re.search(p, file) for p in spec.get("paths", []))
            ):
                needed.add(name)
                hit = True
        if not hit and file.startswith(source_prefixes()) and file not in all_gate_files():
            return list(
                gates
            )  # engine or handbook code no gate imports: the registry, a shared helper
        if not hit and re.match(r"^packages/[^/]+/tests/", file) and not file.endswith(".py"):
            return list(gates)  # a fixture file read by name: could belong to any
    return [g for g in gates if g in needed]


def split_jobs(names: list[str]) -> tuple[list[str], list[str]]:
    """(gates run inside the test shards, gates that get a job of their own)."""
    gates = table()
    return (
        [n for n in names if gates[n]["job"] == "shard"],
        [n for n in names if gates[n]["job"] == "heavy"],
    )


def main(argv: list[str]) -> int:
    """No argument: changed paths on stdin, `gates=` and `heavy=` lines for $GITHUB_OUTPUT (`--all`: every gate,
    for a run that is not a pull request). `--modules NAME`: the pytest arguments of one gate."""
    if argv[:1] == ["--modules"]:
        print(" ".join(table()[argv[1]]["modules"]))
        return 0
    names = (
        list(table())
        if "--all" in argv
        else triggered([line.strip() for line in sys.stdin if line.strip()])
    )
    in_shards, heavy = split_jobs(names)
    print(f"gates={','.join(in_shards)}")
    print(f"heavy={json.dumps(heavy)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
