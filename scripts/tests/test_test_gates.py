"""Gated tests (`scripts/test_gates.json`, `scripts/test_gates.py`, root `conftest.py`) must never be silently lost.

A gated module runs on a pull request only when its gate is triggered, and always in the nightly tier. These tests
pin the table (every entry exists, no test is in two gates), the trigger rules, and the deselection.
"""

import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str, path: Path):  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONFTEST = _load("root_conftest_gates", ROOT / "conftest.py")
GATES = _load("test_gates_script", ROOT / "scripts" / "test_gates.py")
TABLE = GATES.table()


def _entries() -> list[tuple[str, str]]:
    return [(name, m) for name, spec in TABLE.items() for m in spec["modules"]]


@pytest.mark.parametrize(("gate", "module"), _entries())
def test_every_entry_names_an_existing_module_or_test(gate: str, module: str) -> None:
    path, _, test = module.partition("::")
    file = ROOT / path
    assert file.is_file(), f"{gate}: no such test file {path}"
    if test:
        assert re.search(rf"^def {re.escape(test)}\(", file.read_text(), re.M), (
            f"{gate}: no test {module}"
        )


def test_no_test_is_in_two_gates_and_every_gate_has_a_job_and_something_to_trigger_it() -> None:
    entries = [m for _, m in _entries()]
    assert len(entries) == len(set(entries))
    files = [m.split("::")[0] for m in entries if "::" not in m]
    assert len(files) == len(set(files)), "a module is in two gates"
    for name, spec in TABLE.items():
        assert spec["job"] in {"shard", "heavy"}, name
        assert spec["modules"], name
        assert spec["roots"] or spec.get("any_source") or spec.get("paths"), f"{name} can never run"
        for pattern in spec.get("paths", []):
            re.compile(pattern)
        for root in spec["roots"]:
            assert GATES.module_file(root) is not None, f"{name}: root {root} is not a module"


def test_a_gate_that_runs_inside_the_shards_names_whole_modules() -> None:
    # The shards split by module and test id; a single test of a module could not be dealt by a gate of its own.
    for name, spec in TABLE.items():
        if spec["job"] == "shard":
            assert all("::" not in module for module in spec["modules"]), name


# -- trigger rules ------------------------------------------------------------------------------------------
SRC = "packages/engine/src/minerva_engine/"


def _gates(*changed: str) -> set[str]:
    return set(GATES.triggered(list(changed)))


def test_a_docs_or_service_change_triggers_nothing() -> None:
    assert (
        _gates("docs/roadmap.md", "services/api/src/minerva_api/main.py", "apps/web/x.ts") == set()
    )


def test_a_change_inside_an_area_triggers_the_gates_that_depend_on_it_not_the_others() -> None:
    assert "vector" in _gates(f"{SRC}vector/em.py")
    got = _gates(f"{SRC}statmech/quantum.py")
    assert "statmech" in got and "vector" not in got and "geometry" not in got
    assert _gates(f"{SRC}creative_telescoping/boundary.py") == {
        "creative_telescoping",
        "integration_strategy",  # imports it
        "capabilities",
        "handbook",
    }


def test_a_change_to_shared_engine_code_or_the_handbook_data_triggers_every_gate() -> None:
    every = set(TABLE)
    assert _gates(f"{SRC}ops.py") == every
    assert _gates(f"{SRC}service.py") == every
    assert _gates("packages/knowledge/src/minerva_knowledge/data/entries/a.yaml") == every
    assert _gates("uv.lock") == every
    assert _gates("conftest.py") == every
    assert _gates("scripts/test_gates.json") == every
    assert _gates(".github/workflows/ci.yml") == every
    assert _gates("packages/engine/tests/fixtures/case.json") == every


def test_the_stored_reports_and_the_tests_of_a_gate_trigger_it() -> None:
    assert _gates("docs/benchmarks/vector.json") == {"vector"}
    assert _gates("packages/engine/tests/test_vector_benchmark.py") == {"vector"}
    assert _gates("docs/capabilities.yaml") == {"capabilities"}
    assert _gates("scripts/capabilities.py") == {"capabilities"}


def test_every_engine_and_handbook_source_file_triggers_something() -> None:
    """A source file nobody imports must still reach the gates: it falls under the 'shared' rule, never nothing."""
    for base in GATES.SOURCES.values():
        for path in base.rglob("*"):
            if path.is_file() and "__pycache__" not in path.parts:
                assert GATES.triggered([path.relative_to(ROOT).as_posix()]), path


def test_the_output_has_a_gates_line_and_a_heavy_json_list() -> None:
    result = subprocess.run(  # noqa: S603
        [sys.executable, str(ROOT / "scripts" / "test_gates.py"), "--all"],
        capture_output=True,
        text=True,
        check=True,
    )
    lines = dict(line.split("=", 1) for line in result.stdout.splitlines())
    assert set(lines["gates"].split(",")) == {n for n, s in TABLE.items() if s["job"] == "shard"}
    assert lines["heavy"] == '["capabilities", "handbook"]'


# -- the conftest side ----------------------------------------------------------------------------------------
def test_gate_names_are_validated_never_ignored() -> None:
    assert CONFTEST.parse_gates(None) == set(TABLE)  # a local run: everything
    assert (
        CONFTEST.parse_gates("") == set() and CONFTEST.parse_gates(" ") == set()
    )  # CI, nothing triggered
    assert CONFTEST.parse_gates("vector, geometry") == {"vector", "geometry"}
    assert CONFTEST.parse_gates("all") == set(TABLE)
    with pytest.raises(ValueError, match="unknown gates"):
        CONFTEST.parse_gates("vectro")  # a typo must not silently run fewer tests


def test_gate_of_finds_a_module_or_one_test() -> None:
    assert CONFTEST.gate_of("packages/engine/tests/test_vector_benchmark.py::test_x[1]") == "vector"
    assert (
        CONFTEST.gate_of("scripts/tests/test_capabilities.py::test_generated_files_are_up_to_date")
        == "capabilities"
    )
    assert CONFTEST.gate_of("scripts/tests/test_capabilities.py::test_the_stored_record") is None
    assert CONFTEST.gate_of("packages/engine/tests/test_simplify.py::test_a") is None


def _collect(args: list[str], **env: str) -> set[str]:
    out = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "pytest", "--collect-only", "-qq", "-p", "no:cacheprovider", *args],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env={k: v for k, v in os.environ.items() if not k.startswith("MINERVA_TEST_")} | env,
        check=False,
    )
    return {line for line in out.stdout.splitlines() if re.match(r"^\S+\.py: \d+$", line)}


def test_a_gated_module_is_deselected_unless_its_gate_or_the_extended_tier_is_named() -> None:
    module = "packages/knowledge/tests/test_distribution_benchmark.py"
    assert _collect([module], MINERVA_TEST_GATES="") == set()
    assert _collect([module], MINERVA_TEST_GATES="geometry") == set()
    some = _collect([module], MINERVA_TEST_GATES="distributions")
    assert some
    assert _collect([module], MINERVA_TEST_GATES="all") == some
    assert _collect([module]) == some  # unset: a local run runs everything
    assert _collect([module], MINERVA_TEST_TIER="extended", MINERVA_TEST_GATES="") == some
