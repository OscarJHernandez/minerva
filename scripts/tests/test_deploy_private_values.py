"""The deployment's private values must never be readable in the public deploy log."""

from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "deploy-private-values.sh"
WORKFLOWS = ROOT / ".github" / "workflows"
VALUES = """api:
  llm:
    baseUrl: http://192.0.2.7:11434
    hosts: one=http://192.0.2.7:11434,two=https://models.example.org:8443/load
    hostLoad: "one=http://192.0.2.8:11500/load"
    tuningEmails: [someone@example.org]
"""


def _run(target: Path, **env: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(  # noqa: S603
        ["bash", str(SCRIPT), str(target)],  # noqa: S607
        env={"PATH": os.environ["PATH"], **env},
        capture_output=True,
        text=True,
        check=False,
    )


def test_values_are_written_and_every_address_is_masked(tmp_path: Path) -> None:
    target = tmp_path / "values.yaml"
    result = _run(target, HELM_EXTRA_VALUES=VALUES)
    assert result.returncode == 0, result.stderr
    assert target.read_text().rstrip("\n") == VALUES.rstrip("\n")
    assert target.stat().st_mode & 0o077 == 0
    masks = {m for m in re.findall(r"^::add-mask::(.+)$", result.stdout, re.M)}
    assert {
        "http://192.0.2.7:11434",
        "192.0.2.7",
        "https://models.example.org:8443/load",
        "models.example.org",
        "http://192.0.2.8:11500/load",
        "192.0.2.8",
        "someone@example.org",
    } <= masks
    rest = re.sub(r"^::add-mask::.*$", "", result.stdout, flags=re.M) + result.stderr
    assert not re.search(r"192\.0\.2|example\.org|11434|one=", rest)


def test_values_without_addresses_are_written_too(tmp_path: Path) -> None:
    target = tmp_path / "values.yaml"
    result = _run(target, HELM_EXTRA_VALUES="api:\n  llm:\n    mode: off")
    assert result.returncode == 0, result.stderr
    assert "::add-mask::" not in result.stdout
    assert target.exists()


def test_no_values_is_allowed(tmp_path: Path) -> None:
    target = tmp_path / "values.yaml"
    assert _run(target).returncode == 0
    assert not target.exists()


def test_a_value_left_in_the_old_variable_stops_the_deploy(tmp_path: Path) -> None:
    target = tmp_path / "values.yaml"
    result = _run(target, OLD_VARIABLE_SET="true")
    assert result.returncode == 1
    assert "::error::" in result.stdout
    assert not target.exists()


def test_the_secret_wins_over_a_variable_that_was_not_deleted(tmp_path: Path) -> None:
    result = _run(tmp_path / "values.yaml", HELM_EXTRA_VALUES=VALUES, OLD_VARIABLE_SET="true")
    assert result.returncode == 0
    assert "::warning::" in result.stdout


def test_no_workflow_prints_the_private_values_from_a_variable() -> None:
    """A step's `env:` is printed in the log, so the variable itself may only be tested for existence."""
    for path in WORKFLOWS.glob("*.yml"):
        for line in path.read_text().splitlines():
            if "vars.HELM_EXTRA_VALUES" in line:
                assert re.search(r"\$\{\{ vars\.HELM_EXTRA_VALUES != '' \}\}", line), path.name
