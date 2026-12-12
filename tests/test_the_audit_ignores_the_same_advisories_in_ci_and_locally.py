"""The dependency audit ignores the same advisories in CI and in scripts/ci-local.sh.

Each ignored advisory has a reason in the workflow (no fixed release exists).
The local script is how a contributor checks a change before pushing; if it
ignored fewer advisories it would fail on something CI accepts, and if it
ignored more it would hide something CI reports.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GATES = [".github/workflows/tests.yml", "scripts/ci-local.sh"]


def _ignored(path: str) -> set[str]:
    lines = (REPO_ROOT / path).read_text().splitlines()
    code = "\n".join(line for line in lines if not line.lstrip().startswith("#"))
    return set(re.findall(r"--ignore-vuln[ =]([A-Za-z0-9-]+)", code))


@pytest.mark.parametrize("path", GATES)
def test_the_gate_ignores_something_by_name(path):
    assert _ignored(path), f"{path} runs no pip-audit with a named ignore"


def test_ci_and_the_local_script_ignore_the_same_advisories():
    found = {path: _ignored(path) for path in GATES}
    assert found[GATES[0]] == found[GATES[1]], found


def test_every_ignored_advisory_has_its_reason_in_the_workflow():
    text = (REPO_ROOT / GATES[0]).read_text()
    comments = "\n".join(line for line in text.splitlines() if line.lstrip().startswith("#"))
    for advisory in _ignored(GATES[0]):
        number = advisory.rsplit("-", 1)[-1]
        assert number in comments, f"{advisory} is ignored with no reason beside the gate"
