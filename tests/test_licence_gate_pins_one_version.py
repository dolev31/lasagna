"""The licence gate runs one pinned pip-licenses, in CI and in scripts/ci-local.sh.

`uvx pip-licenses` takes the newest release. 6.0.0 (2026-12-02) changed what it
reads from a package, and the copyleft gate failed every pull request with no
change in the repository. The workflow and the local script each name the
version; this keeps them the same one.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
GATES = [".github/workflows/tests.yml", "scripts/ci-local.sh"]


def _pins(path: str) -> list[str]:
    lines = (REPO_ROOT / path).read_text().splitlines()
    code = "\n".join(line for line in lines if not line.lstrip().startswith("#"))
    return re.findall(r"\buvx\b(?: --quiet)? (pip-licenses\S*)", code)


@pytest.mark.parametrize("path", GATES)
def test_the_gate_names_a_version(path):
    pins = _pins(path)
    assert pins, f"{path} runs no pip-licenses gate"
    assert all(re.fullmatch(r"pip-licenses@\d+\.\d+\.\d+", pin) for pin in pins), pins


def test_ci_and_the_local_script_pin_the_same_version():
    found = {path: set(_pins(path)) for path in GATES}
    assert len(set().union(*found.values())) == 1, found
