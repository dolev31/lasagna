"""``pymilvus`` is required at a release that does not depend on ``orjson``.

``orjson`` 3.13.0, the newest release, has four open advisories (PYSEC-2026-4403
to 4406) and no fixed release. ``pymilvus`` was the only package in the install
that needed it, and dropped it in 2.6.19 and 3.0.5. A requirement that still
allowed the older releases left an environment that held one of them on it, and
on ``orjson``, after ``lasagna-rag`` was upgraded.

The versions below were read from PyPI on 2026-12-15: every 2.6 release from
2.6.4 to 2.6.18 and every 3.0 release from 3.0.0 to 3.0.4 lists ``orjson`` in
its requirements, and 2.6.19 and 3.0.5 do not.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

PYPROJECT = Path(__file__).resolve().parents[1] / "pyproject.toml"

NEEDS_ORJSON = [f"2.6.{n}" for n in range(4, 19)] + [f"3.0.{n}" for n in range(0, 5)]
WITHOUT_ORJSON = ["2.6.19", "3.0.5"]


@pytest.fixture(scope="module")
def pymilvus() -> Requirement:
    dependencies = tomllib.loads(PYPROJECT.read_text())["project"]["dependencies"]
    found = [Requirement(d) for d in dependencies if d.startswith("pymilvus")]
    assert len(found) == 1, f"expected one pymilvus requirement, found {found}"
    return found[0]


@pytest.mark.parametrize("version", NEEDS_ORJSON)
def test_a_release_that_needs_orjson_is_refused(pymilvus, version):
    assert Version(version) not in pymilvus.specifier, (
        f"pymilvus {version} requires orjson, which has open advisories and no fixed release"
    )


@pytest.mark.parametrize("version", WITHOUT_ORJSON)
def test_a_release_without_orjson_is_accepted(pymilvus, version):
    assert Version(version) in pymilvus.specifier, (
        f"pymilvus {version} dropped orjson and must stay installable"
    )


def test_later_releases_of_both_lines_are_still_accepted(pymilvus):
    """The floor must not turn into a pin: the next 2.6 and 3.x releases resolve."""
    for version in ("2.6.20", "3.0.6", "3.1.0"):
        assert Version(version) in pymilvus.specifier, version
    assert Version("4.0.0") not in pymilvus.specifier, "pymilvus 4 is not yet tested"
