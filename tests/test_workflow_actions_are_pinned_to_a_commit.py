"""Every action a workflow runs is pinned to one commit.

`uses: actions/checkout@v5` runs whatever commit the tag `v5` points at on the
day of the run. A tag can be moved by anyone who can push to that repository,
and has been: in March 2025 the tags of tj-actions/changed-files were moved onto
a commit that printed the secrets of every workflow using it into the build log.
A workflow that names a tag runs such code on its next run, with the job's
token. A 40-character commit cannot be moved. `release.yml`, `docs.yml` and
`pr-quality.yml` were pinned and `tests.yml` was not, so the workflow that runs
on every pull request, from every contributor, was the one open to it. The two
templates in `hub/`, which people copy into their own results repositories (one
of them with `contents: write`), are held to the same rule.

A pin is followed by a `# vX.Y.Z` comment so a reader can see which release the
commit is. The repository setting "Require actions to be pinned to a full-length
commit SHA" makes GitHub refuse an unpinned action; this test keeps the files
honest before the push, with the file and line named.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
GITHUB = REPO_ROOT / ".github"
FILES = sorted(
    [
        *GITHUB.glob("workflows/*.y*ml"),
        *GITHUB.glob("actions/**/action.y*ml"),
        *(REPO_ROOT / "hub").glob("*.y*ml"),
    ]
)

PINNED = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$")
DOCKER_DIGEST = re.compile(r"^docker://\S+@sha256:[0-9a-f]{64}$")
RELEASE_COMMENT = re.compile(r"#\s*v?\d+(\.\d+){1,2}\b")
USES_LINE = re.compile(r"^\s*(?:-\s+)?uses:\s*(?P<ref>[^\s#]+)\s*(?P<comment>#.*)?$")


def problem(ref: str, comment: str = "") -> str | None:
    """What is wrong with one `uses:` value, or None when it is pinned."""
    if ref.startswith("./"):
        return None  # a local action is this repository's own code, reviewed with the PR
    if ref.startswith("docker://"):
        return None if DOCKER_DIGEST.match(ref) else "a container image without an @sha256 digest"
    if not PINNED.match(ref):
        return "not pinned to a full 40-character lowercase commit"
    if not RELEASE_COMMENT.search(comment):
        return "no `# vX.Y.Z` comment saying which release the commit is"
    return None


def _uses_lines(path: Path):
    for number, line in enumerate(path.read_text().splitlines(), 1):
        found = USES_LINE.match(line)
        if found:
            yield number, found["ref"].strip("\"'"), found["comment"] or ""


def _uses_values(node):
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "uses" and isinstance(value, str):
                yield value
            else:
                yield from _uses_values(value)
    elif isinstance(node, list):
        for item in node:
            yield from _uses_values(item)


def test_there_are_workflows_to_check():
    assert {p.name for p in FILES} >= {
        "tests.yml",
        "release.yml",
        "docs.yml",
        "pr-quality.yml",
        "validate.yml",
        "publish.yml",
    }


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_every_action_is_pinned_to_a_commit(path):
    bad = [
        f"{path.name}:{number}: {ref} ({why})"
        for number, ref, comment in _uses_lines(path)
        if (why := problem(ref, comment))
    ]
    assert not bad, "\n" + "\n".join(bad)


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(REPO_ROOT)))
def test_the_line_scan_sees_every_action_the_file_uses(path):
    """A `uses:` the line scan cannot read (quoted, wrapped) would pass unchecked."""
    parsed = sorted(_uses_values(yaml.safe_load(path.read_text())))
    scanned = sorted(ref for _, ref, _ in _uses_lines(path))
    assert scanned == parsed


SHA = "ab" * 20  # any 40 lowercase hex characters; no real commit is needed


@pytest.mark.parametrize(
    "ref, comment",
    [
        ("actions/checkout@v5", "# v5.1.0"),
        ("actions/checkout@main", ""),
        ("actions/checkout", ""),
        ("actions/checkout@abababa", "# v5.1.0"),
        (f"actions/checkout@{SHA.upper()}", "# v5.1.0"),
        (f"actions/checkout@{SHA}", ""),
        (f"actions/checkout@{SHA}", "# the latest one"),
        ("docker://alpine:3.20", ""),
    ],
)
def test_the_check_refuses_what_it_is_for(ref, comment):
    assert problem(ref, comment)


@pytest.mark.parametrize(
    "ref, comment",
    [
        (f"actions/checkout@{SHA}", "# v5.1.0"),
        (f"astral-sh/setup-uv@{SHA}", "# v6.8.0"),
        (f"pypa/gh-action-pypi-publish@{SHA}", "# v1.14"),
        ("./.github/actions/local", ""),
        (f"docker://alpine@sha256:{'a' * 64}", ""),
    ],
)
def test_the_check_accepts_a_pinned_action(ref, comment):
    assert problem(ref, comment) is None


def test_a_quoted_pin_is_read_without_its_quotes(tmp_path):
    workflow = tmp_path / "w.yml"
    workflow.write_text(
        f'jobs:\n  a:\n    steps:\n      - uses: "actions/checkout@{SHA}" # v5.1.0\n'
    )
    [(number, ref, comment)] = list(_uses_lines(workflow))
    assert ref == f"actions/checkout@{SHA}" and problem(ref, comment) is None
