"""Every store's client/server version decision, written down and checked.

The Qdrant story first (dolev31/lasagna#30): the image installed the newest
``qdrant-client`` (1.20) against the pinned server v1.13.2, and the client
warned on every connection. The client is now bounded to the server's minor
range, and ``tests/test_qdrant_client_server_skew.py`` enforces the numeric
rule.

The same shape covers every store in ``backends/*.yml``: a client
specifier in ``pyproject.toml`` and a server the stack pins (or does not).
This file holds one decision per backend file, the way
``tests/test_compose_nofile_policy.py`` holds the nofile decisions:

* ``BOUNDED``: the client specifier is bounded against the pinned server,
  with the rule; the recorded specifier and image must match the files.
* ``PENDING_MEASUREMENT``: no run has measured which client range the
  pinned server accepts, so no bound is guessed; the recorded specifier
  and image must still match the files, so the note cannot go stale.
* ``NO_PINNED_SERVER``: there is no server version in the stack to skew
  against (a managed service, or an embedded store that ships with the
  client), with the reason.

A new ``backends/*.yml`` that is not listed fails
``test_every_backend_has_a_version_decision``, so a store cannot arrive
unnoticed.
"""

from __future__ import annotations

import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:  # pragma: no cover - Python 3.10
    import tomli as tomllib

from tests._paths import DEPLOY_DIR

REPO_ROOT = Path(__file__).resolve().parents[1]

# backend file -> (client requirement as written in pyproject.toml,
#                  server image as written in the backend file, the rule)
BOUNDED = {
    "qdrant.yml": (
        "qdrant-client>=1.13,<1.15",
        "qdrant/qdrant:v1.13.2",
        "within one minor of the server, the client's own rule; the numeric "
        "check is tests/test_qdrant_client_server_skew.py",
    ),
}

# backend file -> (client requirement, server image, why no bound yet)
PENDING_MEASUREMENT = {
    "milvus.yml": (
        "pymilvus[milvus-lite]>=2.6.19,!=3.0.0,!=3.0.1,!=3.0.2,!=3.0.3,!=3.0.4,<4",
        "milvusdb/milvus:v2.4.24",
        "no run has measured which pymilvus range the 2.4 server accepts "
        "without warning or failure, so the bound stays unguessed until one does",
    ),
    "weaviate.yml": (
        "weaviate-client>=4.4.0",
        "cr.weaviate.io/semitechnologies/weaviate:1.28.4",
        "no run has measured which weaviate-client range server 1.28.4 "
        "accepts, so the bound stays unguessed until one does",
    ),
    "opensearch.yml": (
        "opensearch-py>=2.4.0",
        "opensearchproject/opensearch:2.17.1",
        "no run has measured which opensearch-py range server 2.17.1 "
        "accepts, so the bound stays unguessed until one does",
    ),
    "pgvector.yml": (
        "pgvector>=0.2.5",
        "pgvector/pgvector:pg16",
        "the tag pins the PostgreSQL major, not the extension version, and "
        "no run has measured which pgvector adapter range the shipped "
        "extension accepts, so the bound stays unguessed until one does",
    ),
}

# backend file -> (client requirement or None, why there is no server to skew against)
NO_PINNED_SERVER = {
    "pinecone.yml": (
        "pinecone>=5.0.0",
        "Pinecone is a managed cloud service: the stack runs no server "
        "container, so there is no pinned server version for the client "
        "to skew against",
    ),
    "milvus-lite.yml": (
        "pymilvus[milvus-lite]>=2.6.19,!=3.0.0,!=3.0.1,!=3.0.2,!=3.0.3,!=3.0.4,<4",
        "Milvus Lite is embedded: the store runs in the api process from "
        "the same pymilvus[milvus-lite] package as the client, so the two "
        "cannot skew",
    ),
}


def _declared_requirements() -> list[str]:
    """Every requirement string in pyproject.toml (core and all extras)."""
    with (REPO_ROOT / "pyproject.toml").open("rb") as handle:
        project = tomllib.load(handle)["project"]
    declared = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        declared.extend(extra)
    return declared


def _check_recorded(backend_file: str, requirement: str, image: str | None) -> None:
    declared = _declared_requirements()
    assert requirement in declared, (
        f"{backend_file}: recorded client {requirement!r} is not what "
        f"pyproject.toml declares; update the decision with the change"
    )
    if image is not None:
        text = (DEPLOY_DIR / "backends" / backend_file).read_text()
        assert image in text, (
            f"{backend_file}: recorded server image {image!r} is not in the "
            f"backend file; update the decision with the change"
        )


def test_every_backend_has_a_version_decision():
    known = set(BOUNDED) | set(PENDING_MEASUREMENT) | set(NO_PINNED_SERVER)
    present = {path.name for path in (DEPLOY_DIR / "backends").glob("*.yml")}
    assert present == known, (
        "backends without a client/server version decision: "
        + ", ".join(sorted(present - known))
        + "; decisions naming no backend file: "
        + ", ".join(sorted(known - present))
        + ": add each backend to BOUNDED, PENDING_MEASUREMENT or "
        "NO_PINNED_SERVER with its reason"
    )


def test_bounded_decisions_match_the_files():
    for backend_file, (requirement, image, _rule) in BOUNDED.items():
        _check_recorded(backend_file, requirement, image)
        assert "<" in requirement, f"{backend_file}: BOUNDED but {requirement!r} has no upper bound"


def test_pending_decisions_match_the_files():
    for backend_file, (requirement, image, _why) in PENDING_MEASUREMENT.items():
        _check_recorded(backend_file, requirement, image)


def test_no_pinned_server_decisions_match_the_files():
    for backend_file, (requirement, _why) in NO_PINNED_SERVER.items():
        if requirement is not None:
            _check_recorded(backend_file, requirement, None)
