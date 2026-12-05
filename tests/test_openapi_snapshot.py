"""The REST contract under ``/api/v1`` changes only on purpose.

Routes, parameters, response models and error schemas are what every client
is written against, and nothing showed when an edit changed them: a renamed
field or a dropped route shipped as an incidental diff. GOVERNANCE.md puts
``/api/v1`` under the deprecation policy; this snapshot makes a change to it
visible in review.

To accept a deliberate change::

    LASAGNA_UPDATE_SNAPSHOTS=1 pytest tests/test_openapi_snapshot.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path

SNAPSHOT = Path(__file__).parent / "snapshots" / "openapi.json"


def _without_file_format(node):
    """Drop ``format: binary`` from an uploaded file's schema.

    FastAPI 0.165.1 (2026-12-03) added ``"format": "binary"`` to the schema of
    an ``UploadFile``, which earlier releases described by ``contentMediaType``
    alone. It is the same multipart file part to a client, and which one the
    document says depends on the installed version, which a library's CI does
    not choose. The snapshot guards the contract, not the generator's wording,
    so neither side carries the format. Only a file part is touched: a string
    schema with ``format: binary`` and no ``application/octet-stream`` media
    type (pydantic writes that for ``bytes``) still shows up as a change.
    """
    if isinstance(node, dict):
        if (
            node.get("type") == "string"
            and node.get("format") == "binary"
            and node.get("contentMediaType") == "application/octet-stream"
        ):
            node = {k: v for k, v in node.items() if k != "format"}
        return {k: _without_file_format(v) for k, v in node.items()}
    if isinstance(node, list):
        return [_without_file_format(v) for v in node]
    return node


def _spec(monkeypatch) -> dict:
    # The optional mounts add no OpenAPI paths, but keep the app as shipped.
    for name in ("RAG_EMBED_MCP", "RAG_CONFIGURATOR", "RAG_REQUIRE_AUTH"):
        monkeypatch.delenv(name, raising=False)
    from lasagna.api.rest.app import create_app

    spec = _without_file_format(create_app().openapi())
    spec["info"].pop("version", None)  # the package version, not the contract
    return spec


def test_the_api_matches_the_snapshot(monkeypatch):
    current = _spec(monkeypatch)
    if os.environ.get("LASAGNA_UPDATE_SNAPSHOTS") == "1":
        SNAPSHOT.parent.mkdir(exist_ok=True)
        SNAPSHOT.write_text(json.dumps(current, indent=2, sort_keys=True) + "\n")
    recorded = _without_file_format(json.loads(SNAPSHOT.read_text()))

    added = sorted(set(current["paths"]) - set(recorded["paths"]))
    removed = sorted(set(recorded["paths"]) - set(current["paths"]))
    assert not removed, f"routes removed: {removed}. Removing a route needs a deprecation."
    assert not added, f"routes added: {added}. Rerun with LASAGNA_UPDATE_SNAPSHOTS=1."
    changed = sorted(p for p in current["paths"] if current["paths"][p] != recorded["paths"][p])
    assert not changed, f"routes changed: {changed}. Rerun with LASAGNA_UPDATE_SNAPSHOTS=1."
    assert current == recorded, (
        "the OpenAPI document changed outside the routes (schemas or info). If that is "
        "deliberate, rerun with LASAGNA_UPDATE_SNAPSHOTS=1 and note it in CHANGELOG.md."
    )
