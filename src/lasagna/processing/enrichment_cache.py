"""A persistent cache of the text an LLM writes at ingestion.

Contextual retrieval writes one context per chunk and RAPTOR one summary per
cluster. Neither depends on the embedding model that indexes the result (when
the chunk boundaries do not: see ``semantic_chunking_embedding_model``), so a sweep over
embedders can pay for that text once. The cache maps a key to the text:

    sha256(json({"v": 1, "task": task, "model": model, "params": params,
                 "prompt": prompt}, sort_keys=True))

``task`` is ``"contextual"`` or ``"raptor_summary"``, ``model`` the model ID
the LLM client reports, ``params`` its sampling settings (``temperature`` and
``max_tokens`` when the client has them), and ``prompt`` the full prompt sent,
which holds the document and the chunk (or the cluster's passages) verbatim.
Two configurations share an entry exactly when they would send the same
prompt to the same model with the same settings.

The cache is one SQLite file, ``<enrichment_cache_dir>/enrichment.sqlite``.
``enrichment_cache_mode`` decides what may happen to it: ``readwrite`` reads
and adds entries; ``readonly`` reads, and a miss calls the LLM without
storing; ``frozen`` reads, and a miss raises. The read-only modes open the
file immutable, so many jobs can share one copy on a network file system:
warm it with one job, copy it, then point the others at the copy.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from loguru import logger

#: Bumped when the key's definition changes, so old entries are never misread.
KEY_VERSION = 1

FILENAME = "enrichment.sqlite"

MODES = ("readwrite", "readonly", "frozen")

#: Attributes LLM clients name their model by, in the order they are read.
_MODEL_ATTRS = ("model_name", "model_id", "model", "deployment_name", "repo_id")


class EnrichmentCacheMiss(RuntimeError):
    """A frozen cache was asked for an entry it does not hold."""


def llm_identity(llm: Any) -> Tuple[Optional[str], Dict[str, Any]]:
    """The model ID an LLM client reports, and its sampling settings.

    ``(None, {...})`` when the client names no model.
    """
    model = None
    for attr in _MODEL_ATTRS:
        value = getattr(llm, attr, None)
        if isinstance(value, str) and value:
            model = value
            break
    params: Dict[str, Any] = {}
    for attr in ("temperature", "max_tokens"):
        value = getattr(llm, attr, None)
        if isinstance(value, (int, float, str)) and not isinstance(value, bool):
            params[attr] = value
    return model, params


def cache_key(task: str, model: str, params: Dict[str, Any], prompt: str) -> str:
    """The cache key of one LLM call (see the module docstring)."""
    payload = json.dumps(
        {"v": KEY_VERSION, "task": task, "model": model, "params": params, "prompt": prompt},
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class EnrichmentCache:
    """One cache file, opened in one mode; safe to share between threads.

    ``filename`` and ``setting`` let another cache of LLM text use the same
    file format and modes (the query-rewrite cache,
    :mod:`lasagna.retrieval.enhancement.rewrite_cache`).
    """

    def __init__(
        self,
        directory: str,
        mode: str = "readwrite",
        *,
        filename: str = FILENAME,
        setting: str = "enrichment_cache_mode",
    ):
        if mode not in MODES:
            raise ValueError(f"{setting} must be one of {MODES}, got {mode!r}")
        self.mode = mode
        self.setting = setting
        self.path = Path(directory).expanduser() / filename
        self.hits = 0
        self.misses = 0
        self._lock = threading.Lock()
        if mode == "readwrite":
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.path), timeout=60, check_same_thread=False)
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS enrichment (key TEXT PRIMARY KEY, task TEXT NOT "
                "NULL, model TEXT NOT NULL, value TEXT NOT NULL, created_at TEXT NOT NULL)"
            )
            self._conn.commit()
        else:
            if not self.path.is_file():
                raise FileNotFoundError(
                    f"{setting}={mode!r} reads {self.path}, which does not exist"
                )
            # Immutable: no locks and no journal, so a read-only copy on a
            # shared file system serves many jobs at once.
            uri = f"{self.path.resolve().as_uri()}?mode=ro&immutable=1"
            self._conn = sqlite3.connect(uri, uri=True, check_same_thread=False)

    def get(self, key: str) -> Optional[str]:
        """The cached text, or None; a frozen cache raises instead of missing."""
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM enrichment WHERE key = ?", (key,)
            ).fetchone()
            if row is not None:
                self.hits += 1
                return row[0]
            self.misses += 1
        if self.mode == "frozen":
            raise EnrichmentCacheMiss(
                f"the frozen cache {self.path} has no entry {key}; warm it with "
                f"{self.setting}='readwrite' first"
            )
        return None

    def put(self, key: str, task: str, model: str, value: str) -> None:
        """Store one entry; only a read-write cache writes."""
        if self.mode != "readwrite" or not value:
            return
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO enrichment VALUES (?, ?, ?, ?, ?)",
                (key, task, model, value, now),
            )
            self._conn.commit()

    def __len__(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM enrichment").fetchone()[0])


_CACHES: Dict[Tuple[str, str], EnrichmentCache] = {}
_CACHES_LOCK = threading.Lock()


def enrichment_cache_for(config: Any) -> Optional[EnrichmentCache]:
    """The process's cache for ``config``'s ``enrichment_cache_dir``; None when unset."""
    directory = getattr(config, "enrichment_cache_dir", None)
    if not directory:
        return None
    mode = getattr(config, "enrichment_cache_mode", None) or "readwrite"
    key = (str(Path(directory).expanduser().resolve()), mode)
    with _CACHES_LOCK:
        cache = _CACHES.get(key)
        if cache is None:
            cache = _CACHES[key] = EnrichmentCache(directory, mode)
            logger.info(f"Enrichment cache: {cache.path} ({mode})")
        return cache
