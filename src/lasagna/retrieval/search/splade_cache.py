"""SPLADE passage vectors kept on disk, one file per model and set of passage texts.

SPLADE's passage side depends on the passage texts and the SPLADE model only.
Every embedder's index of one chunking and enrichment holds the same texts, so
their vectors are computed once and read by the others: in memory within a
process (``SPLADESparseEncoder.corpus``), and across processes and jobs here.

``<splade_cache_dir>/<model, slashes as "--">/<digest>.npz``, where the digest is
the sha256 of the sorted sha256s of the distinct texts (the order of the
passages in an index does not change it). The file holds, per distinct text,
its sha256 and its (term ids, weights), so a reader maps them back onto its
own passage order. ``splade_cache_mode``: ``readwrite`` reads and writes (a
file is written to a temporary name and renamed into place, so concurrent
writers and readers never see half a file); ``readonly`` reads, and a miss is
computed without storing; ``frozen`` reads, and a miss raises.
"""

from __future__ import annotations

import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from loguru import logger

MODES = ("readwrite", "readonly", "frozen")

#: Bumped when the file's layout or the encoding changes.
VERSION = 1


class SpladeCacheMiss(RuntimeError):
    """A frozen SPLADE cache was asked for a text set it does not hold."""


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def text_set_digest(texts: Sequence[str]) -> str:
    """The order-free digest of a set of passage texts."""
    joined = "\n".join(sorted({_text_hash(t) for t in texts}))
    return hashlib.sha256(f"v{VERSION}\n{joined}".encode()).hexdigest()


class SpladeCache:
    """One cache directory in one mode."""

    def __init__(self, directory: str, mode: str = "readwrite") -> None:
        if mode not in MODES:
            raise ValueError(f"splade_cache_mode must be one of {MODES}, got {mode!r}")
        self.directory = Path(directory).expanduser()
        self.mode = mode
        self.hits = 0
        self.misses = 0

    def path(self, model: str, digest: str) -> Path:
        return self.directory / model.replace("/", "--") / f"{digest}.npz"

    def load(
        self, model: str, digest: str, texts: Sequence[str]
    ) -> Optional[List[Tuple[Any, Any]]]:
        """The vectors of ``texts`` in their order, or None on a miss (frozen: raises)."""
        import numpy as np

        path = self.path(model, digest)
        if not path.is_file():
            self.misses += 1
            if self.mode == "frozen":
                raise SpladeCacheMiss(
                    f"the frozen SPLADE cache has no vectors for {len(texts)} passages "
                    f"({path}); warm it with splade_cache_mode='readwrite' first"
                )
            return None
        with np.load(path, allow_pickle=False) as data:
            hashes = [str(h) for h in data["hashes"]]
            offsets, ids, weights = data["offsets"], data["ids"], data["weights"]
        by_hash: Dict[str, Tuple[Any, Any]] = {
            h: (ids[offsets[i] : offsets[i + 1]], weights[offsets[i] : offsets[i + 1]])
            for i, h in enumerate(hashes)
        }
        try:
            out = [by_hash[_text_hash(t)] for t in texts]
        except KeyError:
            # A digest collision or a damaged file: not these texts.
            logger.warning(f"SPLADE cache file {path} does not hold these passages; re-encoding")
            self.misses += 1
            return None
        self.hits += 1
        logger.info(f"SPLADE vectors for {len(texts)} passages read from {path}")
        return out

    def save(
        self, model: str, digest: str, texts: Sequence[str], encoded: Sequence[Tuple[Any, Any]]
    ) -> None:
        """Write the vectors (read-write mode only), atomically."""
        if self.mode != "readwrite":
            return
        import numpy as np

        unique: Dict[str, Tuple[Any, Any]] = {}
        for text, vec in zip(texts, encoded):
            unique.setdefault(_text_hash(text), vec)
        hashes = sorted(unique)
        lengths = [len(unique[h][0]) for h in hashes]
        offsets = np.zeros(len(hashes) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum(lengths)
        ids = (
            np.concatenate([unique[h][0] for h in hashes]).astype(np.int64)
            if hashes
            else np.zeros(0, dtype=np.int64)
        )
        weights = (
            np.concatenate([unique[h][1] for h in hashes]).astype(np.float32)
            if hashes
            else np.zeros(0, dtype=np.float32)
        )
        path = self.path(model, digest)
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".npz.tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                np.savez(fh, hashes=np.array(hashes), offsets=offsets, ids=ids, weights=weights)
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise
        logger.info(f"SPLADE vectors for {len(hashes)} passages written to {path}")


_CACHES: Dict[Tuple[str, str], SpladeCache] = {}


def cache_for(config: Any = None) -> Optional[SpladeCache]:
    """The cache ``config`` names (``splade_cache_dir``), else the global setting's; None when off."""
    if config is None:
        from lasagna.core.config import rag_config

        config = rag_config
    directory = getattr(config, "splade_cache_dir", None)
    if not directory:
        return None
    mode = getattr(config, "splade_cache_mode", None) or "readwrite"
    key = (str(Path(directory).expanduser().resolve()), mode)
    cache = _CACHES.get(key)
    if cache is None:
        cache = _CACHES[key] = SpladeCache(directory, mode)
    return cache
