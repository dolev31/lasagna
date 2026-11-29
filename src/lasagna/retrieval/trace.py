"""Counters of what one search's query-time stages did, for checking that a level ran.

A search opens a trace (or joins one its caller opened with :func:`search_trace`),
the stages note what they did, and the search hands the counters back on every
result it returns, as ``result.chunk.metadata["trace"]``:

* ``llm_calls.query_enhancer``: LLM calls made to rewrite the query (HyDE
  drafts, RAG-Fusion variants, sub-questions, the step-back question);
* ``query_rewrites``: rewrites the search used, written by the LLM or read
  from the query-rewrite cache, of which ``rewrite_cache.hits`` came from the
  cache (:mod:`lasagna.retrieval.enhancement.rewrite_cache`);
* ``n_search_queries``: queries searched and fused (1 for a plain search);
* ``hyde.distinct_drafts``: distinct hypothetical documents HyDE averaged;
* ``sparse.hits``: sparse-leg hits fused in (BM25 or SPLADE), summed over the
  queries searched; 0 for dense search. Absent when a store's native hybrid
  search ran, which does not report them;
* ``sparse.expansion_terms``: SPLADE query terms that are not tokens of the
  query itself, summed over the queries searched; 0 for BM25;
* ``rerank.models_called``: distinct cross-encoder models that scored;
* ``rerank.mmr_applied``: 1 when MMR re-selected the list, else 0;
* ``compression.ratio``: tokens kept over tokens given, over the returned
  passages (whitespace tokens, or LLMLingua-2's own counts); 1.0 uncompressed.

The counters are plain dicts, shared by the threads a search starts (a
multi-query search's variations, HyDE's drafts), so updates take a lock.
"""

from __future__ import annotations

import contextvars
import threading
from contextlib import contextmanager
from typing import Any, Dict, Iterator, Optional


class SearchTrace:
    """The counters of one search."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counts: Dict[str, Any] = {}
        self._models: set = set()

    def add(self, path: str, amount: float = 1) -> None:
        with self._lock:
            self._counts[path] = self._counts.get(path, 0) + amount

    def set(self, path: str, value: Any) -> None:
        with self._lock:
            self._counts[path] = value

    def setdefault(self, path: str, value: Any) -> None:
        with self._lock:
            self._counts.setdefault(path, value)

    def reranker_model(self, name: str) -> None:
        with self._lock:
            self._models.add(str(name))

    def get(self, path: str, default: Any = None) -> Any:
        with self._lock:
            return self._counts.get(path, default)

    def as_dict(self) -> Dict[str, Any]:
        """Nested by the dots in each name, with the defaults filled in."""
        with self._lock:
            flat = dict(self._counts)
            models = sorted(self._models)
        flat.setdefault("llm_calls.query_enhancer", 0)
        flat.setdefault("query_rewrites", 0)
        flat.setdefault("n_search_queries", 1)
        flat.setdefault("rerank.mmr_applied", 0)
        flat.setdefault("compression.ratio", 1.0)
        flat["rerank.models_called"] = len(models)
        flat["rerank.models"] = models
        out: Dict[str, Any] = {}
        for path, value in sorted(flat.items()):
            node = out
            *parents, leaf = path.split(".")
            for part in parents:
                node = node.setdefault(part, {})
            node[leaf] = value
        return out


_TRACE: contextvars.ContextVar[Optional[SearchTrace]] = contextvars.ContextVar(
    "lasagna_search_trace", default=None
)


def current() -> Optional[SearchTrace]:
    """The open trace, if a search (or its caller) opened one."""
    return _TRACE.get()


@contextmanager
def search_trace() -> Iterator[SearchTrace]:
    """Open a trace for the block, or join the one already open."""
    existing = _TRACE.get()
    if existing is not None:
        yield existing
        return
    trace = SearchTrace()
    token = _TRACE.set(trace)
    try:
        yield trace
    finally:
        _TRACE.reset(token)


def attach(results: Any, trace: SearchTrace) -> Any:
    """Give every result the trace's counters, as ``chunk.metadata["trace"]``."""
    counters = trace.as_dict()
    for result in results or []:
        chunk = getattr(result, "chunk", None)
        if chunk is not None:
            chunk.metadata = {**(chunk.metadata or {}), "trace": counters}
    return results


def add(path: str, amount: float = 1) -> None:
    """Add to a counter of the open trace; nothing when none is open."""
    trace = _TRACE.get()
    if trace is not None:
        trace.add(path, amount)


@contextmanager
def llm_call(stage: str) -> Iterator[None]:
    """One LLM call of ``stage``: counted as ``llm_calls.<stage>`` in the open trace,
    and its tokens and call attributed to ``stage`` by the usage meter
    (:func:`lasagna.utils.token_usage.llm_stage`), so a result row reports
    the stage's calls and tokens apart from the rest of the search."""
    from lasagna.utils.token_usage import llm_stage

    add(f"llm_calls.{stage}")
    with llm_stage(stage):
        yield


def note(path: str, value: Any) -> None:
    """Set a counter of the open trace; nothing when none is open."""
    trace = _TRACE.get()
    if trace is not None:
        trace.set(path, value)


def reranker_model(name: str) -> None:
    """Record that cross-encoder ``name`` scored passages in the open trace."""
    trace = _TRACE.get()
    if trace is not None:
        trace.reranker_model(name)
