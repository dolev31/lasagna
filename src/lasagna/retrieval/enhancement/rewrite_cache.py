"""A persistent cache of the query rewrites an LLM writes at search time.

HyDE's drafts, RAG-Fusion's variants, decomposition's sub-questions and the
step-back question depend on the query, the method's prompt, the model and
its sampling settings, never on the retriever, the reranker or anything the
index holds. A sweep that crosses query augmentation with other factors can
therefore write each rewrite once and read it in every other arm.

The cache maps a key to the rewrite's text:

    sha256(json({"v": 1, "task": "query_rewrite", "model": model,
                 "params": {"temperature": ..., "max_tokens": ..., "seed": ...},
                 "prompt": the messages sent, as JSON}, sort_keys=True))

``model`` is the model ID the LLM client reports, and ``seed`` the seed sent
with the request (HyDE draft ``i`` is asked with ``hyde_seed + i``, so its
three drafts are three entries). The prompt holds the query and the method's
template verbatim, so the key is one per (query, augmentation level, model,
seed).

It is the enrichment cache's format (:mod:`lasagna.processing.enrichment_cache`),
in ``<query_rewrite_cache_dir>/query_rewrites.sqlite``, with the same modes
(``query_rewrite_cache_mode``): ``readwrite`` reads and adds entries;
``readonly`` reads, and a miss calls the LLM without storing; ``frozen``
reads, and a miss raises. The read-only modes open the file immutable, so many
jobs can share one copy on a network file system: warm it with one job, copy
it, then point the others at the copy.

The search binds the cache of its own (per-query) configuration
(:func:`bind`); a rewrite outside a search reads the global settings.

Each rewrite counts in the search's trace (:mod:`lasagna.retrieval.trace`):
``query_rewrites`` for every rewrite the level used, ``llm_calls.query_enhancer``
for the ones the LLM wrote, ``rewrite_cache.hits`` for the ones the cache
served.
"""

from __future__ import annotations

import contextvars
import json
import time
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

from lasagna.retrieval import trace as _search_trace

FILENAME = "query_rewrites.sqlite"
TASK = "query_rewrite"

_CONFIG: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "lasagna_rewrite_cache_config", default=None
)


def bind(config: Any) -> None:
    """Use ``config``'s cache settings for the rewrites of the current search."""
    _CONFIG.set(config)


def _settings() -> Tuple[Optional[str], str]:
    config = _CONFIG.get()
    if config is None:
        from lasagna.core.config import rag_config

        config = rag_config
    directory = getattr(config, "query_rewrite_cache_dir", None)
    mode = getattr(config, "query_rewrite_cache_mode", None) or "readwrite"
    return (str(directory) if directory else None), str(mode)


_STORES: Dict[Tuple[str, str], Any] = {}


def store() -> Any:
    """The process's rewrite cache for the bound settings; None when it is off."""
    directory, mode = _settings()
    if not directory:
        return None
    from lasagna.processing.enrichment_cache import _CACHES_LOCK, EnrichmentCache

    key = (str(Path(directory).expanduser().resolve()), mode)
    with _CACHES_LOCK:
        cache = _STORES.get(key)
        if cache is None:
            from loguru import logger

            cache = _STORES[key] = EnrichmentCache(
                directory, mode, filename=FILENAME, setting="query_rewrite_cache_mode"
            )
            logger.info(f"Query rewrite cache: {cache.path} ({mode})")
    return cache


def _identity(llm: Any) -> Tuple[Optional[str], Dict[str, Any]]:
    from langchain_core.runnables import RunnableBinding

    from lasagna.processing.enrichment_cache import llm_identity

    target = llm
    while isinstance(target, RunnableBinding):
        target = target.bound
    return llm_identity(target)


def key_for(llm: Any, messages: Any, seed: Optional[int] = None) -> str:
    """The cache key of one rewrite request (see the module docstring)."""
    from lasagna.processing.enrichment_cache import cache_key

    model, params = _identity(llm)
    if not model:
        raise ValueError(
            "the query rewrite cache keys entries by model, and this LLM client names "
            "none; turn query_rewrite_cache_dir off or use a client that reports its model"
        )
    if seed is not None:
        params = {**params, "seed": int(seed)}
    prompt = json.dumps(messages, sort_keys=True, ensure_ascii=False, default=str)
    return cache_key(TASK, model, params, prompt)


def _text(response: Any) -> str:
    content = response.content if hasattr(response, "content") else response
    return str(content or "").strip()


#: A stored rewrite is JSON ``{"rewrite_v": 2, "text": ..., "cost": {...}}``:
#: the text and what writing it cost (one LLM call, its tokens and latency).
#: An entry written before (plain text) is read with an unknown cost.
_VERSION = 2
#: Trace counters a served rewrite adds: the cost it had when it was written,
#: so a row's cost columns count a cached rewrite as the call it stands for.
SERVED_COST = (
    ("llm_calls", "rewrite_cache.served_llm_calls"),
    ("input_tokens", "rewrite_cache.served_input_tokens"),
    ("output_tokens", "rewrite_cache.served_output_tokens"),
    ("latency_ms", "rewrite_cache.served_latency_ms"),
)


def _encode(text: str, cost: Dict[str, float], refused: bool = False) -> str:
    value: Dict[str, Any] = {"rewrite_v": _VERSION, "text": text, "cost": cost}
    if refused:
        value["refused"] = "content_filter"
    return json.dumps(value, ensure_ascii=False)


def _refusal(
    cache: Any, key: Optional[str], llm: Any, exc: BaseException, started: float
) -> BaseException:
    """Keep a content-filter refusal as the request's outcome; the error to raise."""
    from lasagna.core.rate_limiter import ContentFilterRefusal

    _search_trace.add("rewrite.refused")
    if cache is not None and key is not None:
        cost = {
            "llm_calls": 1.0,
            "input_tokens": 0.0,
            "output_tokens": 0.0,
            "latency_ms": round((time.monotonic() - started) * 1000.0, 3),
        }
        cache.put(key, TASK, _identity(llm)[0] or "", _encode("", cost, refused=True))
    return ContentFilterRefusal(f"query rewrite refused by the content filter: {exc}")


def _decode(raw: str) -> Tuple[Optional[str], Optional[Dict[str, float]]]:
    """``(text, cost)``; text None for a request the content filter refused."""
    if raw.startswith('{"rewrite_v"'):
        try:
            value = json.loads(raw)
            text = None if value.get("refused") else str(value["text"])
            return text, dict(value.get("cost") or {})
        except (ValueError, KeyError, TypeError):
            pass
    return raw, None


def _cost(response: Any, started: float) -> Dict[str, float]:
    from lasagna.utils.token_usage import extract_usage

    usage = extract_usage(response)
    return {
        "llm_calls": 1.0,
        "input_tokens": float(usage.input_tokens or 0),
        "output_tokens": float(usage.output_tokens or 0),
        "latency_ms": round((time.monotonic() - started) * 1000.0, 3),
    }


def _cached(text: str) -> Any:
    from langchain_core.messages import AIMessage

    return AIMessage(content=text)


def _lookup(llm: Any, messages: Any, seed: Optional[int]) -> Tuple[Any, Optional[str], Any]:
    """``(store, key, cached reply or None)``; counts the rewrite in the trace."""
    _search_trace.add("query_rewrites")
    cache = store()
    if cache is None:
        return None, None, None
    key = key_for(llm, messages, seed)
    raw = cache.get(key)
    if raw is not None:
        text, cost = _decode(raw)
        _search_trace.add("rewrite_cache.hits")
        if text is None:
            # Refused when it was written: the same outcome now, with the cost it had.
            from lasagna.core.rate_limiter import ContentFilterRefusal

            _search_trace.add("rewrite.refused")
            for field, counter in SERVED_COST:
                _search_trace.add(counter, float((cost or {}).get(field) or 0.0))
            raise ContentFilterRefusal("query rewrite refused by the content filter (cached)")
        if cost is None:
            _search_trace.add("rewrite_cache.served_cost_unknown")
        else:
            for field, counter in SERVED_COST:
                _search_trace.add(counter, float(cost.get(field) or 0.0))
        return cache, key, _cached(text)
    return cache, key, None


def _keep(cache: Any, key: Optional[str], llm: Any, response: Any, started: float) -> None:
    if cache is not None and key is not None:
        text = _text(response)
        if text:
            cache.put(key, TASK, _identity(llm)[0] or "", _encode(text, _cost(response, started)))


def invoke(llm: Any, messages: Any, call: Callable[[], Any], *, seed: Optional[int] = None) -> Any:
    """One rewrite: from the cache, else ``call()`` (which asks ``llm`` for ``messages``)."""
    cache, key, hit = _lookup(llm, messages, seed)
    if hit is not None:
        return hit
    from lasagna.core.rate_limiter import is_content_filter_refusal, raise_if_filtered

    started = time.monotonic()
    try:
        with _search_trace.llm_call("query_enhancer"):
            response = raise_if_filtered(call())
    except Exception as exc:
        if is_content_filter_refusal(exc):
            raise _refusal(cache, key, llm, exc, started) from exc
        raise
    _keep(cache, key, llm, response, started)
    return response


async def ainvoke(
    llm: Any, messages: Any, call: Callable[[], Awaitable[Any]], *, seed: Optional[int] = None
) -> Any:
    """:func:`invoke` for an async ``call``."""
    cache, key, hit = _lookup(llm, messages, seed)
    if hit is not None:
        return hit
    from lasagna.core.rate_limiter import is_content_filter_refusal, raise_if_filtered

    started = time.monotonic()
    try:
        with _search_trace.llm_call("query_enhancer"):
            response = raise_if_filtered(await call())
    except Exception as exc:
        if is_content_filter_refusal(exc):
            raise _refusal(cache, key, llm, exc, started) from exc
        raise
    _keep(cache, key, llm, response, started)
    return response
