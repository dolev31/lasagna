"""The LLM enrichment an ingest applies: contextual retrieval and RAPTOR.

Shared by benchmark ingest (``knowledge_evaluation_sdk._fast_ingest``) and the
upload pipeline, so both run the same method and count the same things.

Contextual retrieval: one context per chunk, written by the LLM from the
chunk's document with Anthropic's prompt, prepended as ``context + "\\n\\n" +
chunk``. That text is what the dense index embeds and what BM25 and SPLADE
index; ``metadata["context"]`` keeps the context alone.

RAPTOR: a summary tree per document, its summary nodes indexed beside the
chunks. A document of one chunk has nothing to cluster; it gets no tree, and is
counted under ``raptor_single_chunk_documents``.

Under strict stages (an evaluation) any failure raises :class:`EnrichmentFailed`
instead of indexing plain chunks under the technique's name.
"""

from __future__ import annotations

import os
import threading
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger

#: Output tokens for one chunk's context: Anthropic's contexts are 50-100 tokens.
CONTEXT_MAX_TOKENS = 256


class EnrichmentFailed(RuntimeError):
    """An enrichment that could not run while stages are strict: fails the ingest."""


def _chat_model(component: str, model: Optional[str], max_tokens: Optional[int]) -> Any:
    from lasagna.processing.chunker.llm_chunkers import _chat_model as chat_model

    return chat_model(component, model, max_tokens)


def enrichment_concurrency() -> int:
    """Enrichment calls a document may have in flight: ``RAG_ENRICHMENT_CONCURRENCY`` (16).

    Clamped by the caller to the model's calls-in-flight cap.
    """
    raw = (os.environ.get("RAG_ENRICHMENT_CONCURRENCY") or "").strip()
    try:
        return max(1, int(raw)) if raw else 16
    except ValueError:
        raise ValueError(f"RAG_ENRICHMENT_CONCURRENCY={raw!r} is not a whole number") from None


def max_refused_share() -> float:
    """``RAG_ENRICHMENT_MAX_REFUSED_SHARE`` (default 0.02): the share of a text set's
    enrichment requests the content filter may refuse before its build fails."""
    raw = (os.environ.get("RAG_ENRICHMENT_MAX_REFUSED_SHARE") or "").strip()
    try:
        value = float(raw) if raw else 0.02
    except ValueError:
        raise ValueError(f"RAG_ENRICHMENT_MAX_REFUSED_SHARE={raw!r} is not a number") from None
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"RAG_ENRICHMENT_MAX_REFUSED_SHARE must be in [0, 1], got {value}")
    return value


def map_in_order(fn: Any, items: List[Any], workers: int) -> List[Any]:
    """``[fn(x) for x in items]``, run on up to ``workers`` threads, results in input order.

    Each job runs in a copy of the caller's context (the usage meter, strict
    stages). The first exception is raised after every job has finished.
    """
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [fn(x) for x in items]
    import concurrent.futures
    import contextvars

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        futures = [pool.submit(contextvars.copy_context().run, fn, x) for x in items]
        concurrent.futures.wait(futures)
        return [f.result() for f in futures]


class IngestEnrichment:
    """Contextual retrieval and RAPTOR for one ingest, with their counts.

    ``llm`` and ``raptor_llm`` replace the configured models (tests pass stubs);
    otherwise ``contextual_model`` and ``raptor_model`` name them, at
    temperature 0, built on first use. ``strict`` defaults to
    ``strict_stages()`` when the object is made.
    """

    def __init__(
        self,
        config: Any,
        *,
        llm: Any = None,
        raptor_llm: Any = None,
        strict: Optional[bool] = None,
    ):
        from lasagna.core.strict import strict_stages
        from lasagna.processing.enrichment_cache import enrichment_cache_for

        self.config = config
        self.strict = strict_stages() if strict is None else strict
        self.store = enrichment_cache_for(config)
        # The cache object is per process; this ingest reports its own share.
        self._store_base = (self.store.hits, self.store.misses) if self.store else (0, 0)
        self._llm = llm
        self._raptor_llm = raptor_llm
        self._enricher = None
        self._lock = threading.Lock()
        self.stats: Dict[str, Any] = {
            "contextual_chunks": 0,
            "contextual_unenriched_chunks": 0,
            "contextual_llm_calls": 0,
            "raptor_llm_calls": 0,
            "raptor_documents": 0,
            "raptor_trees": 0,
            "raptor_summary_nodes": 0,
            "raptor_single_chunk_documents": [],
            "raptor_failed_documents": [],
            # Requests the content filter refused (an outcome, not a failure):
            # chunks kept without a context, summaries left out of their tree.
            "contextual_requests": 0,
            "contextual_refused_chunks": [],
            "raptor_summary_requests": 0,
            "raptor_refused_summaries": [],
            "raptor_refused_documents": [],
        }

    # -- contextual retrieval -------------------------------------------------

    def _contextual_enricher(self):
        with self._lock:
            if self._enricher is None:
                from lasagna.processing.contextual import ContextualEnricher

                llm = self._llm or _chat_model(
                    "contextual retrieval",
                    getattr(self.config, "contextual_model", None),
                    CONTEXT_MAX_TOKENS,
                )
                self._enricher = ContextualEnricher(
                    llm_provider=llm,
                    max_document_chars=getattr(self.config, "contextual_max_document_chars", 50000),
                    strict=self.strict,
                    store=self.store,
                )
            return self._enricher

    def contextualize(
        self, document_id: str, text: str, chunks: List[str]
    ) -> List[Tuple[str, str]]:
        """``(indexed text, context)`` per chunk; the chunk alone where no context was written.

        Raises :class:`EnrichmentFailed` under strict stages when a context
        cannot be written.
        """
        enricher = None
        try:
            enricher = self._contextual_enricher()
            # One call per chunk, several at once (never more than the model's
            # calls-in-flight cap), in chunk order.
            from lasagna.core.rate_limiter import ContentFilterRefusal

            def one(chunk: str) -> Tuple[str, bool]:
                try:
                    return enricher.context_for(text, chunk), False
                except ContentFilterRefusal:
                    return "", True  # refused by the content filter: the chunk alone

            outcomes = map_in_order(one, chunks, self._workers(enricher._llm))
            contexts = [c for c, _ in outcomes]
            refused = [i for i, (_, r) in enumerate(outcomes) if r]
            if refused:
                with self._lock:
                    self.stats["contextual_refused_chunks"].extend(
                        f"{document_id}#{i}" for i in refused
                    )
        except Exception as e:
            if self.strict:
                raise EnrichmentFailed(
                    f"Contextual enrichment failed for {document_id}: {type(e).__name__}: {e}"
                ) from e
            logger.warning(f"Contextual enrichment failed for {document_id}: {e}")
            contexts = [""] * len(chunks)
        finally:
            if enricher is not None:
                # The enricher counts every call of this ingest (documents are
                # enriched concurrently, so a per-document difference would
                # count the others' calls too).
                with self._lock:
                    self.stats["contextual_llm_calls"] = enricher.llm_calls
        out = [(f"{c}\n\n{chunk}" if c else chunk, c) for c, chunk in zip(contexts, chunks)]
        with self._lock:
            done = sum(1 for c in contexts if c)
            self.stats["contextual_chunks"] += done
            self.stats["contextual_unenriched_chunks"] += len(chunks) - done
            self.stats["contextual_requests"] += len(chunks)
        return out

    def _workers(self, llm: Any) -> int:
        from lasagna.core.rate_limiter import clamp_to_inflight

        return clamp_to_inflight(enrichment_concurrency(), llm)

    # -- RAPTOR -----------------------------------------------------------------

    def _raptor_model(self):
        with self._lock:
            if self._raptor_llm is None:
                self._raptor_llm = _chat_model(
                    "RAPTOR", getattr(self.config, "raptor_model", None), None
                )
            return self._raptor_llm

    def raptor_nodes(
        self,
        document_id: str,
        chunks: List[str],
        cluster_embedder: Any,
        chunk_embeddings: Optional[List[Any]] = None,
    ) -> List[Any]:
        """The summary nodes (level 1 and up) of the document's RAPTOR tree.

        ``cluster_embedder`` clusters the chunks and summaries; the returned
        nodes carry its embeddings, which the caller replaces when the index
        embeds with another model. A one-chunk document returns ``[]`` and is
        counted, as is a document whose tree failed when stages are not
        strict. Raises :class:`EnrichmentFailed` under strict stages.
        """
        with self._lock:
            self.stats["raptor_documents"] += 1
        if len(chunks) < 2:
            with self._lock:
                self.stats["raptor_single_chunk_documents"].append(document_id)
            return []
        builder = None
        try:
            from lasagna.retrieval.raptor import RaptorTreeBuilder

            builder = RaptorTreeBuilder(
                embedding_manager=cluster_embedder,
                llm_provider=self._raptor_model(),
                max_cluster_size=getattr(self.config, "raptor_max_cluster_size", 10),
                max_levels=getattr(self.config, "raptor_max_levels", 5),
                # Always strict inside: a failed summary is not replaced by
                # truncated passages. Serving keeps the chunks and no tree.
                strict=True,
                store=self.store,
                concurrency=self._workers(self._raptor_model()),
            )
            if chunk_embeddings is None:
                chunk_embeddings = cluster_embedder.encode_documents_batch(
                    chunks, show_progress=False
                )
            tree = builder.build(texts=chunks, embeddings=chunk_embeddings)
            nodes = [n for n in tree.all_nodes() if n.level > 0]
            if not nodes and builder.refused_levels:
                # Every summary was refused by the content filter: a recorded
                # outcome, not a failure. The document keeps its leaf chunks
                # and the refusals are counted in ``refused_summaries``.
                logger.warning(
                    f"RAPTOR: every summary for {document_id} was refused by the content "
                    f"filter; the document keeps its {len(chunks)} leaf chunks"
                )
                with self._lock:
                    self.stats["raptor_refused_documents"].append(document_id)
                return []
            if not nodes:
                raise RuntimeError(f"no summary node was written for {len(chunks)} chunks")
        except Exception as e:
            if self.strict:
                raise EnrichmentFailed(
                    f"RAPTOR tree building failed for {document_id}: {type(e).__name__}: {e}"
                ) from e
            logger.warning(f"RAPTOR tree building failed for {document_id}: {e}")
            with self._lock:
                self.stats["raptor_failed_documents"].append(document_id)
            return []
        finally:
            if builder is not None:
                with self._lock:
                    self.stats["raptor_llm_calls"] += builder.llm_calls
                    self.stats["raptor_summary_requests"] += builder.summary_requests
                    self.stats["raptor_refused_summaries"].extend(
                        f"{document_id}@level{lv}" for lv in builder.refused_levels
                    )
        nodes.sort(key=lambda n: n.level)
        with self._lock:
            self.stats["raptor_trees"] += 1
            self.stats["raptor_summary_nodes"] += len(nodes)
        return nodes

    # -- reporting --------------------------------------------------------------

    def refusals(self) -> Dict[str, Any]:
        """What the content filter refused: the ids, and their share of the requests."""
        with self._lock:
            chunks = list(self.stats["contextual_refused_chunks"])
            summaries = list(self.stats["raptor_refused_summaries"])
            requests = self.stats["contextual_requests"] + self.stats["raptor_summary_requests"]
        refused = len(chunks) + len(summaries)
        return {
            "refused_chunks": chunks,
            "refused_summaries": summaries,
            "refused": refused,
            "requests": requests,
            "refused_share": (refused / requests) if requests else 0.0,
        }

    def check_refusals(self) -> None:
        """Raise when more than ``RAG_ENRICHMENT_MAX_REFUSED_SHARE`` (0.02) of the requests
        were refused: a text set that is mostly unenriched is not the level it names."""
        r = self.refusals()
        limit = max_refused_share()
        if r["refused"] and r["refused_share"] > limit:
            raise EnrichmentFailed(
                f"the content filter refused {r['refused']} of {r['requests']} enrichment requests "
                f"({r['refused_share']:.1%}), above RAG_ENRICHMENT_MAX_REFUSED_SHARE={limit}"
            )

    def summary(self) -> Dict[str, Any]:
        """The counts, plus the cache's hits and misses when a cache is configured."""
        if self._enricher is not None:
            with self._lock:
                self.stats["contextual_llm_calls"] = self._enricher.llm_calls
        out = {k: (list(v) if isinstance(v, list) else v) for k, v in self.stats.items()}
        if self.store is not None:
            out["enrichment_cache"] = {
                "path": str(self.store.path),
                "mode": self.store.mode,
                "hits": self.store.hits - self._store_base[0],
                "misses": self.store.misses - self._store_base[1],
            }
        out["content_filter"] = self.refusals()
        return out

    def log_summary(self) -> None:
        s = self.stats
        if getattr(self.config, "enable_contextual_retrieval", False):
            logger.info(
                f"Contextual retrieval: {s['contextual_chunks']} chunks enriched, "
                f"{s['contextual_unenriched_chunks']} left without a context"
            )
        if getattr(self.config, "enable_raptor", False):
            single = len(s["raptor_single_chunk_documents"])
            failed = len(s["raptor_failed_documents"])
            line = (
                f"RAPTOR: {s['raptor_trees']} of {s['raptor_documents']} documents got a "
                f"summary tree ({s['raptor_summary_nodes']} summary nodes); {single} had one "
                f"chunk and no tree"
            )
            if failed:
                logger.warning(f"{line}; {failed} failed and have no tree")
            else:
                logger.info(line)
        if self.store is not None:
            cache = self.summary()["enrichment_cache"]
            logger.info(
                f"Enrichment cache {cache['path']}: {cache['hits']} hits, {cache['misses']} misses"
            )
