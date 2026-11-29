"""Fast corpus ingestion pipeline for evaluation experiments.

Bypasses the standard client.upload() → DocumentPipeline path to eliminate
per-document overhead (temp-file I/O, quota reservation, metadata DB writes).
Instead, chunks in-memory text directly, batches embeddings across documents,
and batch-inserts into the vector store.

3-stage pipeline:
  Stage A (chunk)  — N parallel workers via ThreadPoolExecutor
  Stage B (embed)  — 1 thread, cross-doc batching
  Stage C (insert) — 1 thread, batch insert + BM25 append

Thread safety:
  - Non-daemon threads with explicit error channel
  - Hard timeout enforcement
  - No queue.empty() flush logic — deterministic count-based triggers
"""

from __future__ import annotations

import asyncio
import contextvars
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
from loguru import logger

from ..processing.enrichment import EnrichmentFailed


# ---------------------------------------------------------------------------
# Stage A: chunk one document (stateless, thread-safe for non-semantic)
# ---------------------------------------------------------------------------


#: More failed documents than this share stops the ingest instead of
#: evaluating on what is left.
_MAX_CHUNK_FAILURE_RATE = 0.1

#: How long one document's chunking may take before it is counted as failed.
#: A guard against a chunker that hangs, not a budget: it runs from when the
#: result is first waited for, so it must never include a model load.
_CHUNK_TIMEOUT_SECONDS = 120


def _load_chunking_model(embedding_manager) -> None:
    """Load the model the chunker will embed with, before any document is timed.

    The first document to reach a semantic chunker used to load the model
    (a download on a first run, a multi-gigabyte read for bge-m3) inside its
    own time limit, so on a slow connection or a busy machine the first
    document of every corpus failed with no reason. A load that fails is left
    for the chunker to report: the manager remembers the error and each
    document fails with it, which is reported once.
    """
    if embedding_manager is None or getattr(embedding_manager, "is_loaded", True):
        return
    try:
        logger.info("Loading the embedding model for chunking")
        embedding_manager.model
    except Exception as exc:
        logger.debug(f"Embedding model did not load before chunking: {exc}")


def _describe_chunk_failure(exc: BaseException) -> str:
    """``ExcType: message``, and for a timeout which limit was hit.

    A timeout's message is empty, so the log used to read "Chunking failed for
    doc_...: " with nothing after the colon.
    """
    if isinstance(exc, (TimeoutError, FutureTimeoutError)):
        return (
            f"{type(exc).__name__}: chunking took longer than {_CHUNK_TIMEOUT_SECONDS} s "
            "for this one document (the machine may be busy, or the chunker is stuck)"
        )
    return f"{type(exc).__name__}: {exc}"


def _chunk_one_doc(
    corpus_id: str,
    text: str,
    valid_id: str,
    session_id: str,
    filename: str,
    config,
    embedding_manager=None,
    chunker=None,
    pending_graphs: Optional[Dict[str, Any]] = None,
    enrichment=None,
    index_embedder=None,
) -> Tuple[str, List[Dict[str, Any]], Optional[List[Dict[str, Any]]]]:
    """Chunk one document from in-memory text.

    ``chunker`` is the arm's chunker component, when it named one; otherwise
    the built-in dispatch on the config's chunking settings runs.
    ``enrichment`` is the ingest's :class:`~lasagna.processing.enrichment.IngestEnrichment`
    (made here when contextual retrieval or RAPTOR is on and none is given).
    ``index_embedder`` is the arm's embedder component, when it named one:
    RAPTOR summaries are then left for it to embed.

    Returns:
        (valid_id, child_chunks, parent_chunks_or_None)
        where child_chunks is a list of dicts with keys:
        content, document_id, session_id, filename, metadata, chunk_index,
        start_char, end_char
    """
    from ..processing.chunker.semantic import chunk_document

    enable_hierarchical = getattr(config, "enable_hierarchical", False)
    if chunker is not None:
        # The component owns the split; hierarchical parents are the built-in
        # chunker's feature, not layered on top of someone else's algorithm.
        enable_hierarchical = False
        result = [
            (
                c.content,
                {
                    **(c.metadata or {}),
                    "chunk_index": i,
                    "start_char": c.start_char,
                    "end_char": c.end_char,
                },
            )
            for i, c in enumerate(chunker.chunk(text))
        ]
    else:
        result = chunk_document(
            text=text,
            document_id=valid_id,
            session_id=session_id,
            filename=filename,
            embedding_manager=embedding_manager,
            config=config,
            return_parents=enable_hierarchical,
        )

    if enable_hierarchical and isinstance(result, tuple):
        child_tuples, parent_dicts = result
    else:
        child_tuples = result if not isinstance(result, tuple) else result
        parent_dicts = None

    # Convert (text, metadata) tuples to chunk dicts
    chunk_dicts = []
    for idx, (content, metadata) in enumerate(child_tuples):
        chunk_dicts.append(
            {
                "content": content,
                "document_id": valid_id,
                "session_id": session_id,
                "filename": filename,
                "metadata": metadata,
                "chunk_index": idx,
                "start_char": metadata.get("start_char", 0),
                "end_char": metadata.get("end_char", len(content)),
            }
        )

    # --- Optional enrichment features (run per-doc in Stage A) ---

    needs_enrichment = getattr(config, "enable_contextual_retrieval", False) or getattr(
        config, "enable_raptor", False
    )
    if needs_enrichment and enrichment is None:
        from ..processing.enrichment import IngestEnrichment

        enrichment = IngestEnrichment(config)

    # Contextual retrieval: the context is part of the indexed text, so the
    # dense embedding, BM25 and SPLADE all see it. Raises EnrichmentFailed
    # under strict stages.
    if getattr(config, "enable_contextual_retrieval", False) and text:
        enriched = enrichment.contextualize(valid_id, text, [c["content"] for c in chunk_dicts])
        for chunk, (content, context) in zip(chunk_dicts, enriched):
            chunk["content"] = content
            if context:
                chunk["metadata"] = {**chunk["metadata"], "context": context}

    # GraphRAG entity extraction
    if getattr(config, "enable_graph_retrieval", False):
        try:
            from ..retrieval.graph.entity_extractor import extract_graph
            from ..retrieval.graph.graph_store import index_document_graph

            found = extract_graph([c["content"] for c in chunk_dicts], config)
            chunk_ids = [f"{valid_id}_chunk_{idx}" for idx in range(len(found.extractions))]
            if pending_graphs is not None:
                # Written once the document is ingested and registered, so a
                # document that fails later leaves no graph behind.
                pending_graphs[valid_id] = (found, chunk_ids)
            else:
                # Note: encode_document uses _encode_lock, which is why
                # enable_graph_retrieval forces workers=1.
                index_document_graph(
                    session_id,
                    config.collection_name,
                    valid_id,
                    found.extractions,
                    chunk_ids,
                    embedding_manager.encode_document,
                    extraction_model=found.model,
                    complete=found.complete,
                    unparsed_chunks=found.unparsed,
                )
        except Exception as e:
            logger.warning(f"GraphRAG extraction failed for {valid_id}: {e}")

    # RAPTOR: a summary tree per document (runs embedding internally, so
    # workers=1). The tree is clustered with raptor_cluster_embedding_model
    # (else the chunking embedder), so its summaries do not depend on the
    # retrieval embedder when one is set. Raises EnrichmentFailed under strict.
    if getattr(config, "enable_raptor", False):
        from ..processing.chunker.semantic import raptor_cluster_embedding_manager

        cluster_embedder = raptor_cluster_embedding_manager(config, embedding_manager)
        nodes = enrichment.raptor_nodes(
            valid_id, [c["content"] for c in chunk_dicts], cluster_embedder
        )
        # Summary vectors come from the model that embeds the leaves: the
        # clustering model's are kept only when it is that model.
        keep_vectors = cluster_embedder is embedding_manager and index_embedder is None
        for node in nodes:
            raptor_idx = len(chunk_dicts)
            raptor_chunk = {
                "content": node.text,
                "document_id": valid_id,
                "session_id": session_id,
                "filename": filename,
                "metadata": {
                    "document_id": valid_id,
                    "session_id": session_id,
                    "filename": filename,
                    "raptor_level": node.level,
                    "raptor_node_id": node.node_id,
                    "raptor_children": len(node.children),
                },
                "chunk_index": raptor_idx,
                "start_char": 0,
                "end_char": len(node.text),
            }
            if keep_vectors:
                raptor_chunk["_raptor_embedding"] = node.embedding  # pre-computed
            chunk_dicts.append(raptor_chunk)

    return valid_id, chunk_dicts, parent_dicts


# ---------------------------------------------------------------------------
# Stage B: single-threaded cross-doc embedding
# ---------------------------------------------------------------------------


class _Progress:
    """Periodic "N/M documents, ETA" lines while a corpus is embedded.

    A 5,000-document corpus takes half an hour on CPU, and it used to print
    nothing at the default log level for all of it, so healthy runs were
    killed -- and an interrupted run is the one that leaves a store behind.
    Tagged ``progress`` so the CLI shows it under its warnings-only default.
    """

    def __init__(self, total: int, every_s: float = 30.0):
        self.total, self.every_s = total, every_s
        self.t0 = self.last = time.perf_counter()

    def update(self, done: int) -> None:
        now = time.perf_counter()
        if now - self.last < self.every_s and done < self.total:
            return
        self.last = now
        elapsed = now - self.t0
        rate = done / elapsed if elapsed > 0 else 0.0
        eta = (self.total - done) / rate if rate > 0 else 0.0
        logger.bind(progress=True).info(
            f"Ingesting corpus: {done}/{self.total} documents embedded "
            f"({rate * 60:.0f}/min, about {eta / 60:.0f} min left)"
            if done < self.total
            else f"Ingesting corpus: {done}/{self.total} documents embedded in "
            + (f"{elapsed / 60:.1f} min" if elapsed >= 60 else f"{elapsed:.1f} s")
        )


def _embed_stage(
    chunk_queue: queue.Queue,
    insert_queue: queue.Queue,
    embedding_manager,
    embed_batch_size: int,
    total_docs: int,
    enable_late_chunking: bool,
    enable_sparse: bool,
    max_content_length: int,
    embedder=None,
):
    """Drain chunk_queue, batch-embed cross-doc, push to insert_queue."""
    pending_chunks: List[Dict[str, Any]] = []
    docs_processed = 0
    cut = 0
    progress = _Progress(total_docs)

    while docs_processed < total_docs:
        item = chunk_queue.get()
        doc_id, chunks, full_text = item
        docs_processed += 1

        # Assign chunk_id here (sequential per doc, after all enrichment)
        for idx, chunk in enumerate(chunks):
            if "chunk_index" in chunk:
                chunk["chunk_id"] = f"{chunk['document_id']}_chunk_{chunk['chunk_index']}"
            else:
                chunk["chunk_id"] = f"{chunk['document_id']}_chunk_{idx}"
            # Truncate content
            if len(chunk["content"]) > max_content_length:
                cut += 1
            chunk["content"] = chunk["content"][:max_content_length]

        # Store full_text for late_chunking
        if enable_late_chunking and full_text:
            for chunk in chunks:
                chunk["_full_text"] = full_text

        pending_chunks.extend(chunks)

        # Flush on size threshold or last doc
        if len(pending_chunks) >= embed_batch_size or docs_processed == total_docs:
            _embed_and_forward(
                pending_chunks,
                embedding_manager,
                insert_queue,
                enable_late_chunking,
                enable_sparse,
                embedder=embedder,
            )
            pending_chunks = []
            progress.update(docs_processed)

    # Final flush (in case of rounding)
    if pending_chunks:
        _embed_and_forward(
            pending_chunks,
            embedding_manager,
            insert_queue,
            enable_late_chunking,
            enable_sparse,
            embedder=embedder,
        )
    if cut:
        # The cut text is what gets embedded and indexed, so a chunker asked
        # for whole documents measured their first max_content_length
        # characters, and nothing said so.
        logger.warning(
            f"{cut} chunks were longer than max_content_length={max_content_length} "
            f"characters and were cut to it before embedding and indexing. Raise "
            f"max_content_length to keep whole chunks."
        )
    insert_queue.put(None)  # sentinel


def _embed_and_forward(
    chunks: List[Dict[str, Any]],
    embedding_manager,
    insert_queue: queue.Queue,
    enable_late_chunking: bool,
    enable_sparse: bool,
    embedder=None,
):
    """Embed a batch of chunks and push to insert_queue.

    ``embedder`` is the arm's embedder component, when it named one: the
    corpus is embedded by the same model that embeds the queries.
    """
    if not chunks:
        return

    # Separate chunks with pre-computed embeddings (RAPTOR nodes)
    need_embedding = []
    precomputed = []
    for chunk in chunks:
        if "_raptor_embedding" in chunk:
            precomputed.append(chunk)
        else:
            need_embedding.append(chunk)

    # Embed chunks that need it
    if need_embedding:
        texts = [c["content"] for c in need_embedding]
        if embedder is not None:
            vectors = np.asarray(embedder.encode(list(texts)), dtype=np.float32)
            for chunk, emb in zip(need_embedding, vectors):
                chunk["embedding"] = emb
        elif enable_late_chunking and need_embedding[0].get("_full_text"):
            # Group by document for late chunking
            doc_groups: Dict[str, List[Dict[str, Any]]] = {}
            for chunk in need_embedding:
                did = chunk["document_id"]
                doc_groups.setdefault(did, []).append(chunk)
            for did, group in doc_groups.items():
                full_text = group[0].get("_full_text", "")
                group_texts = [c["content"] for c in group]
                embeddings = embedding_manager.encode_documents_late_chunking(
                    full_text=full_text,
                    chunk_texts=group_texts,
                )
                for chunk, emb in zip(group, embeddings):
                    chunk["embedding"] = emb
        else:
            embeddings = embedding_manager.encode_documents_batch(
                texts,
                show_progress=False,
            )
            for chunk, emb in zip(need_embedding, embeddings):
                chunk["embedding"] = emb

    # Assign pre-computed embeddings
    for chunk in precomputed:
        chunk["embedding"] = chunk.pop("_raptor_embedding")

    # Sparse tokens (OpenSearch)
    if enable_sparse:
        try:
            all_texts = [c["content"] for c in chunks]
            sparse_results = embedding_manager.encode_sparse(all_texts)
            if sparse_results:
                for chunk, sparse in zip(chunks, sparse_results):
                    chunk["sparse_tokens"] = sparse
        except Exception as e:
            logger.debug(f"Sparse token generation skipped: {e}")

    # Clean up internal fields before forwarding
    for chunk in chunks:
        chunk.pop("_full_text", None)

    insert_queue.put(list(chunks))


# ---------------------------------------------------------------------------
# Stage C: single-threaded batch insert
# ---------------------------------------------------------------------------


def _insert_stage(
    insert_queue: queue.Queue,
    resolved_backend,
    collection_name: str,
    insert_batch_size: int,
    hybrid_searcher,
    session_id: str,
    enable_hybrid: bool,
    partition_key: Optional[str],
) -> Tuple[int, Set[str]]:
    """Drain insert_queue, batch-insert into vector store.

    Returns:
        (total_chunks_inserted, set_of_ingested_doc_ids)
    """
    pending: List[Dict[str, Any]] = []
    total_inserted = 0
    ingested_doc_ids: Set[str] = set()

    while True:
        batch = insert_queue.get()
        if batch is None:  # sentinel
            break
        pending.extend(batch)
        if len(pending) >= insert_batch_size:
            n = _flush_insert(
                pending,
                resolved_backend,
                collection_name,
                hybrid_searcher,
                session_id,
                enable_hybrid,
                partition_key,
            )
            total_inserted += n
            for chunk in pending:
                ingested_doc_ids.add(chunk["document_id"])
            pending = []

    # Final flush
    if pending:
        n = _flush_insert(
            pending,
            resolved_backend,
            collection_name,
            hybrid_searcher,
            session_id,
            enable_hybrid,
            partition_key,
        )
        total_inserted += n
        for chunk in pending:
            ingested_doc_ids.add(chunk["document_id"])

    return total_inserted, ingested_doc_ids


def _flush_insert(
    chunks: List[Dict[str, Any]],
    resolved_backend,
    collection_name: str,
    hybrid_searcher,
    session_id: str,
    enable_hybrid: bool,
    partition_key: Optional[str],
) -> int:
    """Prepare and insert a batch of chunks into the vector store."""
    if not chunks:
        return 0

    # Build insert payload (exact parity with _document_pipeline.py:570-579)
    batch_data = []
    bm25_docs = []
    for chunk in chunks:
        embedding = chunk["embedding"]
        if isinstance(embedding, np.ndarray):
            embedding = embedding.tolist()

        insert_doc = {
            "chunk_id": chunk["chunk_id"],
            "document_id": chunk["document_id"],
            "session_id": chunk.get("session_id", session_id),
            "content": chunk["content"],
            "embedding": embedding,
            "metadata": chunk.get("metadata", {}),
        }
        # The column and metadata["session_id"] must name the same session:
        # search filters on the column, and a chunker's own metadata must not
        # move a chunk into another session.
        insert_doc["metadata"]["session_id"] = insert_doc["session_id"]

        # Optional sparse tokens
        if "sparse_tokens" in chunk and chunk["sparse_tokens"]:
            insert_doc["sparse_tokens"] = chunk["sparse_tokens"]

        batch_data.append(insert_doc)

        bm25_docs.append(
            {
                "chunk_id": chunk["chunk_id"],
                "document_id": chunk["document_id"],
                "content": chunk["content"],
                "metadata": chunk.get("metadata", {}),
            }
        )

    # Vector store insert
    insert_kwargs = {
        "collection_name": collection_name,
        "data": batch_data,
    }
    if partition_key:
        insert_kwargs["partition_key"] = partition_key
    resolved_backend.insert(**insert_kwargs)

    # BM25 append (deferred build)
    if enable_hybrid and hybrid_searcher:
        hybrid_searcher.index_chunks(
            bm25_docs, session_id, build_now=False, collection_name=collection_name
        )

    return len(batch_data)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def _store_pending_graphs(pending, ingested_ids, session_id, config, embedding_manager) -> int:
    """Store the extracted graph of each ingested document; logged, never raised."""
    from ..retrieval.graph.graph_store import index_document_graph

    stored = 0
    for doc_id in ingested_ids:
        found = pending.get(doc_id)
        if found is None:
            continue
        extraction, chunk_ids = found
        try:
            index_document_graph(
                session_id,
                config.collection_name,
                doc_id,
                extraction.extractions,
                chunk_ids,
                embedding_manager.encode_document,
                extraction_model=extraction.model,
                complete=extraction.complete,
                unparsed_chunks=extraction.unparsed,
            )
            stored += 1
        except Exception as e:
            logger.warning(f"GraphRAG: the graph of {doc_id} was not stored: {e}")
    return stored


def _wait_until_searchable(
    resolved_backend, collection_name: str, session_id: str, partition_key: Optional[str]
) -> None:
    """Wait until a search sees the session's new chunks; logged, never raised."""
    wait = getattr(resolved_backend, "wait_until_searchable", None)
    if wait is None:  # a store that does not derive from VectorStoreAdapter
        return
    from ..vector_backends.filters import FilterExpression

    try:
        wait(
            collection_name,
            FilterExpression.eq("session_id", session_id),
            partition_key=partition_key,
        )
    except Exception as exc:  # noqa: BLE001 - logged; the corpus census after ingest reads fresh too
        logger.warning(
            f"Could not confirm that a search sees the corpus just ingested for {session_id} "
            f"({type(exc).__name__}: {exc}); the first queries may miss its newest chunks."
        )


def _embedder_facts(embedding_manager: Any) -> Dict[str, Any]:
    """The index's embedder as it ran: model, size, input cap and prefixes.

    ``max_seq_length`` is the tokens each input was cut at: the loaded model's
    own limit, or ``embedding_max_seq_length`` where that cap is set.
    """
    model = getattr(embedding_manager, "_model", None)
    cap = None
    try:
        cap = embedding_manager._max_seq_length()
    except Exception:  # noqa: BLE001 - an embedder without the cap reports its own limit
        cap = None
    own = getattr(model, "max_seq_length", None)
    effective = min(x for x in (cap, own) if x) if (cap or own) else None
    return {
        "model": getattr(embedding_manager, "model_name", None),
        "dim": getattr(embedding_manager, "dimension", None),
        "max_seq_length": effective,
        "query_prefix": getattr(embedding_manager, "query_prefix", None),
        "document_prefix": getattr(embedding_manager, "document_prefix", None),
    }


def _chunking_facts(config: Any, chunker: Any = None) -> Dict[str, Any]:
    """The chunker the index was built with (a level that cannot run raises under strict)."""
    return {
        "strategy": getattr(config, "chunking_strategy", None),
        "component": getattr(chunker, "name", None)
        or (type(chunker).__name__ if chunker else None),
        "chunk_size": getattr(config, "chunk_size", None),
        "chunk_unit": getattr(config, "chunk_unit", None),
        "window_size": getattr(config, "window_size", None),
        "hierarchical": bool(getattr(config, "enable_hierarchical", False)),
        "semantic_boundary_model": getattr(config, "semantic_chunking_embedding_model", None),
        "raptor_cluster_model": (
            getattr(config, "raptor_cluster_embedding_model", None)
            or getattr(config, "semantic_chunking_embedding_model", None)
        ),
        "preserve_headers": getattr(config, "preserve_headers", None),
        "preserve_tables": getattr(config, "preserve_tables", None),
    }


async def fast_ingest_corpus(
    corpus: Dict[str, str],
    corpus_to_valid: Dict[str, str],
    ready_ids: Set[str],
    session_id: str,
    config,
    backend,
    chunker=None,
    embedder=None,
    stats: Optional[Dict[str, Any]] = None,
) -> Tuple[int, Set[str], Set[str]]:
    """3-stage fast corpus ingestion pipeline.

    Args:
        corpus: corpus_id → full text
        corpus_to_valid: corpus_id → valid_id (document_id for vector store)
        ready_ids: doc IDs already indexed (skip these)
        session_id: shared session ID for this corpus
        config: RAGConfig (with session applied)
        backend: RAGBackend instance
        chunker: The arm's chunker component, or None for the built-in.
        embedder: The arm's embedder component, or None for the built-in.
        stats: When given, filled with the ingest's counts: documents_chunked,
            documents_failed, chunks and chunks_per_document (min, mean, max;
            RAPTOR summary nodes not counted), ``embedding`` (model, size,
            input cap, prefixes) and ``chunking`` (the chunker's settings),
            plus, with contextual retrieval or RAPTOR on,
            ``IngestEnrichment.summary()`` (LLM calls, contexts written,
            RAPTOR trees and the documents without one, cache hits and
            misses).

    Returns:
        (total_chunks_inserted, ingested_doc_ids, error_doc_ids)
    """
    # --- Setup (once, before threads) ---
    # This config's embedder, held locally (tasks can ingest concurrently).
    embedding_manager = backend._collection_manager.embedder_for(config)

    resolved_backend = backend._collection_manager.resolve_backend(session_id)

    from ..core import tenant
    from ..core.config import rag_config

    # Search reads only the session's partition under tenant_isolation =
    # "partition", so chunks inserted anywhere else are invisible to it. This
    # used to import from a module that does not define the function and treat
    # the ImportError as "no partition": benchmark chunks went to the default
    # partition and retrieval returned nothing, with no error. Same handling as
    # the upload path (api/_document_pipeline.py).
    tenant_mgr = tenant.get_tenant_manager()
    partition_key = tenant_mgr.resolve_partition_key(session_id)
    if partition_key:
        try:
            tenant_mgr.ensure_partition(resolved_backend, config.collection_name, partition_key)
        except Exception as e:
            raise ValueError(f"Failed to create partition for session {session_id}: {e}") from e

    enable_late_chunking = getattr(config, "enable_late_chunking", False)
    enable_hybrid = getattr(config, "enable_hybrid_search", True)
    enable_sparse = (
        hasattr(resolved_backend, "backend_name") and resolved_backend.backend_name == "opensearch"
    )
    max_content_length = getattr(config, "max_content_length", 4000)

    # Determine worker count
    _uses_llm_features = (
        getattr(config, "enable_contextual_retrieval", False)
        or getattr(config, "enable_graph_retrieval", False)
        or getattr(config, "enable_raptor", False)
    )
    chunking_strategy = getattr(config, "chunking_strategy", "fixed")
    from ..processing.chunker.semantic import chunker_needs_embeddings

    _uses_semantic = chunker_needs_embeddings(config)
    # One worker for a component: nothing says a researcher's chunker is
    # thread-safe, and a deterministic corpus matters more than speed here.
    n_workers = (
        1
        if (_uses_semantic or _uses_llm_features or chunker is not None)
        else rag_config.ingest_extract_workers
    )
    # Contextual retrieval and RAPTOR alone: documents are enriched several at
    # once (the enricher is thread-safe and each document's chunks run on a pool
    # of their own), never more than the enrichment model's calls-in-flight cap.
    # Results are still taken in document order.
    _enrichment_only = (
        getattr(config, "enable_contextual_retrieval", False)
        or getattr(config, "enable_raptor", False)
    ) and not (
        _uses_semantic or getattr(config, "enable_graph_retrieval", False) or chunker is not None
    )
    if _enrichment_only:
        from lasagna.core.rate_limiter import clamp_to_inflight
        from lasagna.processing.enrichment import enrichment_concurrency

        _model = getattr(config, "contextual_model", None) or getattr(config, "raptor_model", None)
        n_workers = clamp_to_inflight(min(8, enrichment_concurrency()), _model)
    embed_batch_size = rag_config.ingest_embed_batch_size
    insert_batch_size = rag_config.ingest_insert_batch_size

    # Build doc list (skip already-indexed)
    docs_to_ingest = [
        (cid, text, corpus_to_valid[cid])
        for cid, text in corpus.items()
        if corpus_to_valid[cid] not in ready_ids
    ]
    total_docs = len(docs_to_ingest)

    if total_docs == 0:
        return 0, set(), set()

    enrichment = None
    if getattr(config, "enable_contextual_retrieval", False) or getattr(
        config, "enable_raptor", False
    ):
        from ..processing.enrichment import IngestEnrichment

        # Made here, in the caller's context: strict stages are read now.
        enrichment = IngestEnrichment(config)

    logger.info(
        f"Fast ingest: {total_docs} docs, workers={n_workers}, "
        f"embed_batch={embed_batch_size}, insert_batch={insert_batch_size}, "
        f"strategy={chunking_strategy}"
    )

    # --- Pipeline execution (blocking, wrapped in asyncio.to_thread) ---
    def _run_pipeline() -> Tuple[int, Set[str], Set[str]]:
        chunk_queue: queue.Queue = queue.Queue(maxsize=max(n_workers * 2, 4))
        insert_queue: queue.Queue = queue.Queue(maxsize=32)
        error_channel: queue.Queue = queue.Queue()
        error_doc_ids: Set[str] = set()
        all_parent_chunks: List[Dict[str, Any]] = []
        parent_chunks_lock = threading.Lock()

        # Wrap stages with error handling
        def _embed_safe():
            try:
                _embed_stage(
                    chunk_queue,
                    insert_queue,
                    embedding_manager,
                    embed_batch_size,
                    total_docs,
                    enable_late_chunking,
                    enable_sparse,
                    max_content_length,
                    embedder=embedder,
                )
            except Exception as exc:
                error_channel.put(("embed", exc))
                insert_queue.put(None)  # unblock C

        insert_result = [0, set()]  # [total_chunks, ingested_doc_ids]

        def _insert_safe():
            try:
                total, doc_ids = _insert_stage(
                    insert_queue,
                    resolved_backend,
                    config.collection_name,
                    insert_batch_size,
                    backend.hybrid_searcher,
                    session_id,
                    enable_hybrid,
                    partition_key,
                )
                insert_result[0] = total
                insert_result[1] = doc_ids
            except Exception as exc:
                error_channel.put(("insert", exc))

        # Start B and C (non-daemon)
        # Each thread runs in a copy of this context, so an evaluation's strict
        # stages reach model loads and enrichment there too (threads do not
        # inherit context variables on their own).
        embed_thread = threading.Thread(
            target=contextvars.copy_context().run, args=(_embed_safe,), name="ingest-embed"
        )
        insert_thread = threading.Thread(
            target=contextvars.copy_context().run, args=(_insert_safe,), name="ingest-insert"
        )
        embed_thread.start()
        insert_thread.start()

        # Stage A: parallel chunking
        if _uses_semantic or _uses_llm_features:
            _load_chunking_model(embedding_manager)
        if _uses_semantic or getattr(config, "enable_raptor", False):
            from ..processing.chunker.semantic import chunking_embedding_manager

            # A fixed chunking model (semantic_chunking_embedding_model) of its own.
            chunk_model = chunking_embedding_manager(config, embedding_manager)
            if chunk_model is not embedding_manager:
                _load_chunking_model(chunk_model)
        t0 = time.perf_counter()
        first_chunk_error = ""
        chunk_errors_seen: Dict[str, int] = {}
        #: Documents with nothing to index: not ingested, but no chunker failure.
        empty_doc_ids: Set[str] = set()
        #: valid_id -> (extractions, chunk ids), stored once the document is in
        pending_graphs: Dict[str, Any] = {}
        fatal: Optional[BaseException] = None
        enrichment_failed = threading.Event()
        #: Chunks per chunked document, RAPTOR summary nodes not counted.
        chunk_counts: List[int] = []

        def _until_enrichment_fails(*args):
            # Queued documents are not started once one has failed enrichment
            # under strict stages: their LLM calls would be wasted.
            if enrichment_failed.is_set():
                raise EnrichmentFailed("skipped: an earlier document failed enrichment")
            try:
                return _chunk_one_doc(*args)
            except EnrichmentFailed:
                enrichment_failed.set()
                raise

        with ThreadPoolExecutor(max_workers=n_workers, thread_name_prefix="ingest-chunk") as pool:
            futures = []
            for corpus_id, text, valid_id in docs_to_ingest:
                fut = pool.submit(
                    contextvars.copy_context().run,
                    _until_enrichment_fails,
                    corpus_id,
                    text,
                    valid_id,
                    session_id,
                    f"{valid_id}.txt",
                    config,
                    embedding_manager if (_uses_semantic or _uses_llm_features) else None,
                    chunker,
                    pending_graphs,
                    enrichment,
                    embedder,
                )
                futures.append((valid_id, text, fut))

            for i, (valid_id, text, fut) in enumerate(futures):
                if fatal is not None:
                    # Stop spending LLM calls; Stage B still counts the document.
                    fut.cancel()
                    error_doc_ids.add(valid_id)
                    chunk_queue.put((valid_id, [], None))
                    continue
                try:
                    # No limit while an LLM enriches the document: a long
                    # document's contexts behind a rate limit take minutes,
                    # and the client has its own timeouts.
                    doc_id, chunks, parent_chunks = fut.result(
                        timeout=None if enrichment is not None else _CHUNK_TIMEOUT_SECONDS
                    )
                    # Accumulate parent chunks
                    if parent_chunks:
                        with parent_chunks_lock:
                            all_parent_chunks.extend(parent_chunks)
                    # Push to embed stage (include full_text for late_chunking)
                    full_text = text if enable_late_chunking else None
                    chunk_counts.append(
                        sum(1 for c in chunks if "raptor_level" not in c.get("metadata", {}))
                    )
                    if not chunks:
                        # Nothing to index (an empty document): it never reaches
                        # the vector store, so it is not ingested. Returned with
                        # the failed documents, it goes in the allowlist, and a
                        # later run reuses the corpus instead of finding it
                        # "partial" and ingesting all of it again.
                        if not empty_doc_ids:
                            logger.warning(
                                f"No chunks for {valid_id}: the document has no text to index"
                            )
                        empty_doc_ids.add(valid_id)
                    chunk_queue.put((doc_id, chunks, full_text))
                except EnrichmentFailed as exc:
                    # Strict stages: an enrichment that cannot run fails the
                    # ingest, not one document among many.
                    fatal = exc
                    error_doc_ids.add(valid_id)
                    chunk_queue.put((valid_id, [], None))
                except Exception as exc:
                    # One line per distinct error: a model that cannot load
                    # fails every document the same way, and the same message
                    # printed once per document buried everything else.
                    reason = _describe_chunk_failure(exc)
                    if reason not in chunk_errors_seen:
                        logger.warning(f"Chunking failed for {valid_id}: {reason}")
                    chunk_errors_seen[reason] = chunk_errors_seen.get(reason, 0) + 1
                    first_chunk_error = first_chunk_error or reason
                    error_doc_ids.add(valid_id)
                    # Push empty to keep doc count accurate for Stage B
                    chunk_queue.put((valid_id, [], None))

                if (i + 1) % 500 == 0:
                    elapsed = time.perf_counter() - t0
                    rate = (i + 1) / elapsed * 60 if elapsed > 0 else 0
                    logger.info(f"  Chunking progress: {i + 1}/{total_docs} ({rate:.0f} docs/min)")

        for count in chunk_errors_seen.values():
            if count > 1:
                logger.warning(f"Chunking failed the same way for {count - 1} more document(s)")
        # Wait for pipeline to drain
        embed_thread.join(timeout=600)
        insert_thread.join(timeout=600)

        # Check for failures
        if embed_thread.is_alive() or insert_thread.is_alive():
            raise RuntimeError(
                "Fast ingest pipeline timed out: threads still alive "
                f"(embed={embed_thread.is_alive()}, insert={insert_thread.is_alive()})"
            )

        if stats is not None:
            stats.update(
                documents_chunked=len(chunk_counts),
                documents_failed=len(error_doc_ids),
                documents_empty=len(empty_doc_ids),
                chunks=sum(chunk_counts),
                chunks_per_document={
                    "min": min(chunk_counts, default=0),
                    "mean": sum(chunk_counts) / len(chunk_counts) if chunk_counts else 0.0,
                    "max": max(chunk_counts, default=0),
                },
                embedding=_embedder_facts(embedding_manager),
                chunking=_chunking_facts(config, chunker),
            )
        if enrichment is not None:
            enrichment.log_summary()
            if stats is not None:
                stats.update(enrichment.summary())
            refused = enrichment.refusals()
            if refused["refused"]:
                logger.warning(
                    f"The content filter refused {refused['refused']} of {refused['requests']} "
                    f"enrichment requests ({refused['refused_share']:.2%}); they are kept unenriched"
                )
                if fatal is None and getattr(enrichment, "strict", False):
                    try:
                        enrichment.check_refusals()
                    except Exception as exc:  # EnrichmentFailed: above the share allowed
                        fatal = exc

        if fatal is not None:
            raise fatal

        if not error_channel.empty():
            stage, exc = error_channel.get()
            raise RuntimeError(f"Fast ingest pipeline failed in {stage} stage: {exc}") from exc

        if len(error_doc_ids) > _MAX_CHUNK_FAILURE_RATE * total_docs:
            # A chunker that fails on most documents leaves a corpus that
            # scores near zero, and the number would read as the method's.
            raise RuntimeError(
                f"Chunking failed for {len(error_doc_ids)} of {total_docs} documents "
                f"(first: {first_chunk_error})"
            )

        # Ready means a search finds them: on a Milvus server a search sent
        # right after the insert can miss new rows (see
        # VectorStoreAdapter.wait_until_searchable). Once per corpus.
        if insert_result[1]:
            _wait_until_searchable(
                resolved_backend, config.collection_name, session_id, partition_key
            )

        # Register the documents themselves.
        #
        # Without this, chunks land in the vector store with no corresponding
        # row in the metadata database, and every retrieved chunk is discarded
        # when the search orchestrator tries to attach its parent document. The
        # symptom is a benchmark that reports ndcg@10 = 0.0 while retrieval,
        # reranking and MMR have all worked correctly -- a plausible, entirely
        # wrong zero, and the hardest kind of failure to notice.
        if ingested_ids := insert_result[1]:
            try:
                from ..core.database import get_rag_database

                rag_db = get_rag_database()
                now = datetime.now(timezone.utc).isoformat()
                registered = 0
                for doc_id in ingested_ids:
                    ok = rag_db.save_document(
                        {
                            "document_id": doc_id,
                            "session_id": session_id,
                            # Benchmark corpora are in-memory strings, never
                            # files on disk; the id is the only honest name.
                            "filename": f"{doc_id}.txt",
                            "file_size": 0,
                            "file_type": "txt",
                            "status": "ready",
                            "chunks_count": 0,
                            "upload_date": now,
                        },
                        file_path="",
                        collection_name=getattr(config, "collection_name", None),
                    )
                    registered += bool(ok)
                logger.info(f"Registered {registered}/{len(ingested_ids)} benchmark documents")
                if getattr(config, "enable_graph_retrieval", False):
                    # Only the documents that made it in get their part of the
                    # graph, then one change tells every process that loaded
                    # the session's graph to load it again, as an upload's does.
                    _store_pending_graphs(
                        pending_graphs, ingested_ids, session_id, config, embedding_manager
                    )
                    try:
                        rag_db.bump_content_generation(session_id)
                    except Exception as bump_error:
                        logger.warning(
                            f"Other processes may keep an older graph of {session_id}: "
                            f"the session's content generation was not bumped ({bump_error})"
                        )
                if registered != len(ingested_ids):
                    logger.error(
                        f"Only {registered} of {len(ingested_ids)} documents registered; "
                        f"searches will silently drop results for the rest"
                    )
            except Exception as e:
                # Loud: this is the difference between real metrics and zeros.
                logger.error(
                    f"Failed to register ingested documents ({e}). Retrieval will "
                    f"return no results for this corpus."
                )

        # Parent chunks for hierarchical retrieval. After the documents are
        # registered: each parent row references its document, and saving them
        # first failed every time on the foreign key, so parent retrieval and
        # auto-merge silently had no parents in any benchmark run.
        if all_parent_chunks:
            try:
                from ..core.database import get_rag_database

                rag_db = get_rag_database()
                parent_count = rag_db.save_parent_chunks(all_parent_chunks)
                logger.info(f"Saved {parent_count} parent chunks for hierarchical retrieval")
            except Exception as e:
                logger.error(f"Failed to save parent chunks: {e}")

        elapsed = time.perf_counter() - t0
        rate = total_docs / elapsed * 60 if elapsed > 0 else 0
        logger.info(
            f"Fast ingest pipeline complete: {insert_result[0]} chunks from "
            f"{total_docs} docs in {elapsed:.1f}s ({rate:.0f} docs/min), "
            f"{len(error_doc_ids)} errors"
        )

        return insert_result[0], insert_result[1] - empty_doc_ids, error_doc_ids | empty_doc_ids

    # Run blocking pipeline in a thread to avoid stalling the event loop
    total_chunks, ingested_ids, error_ids = await asyncio.to_thread(_run_pipeline)
    return total_chunks, ingested_ids, error_ids
