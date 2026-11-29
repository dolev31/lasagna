"""SPLADE on the embedders' device, encoded once per passage set; cross-encoders in one pass.

A GPU smoke found SPLADE encoding on the CPU (it never moved its model) and
the cross-encoders scoring 20 candidates in two forward passes (a batch size
of 16). Both are fixed without changing a number: SPLADE's weights equal the
old loop's within floating-point noise, and the rankings are the same.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from lasagna.retrieval.search import hybrid, splade_cache
from lasagna.retrieval.search.hybrid import SPLADESparseEncoder


def _cached(name):
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache(name, "config.json"), str)


SPLADE = "naver/splade-cocondenser-ensembledistil"
TEXTS = [
    "The Seine flows through Paris and empties into the English Channel at Le Havre.",
    "Marie Curie won the Nobel Prize in Physics in 1903.",
    "Warsaw is the capital of Poland and lies on the Vistula.",
    "Basel lies on the Rhine where Switzerland, France and Germany meet. " * 3,
    "Ulm.",
    "Rivers in Europe drain to the Atlantic, the North Sea, the Baltic and the Black Sea.",
]


def _old_encode(encoder, texts, batch_size=8):
    """The encoding loop before this change (CPU, no_grad, batches in text order)."""
    import torch

    out = []
    for start in range(0, len(texts), batch_size):
        inputs = encoder._tokenizer(
            list(texts[start : start + batch_size]),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=encoder.MAX_LENGTH,
        )
        with torch.no_grad():
            logits = encoder._model(**inputs).logits
        mask = inputs["attention_mask"].unsqueeze(-1).to(logits.dtype)
        weights = (torch.log1p(torch.relu(logits)) * mask).max(dim=1).values
        for row in weights:
            ids = torch.nonzero(row > 0).squeeze(-1)
            out.append((ids.numpy().astype(np.int64), row[ids].float().numpy().astype(np.float32)))
    return out


@pytest.mark.skipif(not _cached(SPLADE), reason="SPLADE++ not cached")
def test_splade_weights_are_the_old_loops_within_noise(monkeypatch):
    monkeypatch.setattr(hybrid, "_splade_device", lambda: "cpu")
    encoder = SPLADESparseEncoder(SPLADE)
    new = encoder.encode(TEXTS, batch_size=4)
    old = _old_encode(encoder, TEXTS)
    for (oi, ow), (ni, nw) in zip(old, new):
        a, b = dict(zip(oi.tolist(), ow.tolist())), dict(zip(ni.tolist(), nw.tolist()))
        assert max(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b)) < 1e-4

        def top(d):
            return [k for k, _ in sorted(d.items(), key=lambda kv: -kv[1])[:10]]

        assert top(a) == top(b)


def test_splade_goes_where_the_embedders_go(monkeypatch):
    import torch

    from lasagna.core.config import rag_config

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("RAG_USE_GPU", "true")
    if rag_config.use_gpu:
        assert hybrid._splade_device() == "cuda"
    monkeypatch.setenv("RAG_USE_GPU", "false")
    if not rag_config.use_gpu:
        assert hybrid._splade_device() == "cpu"
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert hybrid._splade_device() == "cpu"


class CountingSplade(SPLADESparseEncoder):
    """SPLADE's corpus logic over a stub encoding that counts the texts it encodes."""

    def __init__(self):
        super().__init__("stub/splade")
        self._model = object()
        self.encoded = 0

    def encode(self, texts, batch_size=None):
        self.encoded += len(texts)
        return [
            (
                np.array([len(t) % 97, 1000 + i % 3], dtype=np.int64),
                np.array([1.0, 0.5], np.float32),
            )
            for i, t in enumerate(texts)
        ]


def test_one_text_set_is_encoded_once_for_every_index_that_holds_it():
    """The indexes of four embedders hold the same passages, perhaps in another order."""
    splade = CountingSplade()
    first = splade.corpus(key=("index of embedder A", 1), texts=TEXTS)
    again = splade.corpus(key=("index of embedder B", 7), texts=list(reversed(TEXTS)))
    assert splade.encoded == len(TEXTS)
    assert again is first
    other = splade.corpus(key=("index of embedder A", 2), texts=TEXTS[:-1])
    assert splade.encoded == 2 * len(TEXTS) - 1 and other is not first


def test_the_vectors_are_kept_on_disk_for_other_jobs(tmp_path):
    config = types.SimpleNamespace(splade_cache_dir=str(tmp_path), splade_cache_mode="readwrite")
    writer = CountingSplade()
    built = writer.corpus(None, TEXTS, config)
    (path,) = list(tmp_path.rglob("*.npz"))
    assert path.parent.name == "stub--splade"
    assert path.stem == splade_cache.text_set_digest(TEXTS)

    # Another process, another passage order, read-only: nothing is encoded.
    for mode in ("readonly", "frozen"):
        splade_cache._CACHES.clear()
        reader = CountingSplade()
        shuffled = TEXTS[3:] + TEXTS[:3]
        corpus = reader.corpus(
            None,
            shuffled,
            types.SimpleNamespace(splade_cache_dir=str(tmp_path), splade_cache_mode=mode),
        )
        assert reader.encoded == 0
        q_ids, q_w = np.array([1000, 1001]), np.array([1.0, 1.0])
        by_text = dict(zip(TEXTS, built.score(q_ids, q_w)))
        assert list(corpus.score(q_ids, q_w)) == [by_text[t] for t in shuffled]
    # Frozen refuses a set it does not hold; read-only computes it and writes nothing.
    splade_cache._CACHES.clear()
    with pytest.raises(splade_cache.SpladeCacheMiss):
        CountingSplade().corpus(
            None,
            TEXTS[:2],
            types.SimpleNamespace(splade_cache_dir=str(tmp_path), splade_cache_mode="frozen"),
        )
    splade_cache._CACHES.clear()
    CountingSplade().corpus(
        None,
        TEXTS[:2],
        types.SimpleNamespace(splade_cache_dir=str(tmp_path), splade_cache_mode="readonly"),
    )
    assert len(list(tmp_path.rglob("*.npz"))) == 1
    splade_cache._CACHES.clear()


# ---------------------------------------------------------------- cross-encoders

CROSS = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def test_one_rerank_call_is_one_forward_pass_by_default():
    from lasagna.core.config import rag_config

    assert rag_config.reranker_batch_size >= 64


@pytest.mark.skipif(not _cached(CROSS), reason="cross-encoder not cached")
def test_the_rankings_do_not_change_with_the_batch_size(monkeypatch):
    from lasagna.core.config import rag_config
    from lasagna.retrieval.search import ranker
    from lasagna.retrieval.search.ranker import CrossEncoderReranker

    monkeypatch.setattr(ranker, "_CACHED_DEVICE", "cpu")
    rng = np.random.default_rng(0)
    words = (
        "river city capital paris seine rhine danube nobel prize physics born warsaw sea".split()
    )
    queries = [" ".join(rng.choice(words, 6)) + "?" for _ in range(5)]
    passages = [" ".join(rng.choice(words, int(n))) for n in rng.integers(10, 120, 20)]
    results = [
        {"chunk_id": f"c{i}", "document_id": f"d{i}", "content": p, "score": 1.0, "metadata": {}}
        for i, p in enumerate(passages)
    ]
    reranker = CrossEncoderReranker(model_name=CROSS)
    model = reranker._model_for(CROSS)
    sizes = []
    real_predict = model.predict

    def predict(pairs, batch_size=32, **kw):
        sizes.append(batch_size)
        return real_predict(pairs, batch_size=batch_size, **kw)

    monkeypatch.setattr(model, "predict", predict)
    rankings = {}
    for batch in (16, 64):
        config = rag_config.with_query_overrides(
            {"enable_reranking": True, "reranker_model": CROSS, "reranker_batch_size": batch}
        )
        rankings[batch] = [
            [
                (r.chunk_id, round(r.rerank_score, 4))
                for r in reranker.rerank(q, results, top_k=20, config=config)
            ]
            for q in queries
        ]
    assert rankings[16] == rankings[64]
    assert sizes == [16] * 5 + [64] * 5
