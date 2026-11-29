"""A rewrite served from the cache carries what it cost when it was written.

Rows of every augmentation level showed zero calls, tokens and latency for a
rewrite the cache served, so cost columns and a search's budget counted query
augmentation as free. The cache now stores, beside each rewrite, its LLM call,
tokens and latency, and a hit adds them to the search's trace as
``rewrite_cache.served_*``.
"""

from __future__ import annotations

from types import SimpleNamespace

from langchain_core.messages import AIMessage

from lasagna.retrieval import trace as search_trace
from lasagna.retrieval.enhancement import rewrite_cache


class Model:
    model_name = "stub-rewriter"
    temperature = 0.0
    max_tokens = 100


def test_a_hit_replays_the_cost_of_the_call_that_wrote_it(tmp_path):
    rewrite_cache._STORES.clear()
    rewrite_cache.bind(
        SimpleNamespace(query_rewrite_cache_dir=str(tmp_path), query_rewrite_cache_mode="readwrite")
    )
    messages = [{"role": "user", "content": "rewrite: tardigrades"}]
    reply = AIMessage(
        content="water bears",
        usage_metadata={"input_tokens": 40, "output_tokens": 7, "total_tokens": 47},
    )

    with search_trace.search_trace() as first:
        assert rewrite_cache.invoke(Model(), messages, lambda: reply).content == "water bears"
    assert first.get("llm_calls.query_enhancer") == 1
    assert first.get("rewrite_cache.served_llm_calls") is None

    with search_trace.search_trace() as second:
        assert rewrite_cache.invoke(Model(), messages, lambda: 1 / 0).content == "water bears"
    got = second.get
    assert got("rewrite_cache.hits") == 1 and got("llm_calls.query_enhancer", 0) == 0
    assert got("rewrite_cache.served_llm_calls") == 1
    assert (
        got("rewrite_cache.served_input_tokens") == 40
        and got("rewrite_cache.served_output_tokens") == 7
    )
    assert got("rewrite_cache.served_latency_ms") >= 0
    # In a row's trace, nested by the dots as every counter is.
    assert second.as_dict()["rewrite_cache"]["served_llm_calls"] == 1


def test_an_entry_written_before_costs_were_kept_says_so(tmp_path):
    rewrite_cache._STORES.clear()
    rewrite_cache.bind(
        SimpleNamespace(query_rewrite_cache_dir=str(tmp_path), query_rewrite_cache_mode="readwrite")
    )
    messages = [{"role": "user", "content": "rewrite: rivers"}]
    rewrite_cache.store().put(
        rewrite_cache.key_for(Model(), messages), "query_rewrite", "stub-rewriter", "old text"
    )
    with search_trace.search_trace() as t:
        assert rewrite_cache.invoke(Model(), messages, lambda: 1 / 0).content == "old text"
    assert t.get("rewrite_cache.served_cost_unknown") == 1
