"""``RAG_EVAL_LLM_EXTRA_BODY`` reaches every chat-completion request of the process.

A response cache in front of the model (a LiteLLM proxy) whose key ignores the
seed answered HyDE's second and third drafts with the first; it would also hand
a replicate run the first run's answers. The setting is merged into every
chat-completion body by the gated transport, sync and async, whatever the
role, and a field the request already sends (a judge's extra body) wins.
"""

import asyncio
import json

import httpx
import openai
import pytest

from lasagna.core import llm_transport as T

NO_CACHE = {"cache": {"no-cache": True}}


def _reply(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "x",
            "object": "chat.completion",
            "created": 0,
            "model": "m",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "ok"},
                    "finish_reason": "stop",
                }
            ],
        },
    )


@pytest.fixture
def seen(monkeypatch):
    bodies = []

    def handler(request):
        bodies.append((request.url.path, json.loads(request.content or b"{}")))
        return _reply(request)

    monkeypatch.setenv("RAG_EVAL_LLM_EXTRA_BODY", json.dumps(NO_CACHE))
    T.reset_llm_extra_body()
    yield bodies, handler
    T.reset_llm_extra_body()


def test_every_sync_chat_request_carries_the_extra_body_and_its_own_fields_win(seen):
    bodies, handler = seen
    http = httpx.Client(transport=T.GatedTransport(httpx.MockTransport(handler)))
    client = openai.OpenAI(
        api_key="k", base_url="https://proxy/v1", http_client=http, max_retries=0
    )
    client.chat.completions.create(model="gen", messages=[{"role": "user", "content": "q"}], seed=3)
    # A judge's own extra body (RAG_EVAL_JUDGE_EXTRA_BODY / its retry variant) applies on top.
    client.chat.completions.create(
        model="judge",
        messages=[{"role": "user", "content": "q"}],
        extra_body={"cache": {"ttl": 0}, "metadata": {"role": "judge"}},
    )
    (_, first), (_, second) = bodies
    assert first["cache"] == {"no-cache": True} and first["seed"] == 3 and first["model"] == "gen"
    assert second["cache"] == {"no-cache": True, "ttl": 0} and second["metadata"] == {
        "role": "judge"
    }


def test_every_async_chat_request_carries_it_too(seen):
    bodies, handler = seen

    async def go():
        http = httpx.AsyncClient(transport=T.AsyncGatedTransport(httpx.MockTransport(handler)))
        client = openai.AsyncOpenAI(
            api_key="k", base_url="https://proxy/v1", http_client=http, max_retries=0
        )
        await client.chat.completions.create(
            model="gen", messages=[{"role": "user", "content": "q"}], seed=1
        )

    asyncio.run(go())
    assert bodies[0][1]["cache"] == {"no-cache": True} and bodies[0][1]["seed"] == 1


def test_a_request_that_is_no_chat_completion_is_left_alone(seen):
    bodies, handler = seen
    http = httpx.Client(transport=T.GatedTransport(httpx.MockTransport(handler)))
    http.post("https://proxy/v1/embeddings", json={"input": "x", "model": "e"})
    assert bodies == [("/v1/embeddings", {"input": "x", "model": "e"})]


def test_unset_changes_nothing_and_a_malformed_value_fails_before_any_call(monkeypatch):
    monkeypatch.delenv("RAG_EVAL_LLM_EXTRA_BODY", raising=False)
    T.reset_llm_extra_body()
    request = httpx.Request("POST", "https://proxy/v1/chat/completions", json={"model": "m"})
    assert T.with_extra_body(request) is request
    monkeypatch.setenv("RAG_EVAL_LLM_EXTRA_BODY", "[1]")
    T.reset_llm_extra_body()
    with pytest.raises(ValueError, match="JSON object"):
        T.client_settings()
    T.reset_llm_extra_body()


def test_the_setting_is_read_once_per_process(seen, monkeypatch):
    assert T.llm_extra_body() == NO_CACHE
    monkeypatch.setenv("RAG_EVAL_LLM_EXTRA_BODY", "{}")
    assert T.llm_extra_body() == NO_CACHE


def test_the_run_record_names_it():
    from lasagna.knowledge_evaluation_sdk import run_provenance

    assert "RAG_EVAL_LLM_EXTRA_BODY" in run_provenance._EVAL_MODEL_ENV
    assert "RAG_EVAL_LLM_EXTRA_BODY" in run_provenance._JSON_SETTINGS


def test_a_reply_the_proxy_cache_served_is_counted_and_watched(monkeypatch):
    monkeypatch.delenv("RAG_EVAL_LLM_EXTRA_BODY", raising=False)
    T.reset_llm_extra_body()

    def handler(request):
        reply = _reply(request)
        if json.loads(request.content)["seed"] == 1:
            reply.headers[T.CACHE_HIT_HEADER] = "abc"  # LiteLLM marks a cached reply so
        return reply

    http = httpx.Client(transport=T.GatedTransport(httpx.MockTransport(handler)))
    client = openai.OpenAI(
        api_key="k", base_url="https://proxy/v1", http_client=http, max_retries=0
    )
    with T.watch_cache_hits() as hits:
        for seed in (0, 1):
            client.chat.completions.create(
                model="cached-model", messages=[{"role": "user", "content": "q"}], seed=seed
            )
    assert hits == ["cached-model"]


def _hyde(monkeypatch, proxy_hits: int):
    """HyDE when every draft is the same and ``proxy_hits`` of them came from a proxy cache."""
    from lasagna.retrieval.enhancement.enhancer import QueryEnhancer

    enhancer = QueryEnhancer()

    def drafts(query, n_docs, *args, **kwargs):
        T._CACHE_HITS.get().extend(["m"] * proxy_hits)
        return ["the same draft"] * n_docs

    class Emb:
        def encode_documents_batch(self, texts, show_progress=False):
            return [[1.0, 0.0] for _ in texts]

        def encode_query(self, text):
            return [0.0, 1.0]

    monkeypatch.setattr(enhancer.hyde, "generate_hypothetical_documents_batch_sync", drafts)
    return enhancer.get_hyde_embedding("q", Emb(), n_docs=3, temperature=0.7, seed=0)


def test_hyde_raises_when_the_proxy_cache_answered_and_keeps_drafts_the_model_wrote(monkeypatch):
    from lasagna.core.strict import strict

    with strict(), pytest.raises(RuntimeError) as err:
        _hyde(monkeypatch, proxy_hits=2)
    assert "1 distinct" in str(err.value)
    assert "a cache in front of the model answered 2 of the 3" in str(err.value)
    assert "RAG_EVAL_LLM_EXTRA_BODY" in str(err.value)
    with strict():
        assert _hyde(monkeypatch, proxy_hits=0) is not None
