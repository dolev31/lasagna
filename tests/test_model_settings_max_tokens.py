"""A max_tokens limit passed in model_settings reaches the outgoing request."""

from __future__ import annotations

import asyncio
import json
import sys

import httpx
import openai
import pytest
from langchain_core.messages import HumanMessage

from lasagna.core.config import rag_config, reset_rag_config
from lasagna.providers import get_llm_provider, reset_providers


@pytest.fixture
def mock_openai_requests(monkeypatch):
    """Capture outgoing OpenAI-compatible request bodies over httpx.MockTransport."""
    requests: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        requests.append(body)
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-mock",
                "object": "chat.completion",
                "created": 0,
                "model": body.get("model", "gpt-6-luna"),
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "pseudo doc"},
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    transport = httpx.MockTransport(handler)

    class _OfflineOpenAI(openai.OpenAI):
        def __init__(self, **kw):
            kw.pop("http_client", None)
            kw.pop("max_retries", None)
            super().__init__(
                **{"api_key": "sk-mock", **kw},  # pragma: allowlist secret
                max_retries=0,
                http_client=httpx.Client(transport=transport),
            )

    class _OfflineAsyncOpenAI(openai.AsyncOpenAI):
        def __init__(self, **kw):
            kw.pop("http_client", None)
            kw.pop("max_retries", None)
            super().__init__(
                **{"api_key": "sk-mock", **kw},  # pragma: allowlist secret
                max_retries=0,
                http_client=httpx.AsyncClient(transport=transport),
            )

    monkeypatch.setattr(openai, "OpenAI", _OfflineOpenAI)
    monkeypatch.setattr(openai, "AsyncOpenAI", _OfflineAsyncOpenAI)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-mock")  # pragma: allowlist secret
    monkeypatch.setenv("VLLM_BASE_URL", "http://vllm.invalid/v1")
    monkeypatch.setenv("LASAGNA_LLM_CACHE", "off")
    import lasagna.retrieval.enhancement.enhancer as enhancer_mod

    real_cfg = enhancer_mod.rag_config

    class _EnhancerConfig:
        enable_query_expansion = True
        enable_query_decomposition = True

        def __getattr__(self, name):
            return getattr(real_cfg, name)

    monkeypatch.setattr(enhancer_mod, "rag_config", _EnhancerConfig())
    monkeypatch.delenv("RAG_LLM_MAX_TOKENS", raising=False)
    monkeypatch.delenv("LASAGNA_LLM_MAX_TOKENS", raising=False)
    reset_rag_config()
    reset_providers()
    yield requests
    reset_rag_config()
    reset_providers()


def _request_limit(body: dict) -> int | None:
    return body.get("max_tokens") or body.get("max_completion_tokens")


def test_openai_and_openai_compatible_routes_send_model_settings_limit(mock_openai_requests):
    """OpenAI and OpenAI-compatible platforms both carry model_settings['max_tokens']."""
    provider = get_llm_provider()

    provider.get_chat_model(
        {"platform": "openai", "model_name": "gpt-6-luna", "max_tokens": 300}
    ).invoke("hello")
    provider.get_chat_model(
        {"platform": "vllm", "model_name": "qwen3:1.7b", "max_tokens": 222}
    ).invoke("hello")

    assert len(mock_openai_requests) == 2
    assert _request_limit(mock_openai_requests[0]) == 300
    assert mock_openai_requests[1].get("max_tokens") == 222


def test_ollama_openai_compat_route_sends_max_tokens(mock_openai_requests, monkeypatch):
    """Without langchain_ollama, Ollama uses /v1 and sends max_tokens in the JSON body."""
    monkeypatch.setitem(sys.modules, "langchain_ollama", None)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.invalid/v1")

    get_llm_provider().get_chat_model(
        {"platform": "ollama", "model_name": "qwen3:1.7b", "max_tokens": 128}
    ).invoke("hello")

    assert mock_openai_requests[0].get("max_tokens") == 128


def test_ollama_native_chat_ollama_sets_num_predict(mock_openai_requests):
    """With langchain_ollama installed, ChatOllama receives num_predict."""
    pytest.importorskip("langchain_ollama")

    model = get_llm_provider().get_chat_model(
        {"platform": "ollama", "model_name": "qwen3:1.7b", "max_tokens": 128}
    )
    params = model._chat_params([HumanMessage(content="hello")])
    assert params["options"]["num_predict"] == 128


def test_llm_judge_uses_default_max_tokens(mock_openai_requests, monkeypatch):
    """LLMJudge honors RAG_LLM_MAX_TOKENS via default_max_tokens()."""
    from lasagna.knowledge_evaluation_sdk.judge import LLMJudge

    monkeypatch.setenv("RAG_LLM_MAX_TOKENS", "2048")
    LLMJudge(platform="openai", model_name="gpt-6-luna")._create_judge_model().invoke("hello")
    assert _request_limit(mock_openai_requests[0]) == 2048


def test_explicit_max_tokens_overrides_model_settings(mock_openai_requests):
    model = get_llm_provider().get_chat_model(
        {"platform": "openai", "model_name": "gpt-6-luna", "max_tokens": 300},
        max_tokens=150,
    )
    model.invoke("hello")

    assert _request_limit(mock_openai_requests[0]) == 150


def _call_step_back():
    from lasagna.retrieval.enhancement.augmentation import StepBackEnhancer

    StepBackEnhancer(model="openai:gpt-6-luna").enhance("what is rag?", config=rag_config)


def _call_query2doc():
    from lasagna.retrieval.enhancement.augmentation import Query2DocEnhancer

    Query2DocEnhancer(model="openai:gpt-6-luna").enhance("what is rag?", config=rag_config)


def _call_rewrite():
    from lasagna.retrieval.enhancement.augmentation import RewriteEnhancer

    RewriteEnhancer(model="openai:gpt-6-luna").enhance("what is rag?", config=rag_config)


def _call_multi_query():
    from lasagna.retrieval.enhancement.augmentation import MultiQueryEnhancer

    MultiQueryEnhancer(model="openai:gpt-6-luna").enhance("what is rag?", config=rag_config)


def _call_hyde():
    from lasagna.retrieval.enhancement.enhancer import HyDEGenerator

    asyncio.run(
        HyDEGenerator().generate_hypothetical_document(
            "what is rag?", model_ref="openai:gpt-6-luna"
        )
    )


def _call_query_expansion():
    from lasagna.retrieval.enhancement.enhancer import QueryExpander

    asyncio.run(QueryExpander().expand_query("what is rag?", model_ref="openai:gpt-6-luna"))


def _call_query_decomposition():
    from lasagna.retrieval.enhancement.enhancer import QueryDecomposer

    asyncio.run(QueryDecomposer().decompose_query("what is rag?", model_ref="openai:gpt-6-luna"))


def _call_llm_judge():
    from lasagna.knowledge_evaluation_sdk.judge import LLMJudge

    LLMJudge(platform="openai", model_name="gpt-6-luna")._create_judge_model().invoke("hello")


def _call_document_summary():
    from lasagna.agentic.document_awareness import _generate_llm_summary

    asyncio.run(
        _generate_llm_summary("some document text", model="openai:gpt-6-luna", max_tokens=250)
    )


@pytest.mark.parametrize(
    "caller,expected_limit",
    [
        (_call_step_back, 100),
        (_call_query2doc, 128),
        (_call_rewrite, 300),
        (_call_multi_query, 300),
        (_call_hyde, 200),
        (_call_query_expansion, 300),
        (_call_query_decomposition, 300),
        (_call_llm_judge, 1000),
        (_call_document_summary, 250),
    ],
)
def test_every_caller_limit_reaches_the_request(mock_openai_requests, caller, expected_limit):
    """Every caller passing max_tokens via model_settings sends its limit on the wire."""
    caller()
    assert len(mock_openai_requests) >= 1
    assert _request_limit(mock_openai_requests[0]) == expected_limit
