"""Each model's calls in flight are capped, its timeouts and retries counted.

An endpoint has a throughput ceiling that more parallel calls do not raise:
past it they queue until they time out, and a proxy that queues sends no 429
to back off from. A run calls up to three models with separate capacity (the
generator and its gates, the enrichment model, the judge), so each model gets
its own cap, its own rates, and its own count of what its calls met.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from types import SimpleNamespace

import httpx
import pytest

from lasagna.core import llm_transport, rate_limiter
from lasagna.core.config import ConfigError, eval_recording_settings
from lasagna.utils.token_usage import UsageMeter

ENV = (
    "RAG_EVAL_LLM_MAX_INFLIGHT",
    "RAG_EVAL_LLM_LIMITS",
    "RAG_EVAL_LLM_SHARE",
    "RAG_EVAL_LLM_RPM",
    "RAG_EVAL_LLM_TPM",
    "RAG_EVAL_LLM_TIMEOUT_S",
    "RAG_EVAL_LLM_MAX_RETRIES",
)


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    for var in ENV:
        monkeypatch.delenv(var, raising=False)
    rate_limiter.configure_llm_limiter(None)
    yield
    rate_limiter.configure_llm_limiter(None)


class Endpoint:
    """Answers each request after ``delay`` seconds, and records the peak in flight per model."""

    def __init__(self, delay=0.2, status=200, fail_first=0, raise_first=None):
        self.delay = delay
        self.status = status
        self.fail_first = fail_first
        self.raise_first = raise_first
        self.inflight = {}
        self.peak = {}
        self.calls = 0
        self._lock = threading.Lock()

    def _enter(self, model):
        with self._lock:
            self.calls += 1
            self.inflight[model] = self.inflight.get(model, 0) + 1
            self.peak[model] = max(self.peak.get(model, 0), self.inflight[model])
            n = self.calls
        return n

    def _exit(self, model):
        with self._lock:
            self.inflight[model] -= 1

    def _reply(self, n, model):
        if self.raise_first and n <= self.raise_first[0]:
            raise self.raise_first[1]("timed out")
        if n <= self.fail_first:
            return httpx.Response(429, headers={"retry-after-ms": "1"}, json={"error": "busy"})
        return httpx.Response(self.status, json=_completion(model))

    def sync(self, request):
        model = json.loads(request.content)["model"]
        n = self._enter(model)
        try:
            time.sleep(self.delay)
            return self._reply(n, model)
        finally:
            self._exit(model)

    async def asynchronous(self, request):
        model = json.loads(request.content)["model"]
        n = self._enter(model)
        try:
            await asyncio.sleep(self.delay)
            return self._reply(n, model)
        finally:
            self._exit(model)


def _completion(model):
    return {
        "id": "c1",
        "object": "chat.completion",
        "created": 0,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
    }


def _body(model):
    return json.dumps({"model": model, "messages": [{"role": "user", "content": "hi"}]})


LIMITS = {"gen-model": {"max_inflight": 5}, "judge-model": {"max_inflight": 3}}


def test_fifty_concurrent_calls_never_exceed_the_models_cap_and_models_are_independent(
    monkeypatch,
):
    monkeypatch.setenv("RAG_EVAL_LLM_LIMITS", json.dumps(LIMITS))
    endpoint = Endpoint(delay=0.2)
    client = httpx.AsyncClient(
        transport=llm_transport.AsyncGatedTransport(httpx.MockTransport(endpoint.asynchronous))
    )

    async def main():
        jobs = [client.post("https://llm/v1/chat", content=_body("gen-model")) for _ in range(50)]
        jobs += [
            client.post("https://llm/v1/chat", content=_body("judge-model")) for _ in range(30)
        ]
        started = time.monotonic()
        replies = await asyncio.gather(*jobs)
        return replies, time.monotonic() - started

    replies, took = asyncio.run(main())
    assert all(r.status_code == 200 for r in replies)
    assert endpoint.peak == {"gen-model": 5, "judge-model": 3}
    # 50 / 5 and 30 / 3 waves of 0.2 s, side by side rather than one after the other.
    assert took < 0.2 * (10 + 10) * 0.8
    stats = rate_limiter.llm_model_stats()
    assert stats["gen-model"]["max_inflight"] == 5
    assert stats["gen-model"]["peak_inflight"] == 5
    assert stats["gen-model"]["attempts"] == 50
    assert stats["judge-model"]["peak_inflight"] == 3


def test_threads_share_the_same_cap(monkeypatch):
    monkeypatch.setenv("RAG_EVAL_LLM_MAX_INFLIGHT", "4")  # every model's default
    endpoint = Endpoint(delay=0.05)
    client = httpx.Client(
        transport=llm_transport.GatedTransport(httpx.MockTransport(endpoint.sync))
    )
    threads = [
        threading.Thread(
            target=client.post, args=("https://llm/v1/chat",), kwargs={"content": _body("m")}
        )
        for _ in range(20)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert endpoint.calls == 20 and endpoint.peak == {"m": 4}


def test_a_process_takes_its_share_of_each_cap(monkeypatch):
    monkeypatch.setenv("RAG_EVAL_LLM_LIMITS", json.dumps({"a": {"max_inflight": 100, "rpm": 600}}))
    monkeypatch.setenv("RAG_EVAL_LLM_MAX_INFLIGHT", "2")
    monkeypatch.setenv("RAG_EVAL_LLM_SHARE", "0.25")
    s = eval_recording_settings()
    assert s.limits_for("a") == {"max_inflight": 25, "rpm": 150.0, "tpm": 0.0}
    # A cap never drops below one call; no cap stays no cap.
    assert s.limits_for("other")["max_inflight"] == 1
    monkeypatch.setenv("RAG_EVAL_LLM_MAX_INFLIGHT", "0")
    assert eval_recording_settings().limits_for("other")["max_inflight"] == 0
    assert s.record()["llm_limits"] == {"a": {"max_inflight": 100.0, "rpm": 600.0}}


@pytest.mark.parametrize(
    "var, value",
    [
        ("RAG_EVAL_LLM_LIMITS", "not json"),
        ("RAG_EVAL_LLM_LIMITS", '{"m": {"inflight": 3}}'),
        ("RAG_EVAL_LLM_LIMITS", '{"m": {"max_inflight": -1}}'),
        ("RAG_EVAL_LLM_SHARE", "1.5"),
        ("RAG_EVAL_LLM_MAX_INFLIGHT", "many"),
    ],
)
def test_a_bad_limit_is_refused(monkeypatch, var, value):
    monkeypatch.setenv(var, value)
    with pytest.raises(ConfigError):
        eval_recording_settings()


def test_the_limits_file_can_be_named(monkeypatch, tmp_path):
    path = tmp_path / "limits.json"
    path.write_text(json.dumps(LIMITS))
    monkeypatch.setenv("RAG_EVAL_LLM_LIMITS", f"@{path}")
    assert eval_recording_settings().limits_for("judge-model")["max_inflight"] == 3


def test_each_model_has_its_own_rate_buckets(monkeypatch):
    monkeypatch.setenv("RAG_EVAL_LLM_RPM", "60")
    monkeypatch.setenv("RAG_EVAL_LLM_LIMITS", json.dumps({"judge-model": {"rpm": 600}}))
    gen, judge = (
        rate_limiter.get_llm_limiter("gen-model"),
        rate_limiter.get_llm_limiter("judge-model"),
    )
    assert gen is not judge
    assert (gen.requests_per_minute, judge.requests_per_minute) == (60.0, 600.0)
    assert rate_limiter.get_llm_limiter("gen-model") is gen


def test_the_sdk_retries_a_refused_call_and_each_attempt_is_counted_for_its_model(monkeypatch):
    """Through the OpenAI SDK, as the generator, the gates and the judge call: a 429
    is retried (jittered backoff, honouring Retry-After), and counted per model on
    the run and on the row's meter."""
    from openai import OpenAI

    endpoint = Endpoint(delay=0.0, fail_first=2)
    client = OpenAI(
        api_key="x",
        base_url="https://llm/v1",
        max_retries=3,
        http_client=httpx.Client(
            transport=llm_transport.GatedTransport(httpx.MockTransport(endpoint.sync))
        ),
    )
    meter = UsageMeter()
    with meter:
        reply = client.chat.completions.create(
            model="gen-model", messages=[{"role": "user", "content": "hi"}]
        )
    assert reply.choices[0].message.content == "ok"
    assert endpoint.calls == 3
    row = meter.transport()["gen-model"]
    assert row["attempts"] == 3 and row["retryable_status"] == 2 and row["retries"] == 2
    assert rate_limiter.llm_model_stats()["gen-model"]["retryable_status"] == 2


def test_a_timed_out_attempt_is_counted_as_a_timeout():
    from openai import OpenAI

    endpoint = Endpoint(delay=0.0, raise_first=(1, httpx.ReadTimeout))
    client = OpenAI(
        api_key="x",
        base_url="https://llm/v1",
        max_retries=2,
        http_client=httpx.Client(
            transport=llm_transport.GatedTransport(httpx.MockTransport(endpoint.sync))
        ),
    )
    meter = UsageMeter()
    with meter:
        client.chat.completions.create(
            model="judge-model", messages=[{"role": "user", "content": "hi"}]
        )
    row = meter.transport()["judge-model"]
    assert row == {
        "attempts": 2,
        "timeouts": 1,
        "connection_errors": 0,
        "retryable_status": 0,
        "retries": 1,
    }
    # The slot of the failed attempt was given back.
    assert rate_limiter.inflight_gate("judge-model").inflight == 0


def test_the_provider_builds_openai_clients_with_the_timeout_retries_and_gated_transport(
    monkeypatch,
):
    from lasagna.providers.llm_provider import SimpleLLMProvider

    monkeypatch.setenv("OPENAI_API_KEY", "x")
    monkeypatch.setenv("RAG_EVAL_LLM_MAX_RETRIES", "6")
    model = SimpleLLMProvider._create_openai("gen-model", {}, {})
    assert model.request_timeout == 120.0
    assert model.max_retries == 6
    sync_client, async_client = llm_transport.http_clients(120.0)
    assert model.http_client is sync_client and model.http_async_client is async_client
    assert isinstance(sync_client._transport, llm_transport.GatedTransport)
    # A timeout the model settings name wins.
    named = SimpleLLMProvider._create_openai("gen-model", {}, {"timeout": 300})
    assert named.request_timeout == 300


def test_the_request_names_its_model():
    body = httpx.Request("POST", "https://x/v1/chat/completions", content=_body("m1"))
    azure = httpx.Request("POST", "https://x/openai/deployments/dep-1/chat/completions")
    assert llm_transport.request_model(body) == "m1"
    assert llm_transport.request_model(azure) == "dep-1"


# ---------------------------------------------------------------- the enrichment model


def test_contextual_and_raptor_use_their_own_model_and_key_the_cache_by_it(monkeypatch, tmp_path):
    """contextual_model and raptor_model reach the clients the ingest builds, and the
    enrichment cache holds the enrichment model's name, not the generator's."""
    import sqlite3

    import lasagna.providers as providers
    from lasagna.processing.enrichment import IngestEnrichment

    asked = []

    class Client:
        def __init__(self, model_name):
            self.model_name = model_name
            self.temperature = 0.0

        def invoke(self, prompt):
            return SimpleNamespace(content=f"Summary by {self.model_name}.")

    def get_llm(model_name=None, temperature=0.0, max_tokens=None):
        asked.append(model_name)
        return Client(model_name or "generator-model")

    monkeypatch.setattr(providers, "get_llm_provider", lambda: SimpleNamespace(get_llm=get_llm))
    config = SimpleNamespace(
        contextual_model="enrich-model",
        raptor_model="enrich-model",
        contextual_max_document_chars=50000,
        raptor_max_cluster_size=10,
        raptor_max_levels=2,
        enrichment_cache_dir=str(tmp_path),
        enrichment_cache_mode="readwrite",
        enable_contextual_retrieval=True,
        enable_raptor=True,
    )
    enrichment = IngestEnrichment(config, strict=True)
    out = enrichment.contextualize("d1", "The Seine flows through Paris.", ["The Seine", "Paris"])
    assert all(context == "Summary by enrich-model." for _, context in out)

    class Embedder:
        def encode_documents_batch(self, texts, show_progress=False):
            return [[1.0, float(i % 2)] for i, _ in enumerate(texts)]

        def encode_query(self, text):
            return [1.0, 0.0]

        def encode_document(self, text, **kw):
            return [1.0, 0.5]

    nodes = enrichment.raptor_nodes("d1", ["a b", "c d", "e f"], Embedder())
    assert nodes, "RAPTOR wrote no summary node"
    assert set(asked) == {"enrich-model"}
    with sqlite3.connect(str(tmp_path / "enrichment.sqlite")) as conn:
        models = {row[0] for row in conn.execute("SELECT DISTINCT model FROM enrichment")}
        tasks = {row[0] for row in conn.execute("SELECT DISTINCT task FROM enrichment")}
    assert models == {"enrich-model"}
    assert tasks == {"contextual", "raptor_summary"}


def test_an_arms_enrichment_cache_settings_reach_its_ingest():
    from lasagna.knowledge_evaluation_sdk import experiment as exp

    assert {"enrichment_cache_dir", "enrichment_cache_mode"} <= exp._INGESTION_RUNTIME_KEYS
    # They do not change the corpus: the text indexed is the same.
    assert not {"enrichment_cache_dir", "enrichment_cache_mode"} & exp._ingestion_time_keys()
    assert {"contextual_model", "raptor_model"} <= exp._ingestion_time_keys()


# ---------------------------------------------------------------- what was sent


def test_each_request_records_the_sampling_settings_it_sent():
    """As sent on the wire, after any rewrite: the judge's OpenAI client and the
    generator's LangChain model alike. A field left out is None (provider default)."""
    from langchain_openai import ChatOpenAI
    from openai import OpenAI

    endpoint = Endpoint(delay=0.0)

    def transport():
        return llm_transport.GatedTransport(httpx.MockTransport(endpoint.sync))

    judge = OpenAI(
        api_key="x", base_url="https://llm/v1", http_client=httpx.Client(transport=transport())
    )
    generator = ChatOpenAI(
        model="gen-model",
        api_key="x",
        base_url="https://llm/v1",
        temperature=0.0,
        seed=7,
        max_tokens=64,
        http_client=httpx.Client(transport=transport()),
    )
    meter = UsageMeter()
    with meter:
        judge.chat.completions.create(
            model="judge-model", messages=[{"role": "user", "content": "x"}]
        )
        judge.chat.completions.create(
            model="judge-model", messages=[{"role": "user", "content": "y"}]
        )
        generator.invoke("hello")
    sent = meter.sampling()
    (judge_sent,) = sent["judge-model"]
    assert judge_sent["temperature"] is None and judge_sent["requests"] == 2
    (gen_sent,) = sent["gen-model"]
    assert gen_sent["temperature"] == 0.0 and gen_sent["seed"] == 7
    assert 64 in (gen_sent["max_tokens"], gen_sent["max_completion_tokens"])


def test_a_lost_judgement_is_flagged_on_its_row_and_counted_on_the_task():
    from lasagna.knowledge_evaluation_sdk import experiment as exp

    rows = [{}, {}, {}]
    metrics = {}
    report = {
        "_pipeline": {"cut_off_replies": 3, "missing": [1]},
        "_common": {"cut_off_replies": 0, "missing": []},
    }
    exp._note_lost_judgements(rows, report, metrics)
    assert rows[1] == {"judge_score_missing_pipeline": 1.0}
    assert rows[0] == rows[2] == {}
    assert metrics["judge_cut_off_replies_pipeline"] == 3.0
    assert metrics["judge_scores_missing_pipeline"] == 1.0
    assert metrics["judge_scores_missing_common"] == 0.0
    exp._note_lost_judgements(
        rows, {"_pipeline": {"cut_off_replies": 1, "missing": [0]}}, metrics, "_judge2"
    )
    assert rows[0] == {"judge_score_missing_pipeline_judge2": 1.0}
    assert exp._absent(float("nan")) and exp._absent(None) and not exp._absent(0.0)


def test_the_judge_output_limit_is_read_for_both_judges(monkeypatch):
    """RAG_EVAL_JUDGE_MAX_TOKENS sets the limit _build_judge_llm builds both judges with."""
    import inspect

    from lasagna.knowledge_evaluation_sdk import experiment as exp
    from lasagna.knowledge_evaluation_sdk.ragas_evaluator import judge_max_tokens

    monkeypatch.setenv("RAG_EVAL_JUDGE_MAX_TOKENS", "4096")
    assert judge_max_tokens() == 4096
    source = inspect.getsource(exp._build_judge_llm)
    assert (
        "judge_max_tokens()" in source
        and "second" in inspect.signature(exp._build_judge_llm).parameters
    )
