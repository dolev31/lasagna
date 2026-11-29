"""A tiny corpus, a stub pipeline, a stub generator and stub judges for the live harness.

No LLM and no vector store: ``_eval_live`` runs over a fake corpus session
whose search ranks chunks of a fixture corpus, and every model reply is
scripted. Shared by the recording tests.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional

import pytest

from lasagna.knowledge_evaluation_sdk import answer_metrics
from lasagna.knowledge_evaluation_sdk import experiment as exp
from lasagna.knowledge_evaluation_sdk.benchmarks._base import BenchmarkSample
from lasagna.knowledge_evaluation_sdk.runner import BenchmarkTask
from lasagna.utils.token_usage import EVAL, record_usage

exp_ragas = pytest.importorskip("lasagna.knowledge_evaluation_sdk.ragas_evaluator")

#: The common prompt opens with this; anything else is a draft or a verifier.
COMMON_OPENING = "Answer the following question in ONE concise sentence"
#: Speculative RAG's verifier prompt opens with this.
VERIFIER_OPENING = "You are a fact-checking assistant"


def corpus(n_docs: int, chunks_per_doc: int) -> Dict[str, List[str]]:
    """``d0..`` each split into ``chunks_per_doc`` chunks (a chunker with many chunks per document)."""
    return {
        f"d{i}": [
            f"Document {i}, chunk {j}: tardigrades survive in space." for j in range(chunks_per_doc)
        ]
        for i in range(n_docs)
    }


class Pipeline:
    """Stands in for KnowledgePipeline over a fixture corpus.

    The search returns chunks document by document (every chunk of d0, then
    of d1, ...), so ``top_k`` chunks cover ``top_k / chunks_per_doc``
    documents: the worst case for a list cut to k parent documents. ``meta``
    (a function of the question and config, or a dict) is stamped on the
    first result's metadata, as the orchestrator stamps its own keys.
    """

    def __init__(self, docs: Dict[str, List[str]], meta: Any = None, chunk_meta: Any = None):
        self._config = {"enable_hybrid_search": False}
        self._component_names: Dict[str, str] = {}
        self._instances: Dict[str, Any] = {}
        self.docs = docs
        self.meta = meta
        self.chunk_meta = chunk_meta
        self.calls: List[Dict[str, Any]] = []

    def query(self, question, top_k, session_id, config):
        self.calls.append({"question": question, "top_k": top_k, "config": dict(config)})
        flat = [
            (doc, j, text) for doc, chunks in self.docs.items() for j, text in enumerate(chunks)
        ]
        out = []
        for rank, (doc, j, text) in enumerate(flat[:top_k]):
            meta: Dict[str, Any] = {}
            if self.chunk_meta is not None:
                meta.update(self.chunk_meta(doc, j))
            out.append(
                SimpleNamespace(
                    chunk=SimpleNamespace(
                        document_id=f"v_{doc}", chunk_id=f"{doc}#{j}", content=text, metadata=meta
                    ),
                    score=1.0 - rank / 1000,
                )
            )
        if out and self.meta is not None:
            stamp = self.meta(question, config) if callable(self.meta) else self.meta
            out[0].chunk.metadata.update(stamp)
        return out


class Generator:
    """Scripted answers: ``common`` for the common prompt, ``other`` for any other prompt.

    Each reply is counted against the active meter with a model id and a
    system fingerprint, as the provider's callback counts a real one.
    """

    def __init__(self, common: str = "Lisbon", other: str = "tardigrade", fail_first: int = 0):
        self.common, self.other = common, other
        self.prompts: List[str] = []
        self.fail_first = fail_first

    def _reply(self, prompt):
        text = prompt if isinstance(prompt, str) else str(prompt)
        self.prompts.append(text)
        if self.fail_first > 0:
            self.fail_first -= 1
            raise RateLimited()
        if text.startswith(COMMON_OPENING):
            content = self.common
        elif text.startswith(VERIFIER_OPENING):
            content = "0.9"  # Speculative RAG's verifier answers with a score
        else:
            content = self.other
        message = SimpleNamespace(
            content=content,
            usage_metadata={"input_tokens": 50, "output_tokens": 5},
            response_metadata={"model_name": "gen-model-2026-01", "system_fingerprint": "fp_gen"},
        )
        record_usage(message)
        return message

    async def ainvoke(self, prompt, **kwargs):
        return self._reply(prompt)

    def invoke(self, prompt, **kwargs):
        return self._reply(prompt)


class RateLimited(Exception):
    """A 429 carrying a Retry-After header, as the OpenAI client raises it."""

    status_code = 429

    def __init__(self, retry_after: str = "3"):
        super().__init__("Error code: 429 - rate limited")
        self.response = SimpleNamespace(status_code=429, headers={"retry-after": retry_after})


class Judge:
    """The RAGAS evaluator: records what it judged; faithfulness 1.0 (0.5 for a second judge)."""

    judged: List[Dict[str, Any]] = []

    def __init__(self, llm=None):
        self.llm = llm

    def evaluate_detailed(self, questions, answers, contexts, ground_truths=None, **kw):
        name = getattr(self.llm, "name", "primary")
        Judge.judged.append({"judge": name, "answers": list(answers), "contexts": list(contexts)})
        value = 0.5 if name == "second" else 1.0
        rows = [{"faithfulness": value} for _ in answers]
        return exp_ragas.DetailedEvalResult(aggregate={"faithfulness": value}, per_sample=rows)


class JudgeLLM:
    """The correctness judge: correct when the response names the tardigrade."""

    def __init__(self, name: str = "primary"):
        self.name = name
        self.prompts: List[str] = []

    def generate(self, prompt, schema):
        self.prompts.append(prompt)
        response = prompt.split("Response:\n", 1)[1].split("\n\nAnswer correct=", 1)[0]
        record_usage(
            SimpleNamespace(
                model=f"judge-{self.name}-2026-02",
                system_fingerprint=f"fp_{self.name}",
                usage={"prompt_tokens": 80, "completion_tokens": 3},
            ),
            EVAL,
        )
        return schema(correct="tardigrade" in response.lower())


def _encoder(texts):
    return [[1.0, 0.0] if "tardigrade" in t.lower() else [0.0, 1.0] for t in texts]


class Harness:
    """Runs ``_eval_live`` over the fixture corpus with the stubs above."""

    def __init__(self, monkeypatch):
        from lasagna.api import rag_backend
        from lasagna.core import rate_limiter
        import lasagna.providers as providers

        self.mp = monkeypatch
        self.generator = Generator()
        self.judges: Dict[str, JudgeLLM] = {}
        self.corpus_to_valid: Dict[str, str] = {}
        self.sleeps: List[float] = []

        async def _ingested(*a, **k):
            return {
                "session_id": "bench_corpus_test",
                "corpus_to_valid": dict(self.corpus_to_valid),
                "valid_to_corpus": {v: c for c, v in self.corpus_to_valid.items()},
                "corpus_fingerprint": "fp",
                "ingest_stats": {"chunks": 99},
            }

        async def _released(*a, **k):
            return None

        monkeypatch.setattr(exp, "_ensure_corpus_ingested", _ingested)
        monkeypatch.setattr(exp, "_release_corpus", _released)
        monkeypatch.setattr(
            exp,
            "_apply_overrides_to_pipeline",
            lambda pipeline, overrides, session_id: pipeline._config.update(
                {k: v for k, v in (overrides or {}).items() if k not in exp.HARNESS_KEYS}
            ),
        )
        monkeypatch.setattr(
            rag_backend,
            "get_rag_backend",
            lambda: SimpleNamespace(embedding_manager=SimpleNamespace(model_name="m", dimension=4)),
        )
        monkeypatch.setattr(
            providers,
            "get_llm_provider",
            lambda: SimpleNamespace(
                get_llm=lambda *a, **k: self.generator,
                get_chat_model=lambda *a, **k: self.generator,
            ),
        )
        monkeypatch.setattr(exp_ragas, "RAGASEvaluator", Judge)

        def _build(model_name=None, *, second=False, **kw):
            name = "second" if second else "primary"
            return self.judges.setdefault(name, JudgeLLM(name))

        monkeypatch.setattr(exp, "_build_judge_llm", _build)
        monkeypatch.setenv("RAG_EVAL_SIMILARITY_MODEL", "stub")
        monkeypatch.setattr(answer_metrics, "load_similarity_encoder", lambda name=None: _encoder)

        async def _asleep(seconds):
            self.sleeps.append(seconds)

        # A limiter that records its waits instead of sleeping.
        rate_limiter.configure_llm_limiter(
            rate_limiter.LLMCallLimiter(asleep=_asleep, sleep=self.sleeps.append)
        )
        Judge.judged = []

    def run(
        self,
        docs: Dict[str, List[str]],
        samples: List[BenchmarkSample],
        overrides: Optional[Dict[str, Any]] = None,
        tracks=("generation",),
        meta: Any = None,
        chunk_meta: Optional[Callable] = None,
        seed: int = 42,
        run_index: int = 0,
    ):
        self.corpus_to_valid = {doc: f"v_{doc}" for doc in docs}
        self.pipeline = Pipeline(docs, meta=meta, chunk_meta=chunk_meta)
        from lasagna.core import pipeline as pipeline_mod

        self.mp.setattr(
            pipeline_mod.KnowledgePipeline,
            "from_profile",
            classmethod(lambda cls, p: self.pipeline),
        )
        task = BenchmarkTask(
            benchmark_name="smoke",
            config_name="arm",
            run_index=run_index,
            seed=seed,
            mode="live",
            config_overrides=dict(overrides or {}),
            tracks=tuple(tracks),
        )
        return asyncio.run(exp._eval_live(task, samples))


def sample(i: int, gold=("d0",), truth: str = "tardigrade", **meta) -> BenchmarkSample:
    return BenchmarkSample(
        query_id=f"q{i}",
        question=f"question {i}?",
        expected_docs={g: 1 for g in gold},
        ground_truth=truth,
        metadata=dict(meta),
    )


def harness_fixture(monkeypatch):
    """The body of each test module's ``harness`` fixture: a :class:`Harness`, then cleanup."""
    from lasagna.core import rate_limiter

    for var in (
        "RAG_EVAL_SECOND_JUDGE_MODEL",
        "RAG_EVAL_SECOND_JUDGE_QUERY_IDS",
        "RAG_EVAL_API_SEED",
    ):
        monkeypatch.delenv(var, raising=False)
    h = Harness(monkeypatch)
    yield h
    rate_limiter.configure_llm_limiter(None)


def generation_rows(result) -> List[Dict[str, Any]]:
    return [r for r in result.per_sample_scores if "_answer_pipeline" in r]


def retrieval_rows(result) -> List[Dict[str, Any]]:
    return [r for r in result.per_sample_scores if "scored_list_len" in r]
