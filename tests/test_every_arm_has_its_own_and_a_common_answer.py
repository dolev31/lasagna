"""Every arm gets two answers, each with its own metrics, and every row says how it was made.

The generation track wrote one answer per question, and which one depended on
the arm: the harness's prompt for a plain arm, the verified draft for a
Speculative arm (which then had no common-prompt answer at all), the loop's for
an agentic arm (with the harness's under ``_regen``). The context's
contribution could not be told from the answer stage's. Now every arm has
``*_pipeline`` (its own answer) and ``*_common`` (one common prompt over its
final context), and every row records the configuration digest, the commit,
the models the API reported, the seeds, full text and per-stage costs.
"""

from __future__ import annotations

import re

import pytest

from lasagna.knowledge_evaluation_sdk import recording
from tests._recording_stubs import (
    COMMON_OPENING,
    Judge,
    corpus,
    generation_rows,
    harness_fixture,
    retrieval_rows,
    sample,
)


@pytest.fixture
def harness(monkeypatch):
    yield from harness_fixture(monkeypatch)


ANSWER_METRICS = (
    "answer_failed",
    "exact_match",
    "token_f1",
    "contains_answer",
    "abstained",
    "claim_count",
    "answer_chars",
    "answer_words",
    "correct",
    "faithfulness",
    "faithfulness_abst0",
)

#: Every recording field a generation row carries, beside the metrics above.
GENERATION_FIELDS = (
    "_sample_id",
    "_question",
    "_ground_truth",
    "_answer_pipeline",
    "_answer_common",
    "_answer_common_reused",
    "_generated_answer",
    "_retrieved_contexts",
    "_final_context",
    "final_context_n",
    "gold_recall_final_context",
    "_config_sha256",
    "_git_commit",
    "_git_dirty",
    "_task_seed",
    "_run_index",
    "_design_seed",
    "_distractor_seed",
    "_api_seed",
    "_generator_models",
    "_judge_models",
    "_stage_ms",
    "_stage_usage",
    "_pipeline_stage_ms",
    "_pipeline_meta",
    "_trace",
    "input_tokens",
    "output_tokens",
    "llm_calls",
    "latency_ms",
    "latency_pipeline_ms",
    "retrieval_ms",
    "generation_ms",
)


def _both(row, metric):
    return row.get(f"{metric}_pipeline"), row.get(f"{metric}_common")


def test_a_plain_arm_writes_one_answer_that_is_both(harness):
    harness.generator.common = "tardigrade"
    result = harness.run(corpus(12, 1), [sample(0), sample(1)])
    assert result.error is None, result.error
    for row in generation_rows(result):
        assert row["_answer_pipeline"] == row["_answer_common"] == "tardigrade"
        assert row["_answer_common_reused"] is True
        for metric in ANSWER_METRICS:
            if metric == "faithfulness_abst0" or metric == "faithfulness":
                assert _both(row, metric) == (1.0, 1.0), metric
            elif metric not in ("abstained", "answer_failed"):
                assert None not in _both(row, metric), metric
        assert _both(row, "correct") == (1.0, 1.0)
    # One prompt a question, one RAGAS pass: the common answer is the pipeline's.
    assert len(harness.generator.prompts) == 2
    assert len(Judge.judged) == 1
    assert result.metrics["correct_pipeline"] == result.metrics["correct_common"] == 1.0


def test_a_speculative_arm_keeps_its_verified_draft_and_gets_a_common_answer(harness):
    """The draft answers 'tardigrade'; the common prompt answers 'Lisbon'."""
    result = harness.run(
        corpus(12, 1),
        [sample(0), sample(1)],
        overrides={"enable_speculative_rag": True, "use_agentic_rag": False},
    )
    assert result.error is None, result.error
    for row in generation_rows(result):
        assert row["_answer_pipeline"] == "tardigrade"
        assert row["_answer_common"] == "Lisbon"
        assert row["_answer_common_reused"] is False
        assert _both(row, "correct") == (1.0, 0.0)
        assert _both(row, "exact_match") == (1.0, 0.0)
        assert _both(row, "faithfulness") == (1.0, 1.0)
        # Drafts and verifications are counted, by the speculative level or here.
        assert row["_trace"]["speculative.drafts"] == 3
        assert row["_trace"]["speculative.verifier_calls"] >= 1
        # Each counted under its own stage (llm_stage in speculative_rag).
        assert row["_stage_usage"]["speculative_draft"]["llm_calls"] == 3
        assert row["_stage_usage"]["speculative_verify"]["llm_calls"] >= 1
        assert row["_trace"]["llm_calls.speculative_draft"] == 3
        assert row["_stage_usage"]["generation_common"]["llm_calls"] == 1
    # Both answer sets judged, the arm's own first.
    assert [j["answers"] for j in Judge.judged] == [
        ["tardigrade", "tardigrade"],
        ["Lisbon", "Lisbon"],
    ]
    # The legacy keys score the arm's own answer.
    assert result.metrics["exact_match"] == 1.0


def _agentic_meta(question, config):
    """What the agentic tier stamps: the loop's answer, its final context and its trace."""
    if not config.get("use_agentic_rag"):
        return {}
    return {
        "_routing_tier_used": "comprehensive",
        "_agentic_answer": "tardigrade, said the loop",
        "_agentic_loop": {
            "method": "self_rag",
            "llm_calls": 4,
            "final_context": [
                {"chunk_id": "d2#0", "document_id": "v_d2"},
                {"chunk_id": "d0#0", "document_id": "v_d0"},
            ],
            "models": {"generate": "gen-model-2026-01"},
            "counters": {
                "gate.level": "self_rag",
                "llm_calls.gate": 4,
                "gate.reflection_calls": 3,
                "gate.failed_open": 0,
            },
        },
    }


def test_an_agentic_arm_answers_from_its_loop_and_the_common_prompt_from_its_final_context(
    harness,
):
    result = harness.run(
        corpus(12, 1),
        [sample(0, gold=("d0", "d5"))],
        overrides={"agentic_pipeline": "self_rag", "use_agentic_rag": True},
        meta=_agentic_meta,
    )
    assert result.error is None, result.error
    (row,) = generation_rows(result)
    assert row["_answer_pipeline"] == "tardigrade, said the loop"
    assert row["_answer_common"] == "Lisbon"
    # The final context is the loop's, in its order, and the common prompt read it.
    assert [c["doc_id"] for c in row["_final_context"]] == ["d2", "d0"]
    (common_prompt,) = [p for p in harness.generator.prompts if p.startswith(COMMON_OPENING)]
    assert "Document 2" in common_prompt and "Document 0" in common_prompt
    assert "Document 1" not in common_prompt
    assert row["gold_recall_final_context"] == 0.5
    assert _both(row, "correct") == (1.0, 0.0)
    # The loop's counters reach the trace; the legacy keys are where they were.
    assert row["_trace"]["llm_calls.gate"] == 4
    assert row["_trace"]["gate.reflection_calls"] == 3
    assert row["exact_match_agentic"] == 0.0 and row["contains_answer_agentic"] == 1.0
    assert "faithfulness_regen" in row and "faithfulness_agentic" in row
    assert [j["answers"] for j in Judge.judged] == [["Lisbon"], ["tardigrade, said the loop"]]


def test_crag_selected_with_use_agentic_rag_off_is_still_its_own_answer(harness):
    def meta(question, config):
        return {"_agentic_answer": "tardigrade (CRAG)"} if config.get("enable_crag") else {}

    result = harness.run(
        corpus(12, 1),
        [sample(0)],
        overrides={"enable_crag": True, "use_agentic_rag": False},
        meta=meta,
    )
    (row,) = generation_rows(result)
    assert row["_answer_pipeline"] == "tardigrade (CRAG)"
    assert row["_answer_common"] == "Lisbon"


def test_an_agentic_level_that_gives_no_answer_has_none_of_its_own(harness):
    """Its row keeps the common answer and is counted as a failed pipeline answer,
    scored as an abstention (correct 0, no faithfulness; recording.apply_empty_answer)."""
    result = harness.run(
        corpus(12, 1),
        [sample(0), sample(1)],
        overrides={"agentic_pipeline": "self_rag", "use_agentic_rag": True},
        meta=lambda q, c: {"_agentic_answer": "tardigrade"} if q == "question 0?" else {},
    )
    answered, unanswered = generation_rows(result)
    assert unanswered["_answer_pipeline"] == "" and unanswered["answer_failed_pipeline"] == 1.0
    assert unanswered["correct_pipeline"] == 0.0 and "faithfulness_pipeline" not in unanswered
    assert (
        unanswered["abstained_pipeline"] == 1.0 and unanswered["faithfulness_abst0_pipeline"] == 0.0
    )
    assert unanswered["_answer_common"] == "Lisbon"
    assert result.metrics["generations_failed_pipeline"] == 1.0
    assert result.metrics["generations_failed_common"] == 0.0


def test_a_row_records_everything_in_full(harness, monkeypatch):
    monkeypatch.setenv("RAG_EVAL_API_SEED", "1234")
    long_answer = "tardigrade " + "x" * 3000
    harness.generator.common = long_answer
    long_doc = {f"d{i}": [f"Passage {i}: " + "y" * 1500] for i in range(12)}
    meta = {
        "_stage_timings": {"hyde_ms": 12.5, "rerank_ms": 3.0, "mmr_ms": 0.0},
        "_trace": {"sparse": {"hits": 4}, "n_search_queries": 1},
        "_routing_tier_used": "standard",
    }
    result = harness.run(
        long_doc,
        [sample(0, gold=("d0",), distractor_seed=99)],
        overrides={"design_seed": 7},
        tracks=("retrieval", "generation"),
        meta=meta,
        seed=11,
        run_index=2,
    )
    assert result.error is None, result.error
    (row,) = generation_rows(result)
    for name in GENERATION_FIELDS:
        assert name in row, name
    # No truncation, whatever save_trajectories says.
    assert row["_answer_pipeline"] == row["_generated_answer"] == long_answer
    assert all(len(c) > 1500 for c in row["_retrieved_contexts"])
    assert [c["text"] for c in row["_final_context"]] == row["_retrieved_contexts"]
    # Provenance.
    assert re.fullmatch(r"[0-9a-f]{64}", row["_config_sha256"])
    assert row["_git_commit"] is None or re.fullmatch(r"[0-9a-f]{40}", row["_git_commit"])
    assert (row["_task_seed"], row["_run_index"]) == (11, 2)
    assert (row["_design_seed"], row["_distractor_seed"], row["_api_seed"]) == (7, 99, 1234)
    resolved = result.system["resolved_config"]["generation"]
    assert resolved["sha256"] == row["_config_sha256"]
    assert recording.resolved_config(**_unpack(resolved["config"]))["sha256"] == resolved["sha256"]
    assert result.system["ingest_stats"] == {"chunks": 99}
    # The models the API said served each call.
    assert row["_generator_models"] == [
        {"model": "gen-model-2026-01", "system_fingerprint": "fp_gen", "responses": 1}
    ]
    assert {"model": "judge-primary-2026-02", "system_fingerprint": "fp_primary"}.items() <= (
        row["_judge_models"][0].items()
    )
    # Costs and timings per stage, the orchestrator's copied in.
    assert row["_pipeline_stage_ms"] == {"hyde_ms": 12.5, "rerank_ms": 3.0, "mmr_ms": 0.0}
    assert set(row["_stage_ms"]) == {"search", "generation_pipeline", "generation_common"}
    assert row["_stage_usage"]["generation_pipeline"] == {
        "input_tokens": 50.0,
        "output_tokens": 5.0,
        "llm_calls": 1.0,
    }
    assert row["_pipeline_meta"] == {"_routing_tier_used": "standard"}
    # Trace counters: what was measured, None for what was not.
    assert row["_trace"]["sparse.hits"] == 4 and row["_trace"]["n_search_queries"] == 1
    assert row["_trace"]["llm_calls.gate"] == 0
    assert row["_trace"]["embedding.dim"] == result.system["embedder_dim"]
    assert row["_trace"]["compression.ratio"] is None
    assert set(recording.TRACE_COUNTERS) <= set(row["_trace"])
    (ir_row,) = retrieval_rows(result)
    for name in ("_config_sha256", "_git_commit", "_task_seed", "_design_seed", "_trace"):
        assert name in ir_row, name
    assert ir_row["_pipeline_stage_ms"]["hyde_ms"] == 12.5
    assert ir_row["_config_sha256"] == result.system["resolved_config"]["retrieval"]["sha256"]


def _unpack(config):
    return {
        "settings": config["settings"],
        "components": config["components"],
        "harness": config["harness"],
        "profile": config["profile"],
        "models": config["models"],
    }


def test_the_generation_context_can_be_held_fixed(harness):
    result = harness.run(
        corpus(12, 1),
        [sample(0)],
        overrides={"generation_fixed_context": True, "similarity_threshold": 0.4},
    )
    (call,) = harness.pipeline.calls
    assert call["config"]["similarity_threshold"] == 0.0
    assert call["config"]["chunk_cite_retrieval"]["strategy"] == "fixed"
    (row,) = generation_rows(result)
    assert row["final_context_n"] == 5.0
    harness_record = result.system["resolved_config"]["generation"]["config"]["harness"]
    assert harness_record["generation_context_k"] == 5


# -- the abstention rule ---------------------------------------------------------


def test_an_abstention_on_an_answerable_question_scores_zero_and_has_no_faithfulness(harness):
    harness.generator.common = "I don't know."
    result = harness.run(corpus(12, 1), [sample(0)])
    (row,) = generation_rows(result)
    assert row["abstained_pipeline"] == 1.0
    assert row["correct_pipeline"] == 0.0
    assert row["faithfulness_abst0_pipeline"] == 0.0
    assert "faithfulness_pipeline" not in row and "faithfulness" not in row
    assert row["claim_count_pipeline"] == 0.0
    # Decided by the rule: the judge was not asked.
    assert not harness.judges.get("primary") or not harness.judges["primary"].prompts


def test_an_abstention_on_an_unanswerable_question_is_correct(harness):
    harness.generator.common = "unanswerable"
    result = harness.run(
        corpus(12, 1), [sample(0, truth="", unanswerable=True)], tracks=("generation",)
    )
    (row,) = generation_rows(result)
    assert row["correct_pipeline"] == 1.0
    assert "faithfulness_abst0_pipeline" not in row


def test_the_rule_on_its_own():
    assert recording.rule_correctness("I don't know.", unanswerable=False) == 0.0
    assert recording.rule_correctness("unanswerable", unanswerable=True) == 1.0
    assert recording.rule_correctness("Paris", unanswerable=True) == 0.0
    assert recording.rule_correctness("Paris", unanswerable=False) is None
    assert recording.rule_correctness("", unanswerable=False) is None
    assert not recording.is_abstention_answer("")
    assert recording.is_abstention_answer("Based on the context, there is no information on that.")
    assert not recording.is_abstention_answer("Paris. There is no mention of the year.")

    row = {"abstained_pipeline": 1.0, "faithfulness_pipeline": 1.0}
    recording.apply_abstention_rule(row, "_pipeline", answerable=True)
    assert row == {"abstained_pipeline": 1.0, "faithfulness_abst0_pipeline": 0.0}
    row = {"abstained_pipeline": 0.0, "faithfulness_pipeline": 0.8}
    recording.apply_abstention_rule(row, "_pipeline", answerable=True)
    assert row["faithfulness_abst0_pipeline"] == 0.8


def test_claim_count_counts_statements():
    from lasagna.knowledge_evaluation_sdk.answer_metrics import claim_count

    assert claim_count("Paris [1]. It is in France; it has 2M people.") == 3
    assert claim_count("- one\n- two") == 2
    assert claim_count("") == 0 and claim_count("I don't know.") == 0


# -- the second judge ------------------------------------------------------------


def test_a_second_judge_scores_its_subset_under_its_own_names(harness, monkeypatch):
    monkeypatch.setenv("RAG_EVAL_SECOND_JUDGE_MODEL", "other-family-judge")
    monkeypatch.setenv("RAG_EVAL_SECOND_JUDGE_QUERY_IDS", "q1, q2")
    harness.generator.common = "tardigrade"
    result = harness.run(corpus(12, 1), [sample(0), sample(1), sample(2)])
    assert result.error is None, result.error
    rows = {r["_sample_id"]: r for r in generation_rows(result)}
    assert "faithfulness_pipeline_judge2" not in rows["q0"]
    assert "correct_pipeline_judge2" not in rows["q0"]
    for qid in ("q1", "q2"):
        row = rows[qid]
        assert row["faithfulness_pipeline_judge2"] == 0.5
        assert row["faithfulness_common_judge2"] == 0.5
        assert row["faithfulness_abst0_pipeline_judge2"] == 0.5
        assert row["correct_pipeline_judge2"] == 1.0
        assert row["_judge2_models"][0]["model"] == "judge-second-2026-02"
    # The primary judge's scores are untouched.
    assert all(r["faithfulness_pipeline"] == 1.0 for r in rows.values())
    assert result.metrics["faithfulness_pipeline"] == 1.0
    assert result.metrics["faithfulness_pipeline_judge2"] == 0.5
    second = [j for j in Judge.judged if j["judge"] == "second"]
    assert [len(j["answers"]) for j in second] == [2]
    assert len(harness.judges["second"].prompts) == 2


def test_a_second_judge_needs_a_model(monkeypatch):
    from lasagna.core.config import ConfigError, eval_recording_settings

    monkeypatch.delenv("RAG_EVAL_SECOND_JUDGE_MODEL", raising=False)
    monkeypatch.setenv("RAG_EVAL_SECOND_JUDGE_QUERY_IDS", "q1")
    with pytest.raises(ConfigError, match="SECOND_JUDGE_MODEL"):
        eval_recording_settings()


def test_the_subset_can_be_a_file(monkeypatch, tmp_path):
    from lasagna.core.config import eval_recording_settings

    path = tmp_path / "ids.txt"
    path.write_text("# fixed subset\nq3\nq1\nq3\n")
    monkeypatch.setenv("RAG_EVAL_SECOND_JUDGE_MODEL", "m")
    monkeypatch.setenv("RAG_EVAL_SECOND_JUDGE_QUERY_IDS", f"@{path}")
    settings = eval_recording_settings()
    assert settings.second_judge_query_ids == ("q3", "q1")
    assert settings.record()["second_judge_query_ids"]["n"] == 2


def test_a_speculative_level_that_reports_its_run_is_read_from_it(harness, monkeypatch):
    """The agentic package's ``from_config(...).run`` returns the verified draft, the
    passages it was written from and a trace: the final context is those passages,
    and the counters are the trace's."""
    from types import SimpleNamespace

    from lasagna.agentic import speculative_rag

    seen = {}

    class _Spec:
        @classmethod
        def from_config(cls, config, llm):
            seen["config"] = config
            return cls()

        async def run(self, query, contexts):
            seen["contexts"] = list(contexts)
            return SimpleNamespace(
                answer="tardigrade (verified)",
                final_contexts=[contexts[3], contexts[1]],
                trace={
                    "method": "speculative",
                    "counters": {
                        "speculative.drafts": 3,
                        "speculative.verifier_calls": 3,
                        "llm_calls.gate": 6,
                    },
                },
            )

    monkeypatch.setattr(speculative_rag, "SpeculativeRAG", _Spec)
    result = harness.run(
        corpus(12, 1),
        [sample(0, gold=("d1", "d7"))],
        overrides={"enable_speculative_rag": True, "use_agentic_rag": False},
    )
    assert result.error is None, result.error
    (row,) = generation_rows(result)
    assert seen["config"]["enable_speculative_rag"] is True
    assert len(seen["contexts"]) == 10
    assert row["_answer_pipeline"] == "tardigrade (verified)"
    assert [c["doc_id"] for c in row["_final_context"]] == ["d3", "d1"]
    assert row["gold_recall_final_context"] == 0.5
    (common_prompt,) = [p for p in harness.generator.prompts if p.startswith(COMMON_OPENING)]
    assert "Document 3" in common_prompt and "Document 5" not in common_prompt
    assert row["_trace"]["speculative.drafts"] == 3
    assert row["_trace"]["llm_calls.gate"] == 6


def test_a_speculative_level_that_fails_has_no_answer_of_its_own(harness, monkeypatch):
    """No fallback to a single pass: the failure is recorded and the common answer stays."""
    from lasagna.agentic import speculative_rag

    class _Spec:
        @classmethod
        def from_config(cls, config, llm):
            return cls()

        async def run(self, query, contexts):
            raise ValueError("Speculative RAG verification failed: no score")

    monkeypatch.setattr(speculative_rag, "SpeculativeRAG", _Spec)
    result = harness.run(
        corpus(12, 1),
        [sample(0)],
        overrides={"enable_speculative_rag": True, "use_agentic_rag": False},
    )
    (row,) = generation_rows(result)
    assert row["_answer_pipeline"] == "" and row["answer_failed_pipeline"] == 1.0
    assert "verification failed" in row["_generation_errors"]["pipeline"]
    assert row["_answer_common"] == "Lisbon"
    assert "1 of 1 answers could not be generated" in result.error
