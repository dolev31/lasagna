"""The three agentic gate levels run their own mechanism, fail closed, and say what they did.

* **CRAG** (``enable_crag`` with the agent loop off): a retrieval evaluator
  grades the passages and takes one of three actions. The router used to
  downgrade its tier to standard, so CRAG never ran.
* **Self-RAG-style** (``agentic_pipeline: self_rag``): prompted reflection,
  plus refinement when no answer passes it. The structured graph's quality
  gates used to pass an answer whenever their call failed or their reply named
  no label.
* **Speculative** (``enable_speculative_rag``, the loop off): drafts from
  passage subsets and a verifier that picks one, with the drafter's and the
  verifier's models recorded. Unverifiable drafts used to score a neutral 0.5.

Every LLM here is scripted, so a test fixes the grades and the reflections and
checks the action taken, the passages the answer was written from, and the
number of LLM calls the level's definition implies.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from lasagna.agentic.trace import TRACE_KEY, observe_agentic_traces
from lasagna.core.registry import registry
from lasagna.core.strict import strict
from lasagna.retrieval.routing.router import QueryRouter, RoutingTier
from tests._loop_stubs import ArmConfig, ScriptedLLM, hit, install_backend, pipeline_input

Q = "Where did Joe Biden go to law school?"
REWRITTEN = "Joe Biden law school"

D1 = hit("d1", "Biden was a senator from Delaware.")
D2 = hit("d2", "Delaware is a small state.")
D3 = hit("d3", "Biden was vice president.")
GOLD = hit("g1", "GOLD: Biden graduated from Syracuse University College of Law in 1968.")


class Named(ScriptedLLM):
    """A scripted model with a model name, as a provider's chat model has one."""

    def __init__(self, replies, model_name="scripted-model"):
        super().__init__(replies)
        self.model_name = model_name


def first_passage_answer(prompt: str) -> str:
    """A generator that answers from the first passage it reads."""
    gold = prompt.find("GOLD:")
    other = min(
        (i for i in (prompt.find("Delaware"), prompt.find("vice president")) if i != -1),
        default=-1,
    )
    if gold != -1 and (other == -1 or gold < other):
        return "Syracuse University College of Law."
    return "Delaware."


def no_gate_answer(passages) -> str:
    """What the level without a gate answers: the same model on the passages searched."""
    return first_passage_answer("\n".join(p.chunk.content for p in passages))


# ---------------------------------------------------------------------------
# Selection: each level reaches its own code path
# ---------------------------------------------------------------------------


def _router_config(**settings):
    base = dict(
        enable_query_routing=True,
        routing_strategy="rule_based",
        routing_default_tier="standard",
        routing_confidence_threshold=0.5,
        routing_allow_tier_override=True,
        use_agentic_rag=False,
        enable_crag=False,
    )
    return SimpleNamespace(**{**base, **settings})


def test_the_router_keeps_the_comprehensive_tier_for_crag():
    route = QueryRouter().route
    crag = route(Q, None, None, _router_config(enable_crag=True), forced_tier="comprehensive")
    assert crag.tier == RoutingTier.COMPREHENSIVE and "enable_crag" in crag.rationale
    # Without CRAG, a comprehensive request with the loop off is still downgraded.
    plain = route(Q, None, None, _router_config(), forced_tier="comprehensive")
    assert plain.tier == RoutingTier.STANDARD


def test_crag_runs_with_query_routing_off():
    # Every arm of the design runs with routing off. The orchestrator forces
    # the comprehensive tier for enable_crag, and a forced tier is read before
    # the "routing disabled" default, so CRAG does not depend on the router
    # choosing that tier itself.
    off = _router_config(enable_crag=True, enable_query_routing=False, routing_default_tier="fast")
    crag = QueryRouter().route(Q, None, None, off, forced_tier="comprehensive")
    assert crag.tier == RoutingTier.COMPREHENSIVE


def test_enable_crag_with_the_loop_off_builds_the_crag_gate_and_no_agent():
    from lasagna.agentic.agentic_rag import AgenticRAG
    from lasagna.agentic.loops.crag import CRAGPipeline

    gate = AgenticRAG(
        llm=Named([]), session_config=ArmConfig(enable_crag=True, use_agentic_rag=False)
    )
    assert isinstance(gate._custom_pipeline, CRAGPipeline)
    # With the loop on, CRAG stays the grading inside the agent's searches.
    loop = AgenticRAG(
        llm=Named([]),
        session_config=ArmConfig(
            enable_crag=True, use_agentic_rag=True, agentic_pipeline="self_rag"
        ),
    )
    assert type(loop._custom_pipeline).__name__ == "SelfRAGPipeline"


def _comprehensive(monkeypatch, config, llm):
    """Run the orchestrator's agentic tier as ``search()`` does, with a scripted model."""
    import lasagna.providers as providers
    from lasagna.api._search_orchestrator import SearchOrchestrator

    monkeypatch.setattr(
        providers, "get_llm_provider", lambda: SimpleNamespace(get_llm=lambda **kw: llm)
    )
    orchestrator = MagicMock(spec=SearchOrchestrator)
    orchestrator._get_session_config.return_value = config
    orchestrator._convert_agentic_results = lambda result, sid: (
        SearchOrchestrator._convert_agentic_results(None, result, sid)
    )
    with patch("lasagna.api._search_orchestrator.get_quota_manager"):
        return SearchOrchestrator._search_comprehensive(
            orchestrator,
            query=Q,
            session_id="arm-session",
            top_k=2,
            min_score=None,
            document_ids=None,
            trace_id=None,
            routing_decision=None,
        )


def test_crag_reaches_its_gate_through_the_agentic_tier(monkeypatch):
    install_backend(monkeypatch, {Q: [D1, GOLD]})
    llm = Named(["correct", "correct", "Syracuse."])
    config = ArmConfig(enable_crag=True, use_agentic_rag=False, max_agent_iterations=3)
    with observe_agentic_traces() as traces:
        results = _comprehensive(monkeypatch, config, llm)

    meta = results[0].chunk.metadata
    assert meta["_agentic_answer"] == "Syracuse."
    assert meta[TRACE_KEY]["method"] == "crag" and meta[TRACE_KEY]["crag_action"] == "correct"
    assert [t["method"] for t in traces] == ["crag"]


def test_self_rag_reaches_its_loop_through_the_agentic_tier(monkeypatch):
    install_backend(monkeypatch, {Q: [GOLD]})
    llm = Named(["[Yes]", "[Relevant]", "Syracuse.", "[Fully supported]", "5"])
    config = ArmConfig(agentic_pipeline="self_rag", use_agentic_rag=True, max_agent_iterations=3)
    with observe_agentic_traces() as traces:
        results = _comprehensive(monkeypatch, config, llm)
    assert results[0].chunk.metadata[TRACE_KEY]["method"] == "self_rag"
    assert [t["method"] for t in traces] == ["self_rag"]


async def test_speculative_reaches_its_drafts_from_an_arms_settings():
    from lasagna.agentic.speculative_rag import SpeculativeRAG

    llm = Named(["Draft.", "0.9"])
    arm = {"enable_speculative_rag": True, "use_agentic_rag": False, "speculative_n_drafts": 1}
    with observe_agentic_traces() as traces:
        result = await SpeculativeRAG.from_config(arm, llm).run(Q, ["p1"])
    assert result.answer == "Draft." and [t["method"] for t in traces] == ["speculative"]


# ---------------------------------------------------------------------------
# CRAG: three actions under the grades that call for them
# ---------------------------------------------------------------------------


def _crag():
    from lasagna.agentic.loops.crag import CRAGPipeline

    return CRAGPipeline()


def _graded(grades: dict):
    """An evaluator that grades by passage id, a rewriter and a first-passage generator."""

    def reply(prompt: str) -> str:
        if prompt.startswith("You are a relevance grader"):
            for marker, grade in grades.items():
                if marker in prompt:
                    return grade
            raise AssertionError(f"no grade scripted for:\n{prompt[-200:]}")
        if "Search query:" in prompt:
            return f"Search query: {REWRITTEN}"
        return first_passage_answer(prompt)

    return reply


async def test_crag_correct_uses_the_passages_as_they_are(monkeypatch):
    backend = install_backend(monkeypatch, {Q: [D1, GOLD]})
    grade = _graded({"Delaware": "incorrect", "GOLD": "Correct."})
    llm = Named([grade] * 3)
    result = await _crag().run(pipeline_input(Q, llm, top_k=2))

    trace = result.metrics.loop_trace
    assert trace["crag_action"] == "correct" and trace["crag_grades"] == ["incorrect", "correct"]
    assert [c["chunk_id"] for c in result.chunks] == ["d1", "g1"]  # as retrieved
    assert [c["query"] for c in backend.calls] == [Q]  # no corrective search
    # One grade per passage, then the answer.
    assert trace["llm_calls"] == 3
    assert trace["llm_calls_by_stage"] == {"evaluate": 2, "generate": 1}
    assert trace["iterations"] == 1
    assert trace["final_context"] == [
        {"chunk_id": "d1", "document_id": "doc-d1"},
        {"chunk_id": "g1", "document_id": "doc-g1"},
    ]
    assert trace["gate_decisions"][0]["action"] == "correct"
    counters = trace["counters"]
    assert counters["gate.crag_action"] == "correct" and counters["gate.crag_evaluations"] == 2
    assert counters["llm_calls.gate"] == 3 and counters["gate.crag_corrective_searches"] == 0
    assert counters["gate.failed_open"] == 0 and counters["gate.errors"] == 0


async def test_crag_incorrect_discards_and_re_retrieves_with_a_rewritten_query(monkeypatch):
    backend = install_backend(monkeypatch, {Q: [D1, D2], REWRITTEN: [D1, GOLD]})
    llm = Named([_graded({"senator": "incorrect", "small state": "incorrect"})] * 5)
    inp = pipeline_input(Q, llm, top_k=2)
    result = await _crag().run(inp)

    trace = result.metrics.loop_trace
    assert trace["crag_action"] == "incorrect"
    assert [c["query"] for c in backend.calls] == [Q, REWRITTEN]
    # The passages graded incorrect are not let back in by the corrective search.
    assert [c["chunk_id"] for c in result.chunks] == ["g1"]
    assert trace["llm_calls"] == 4
    assert trace["llm_calls_by_stage"] == {"evaluate": 2, "rewrite": 1, "generate": 1}
    assert trace["iterations"] == 2
    assert trace["gate_decisions"][1] == {
        "gate": "corrective_retrieval",
        "query": REWRITTEN,
        "added": ["g1"],
    }
    # The scripted grades demand a change: context and answer differ from no gate.
    assert [c["chunk_id"] for c in result.chunks] != ["d1", "d2"]
    assert result.agent_summary == "Syracuse University College of Law."
    assert result.agent_summary != no_gate_answer([D1, D2])


async def test_crag_ambiguous_mixes_kept_and_corrective_passages(monkeypatch):
    backend = install_backend(monkeypatch, {Q: [D1, D2], REWRITTEN: [D2, GOLD]})
    llm = Named([_graded({"senator": "ambiguous", "small state": "incorrect"})] * 5)
    result = await _crag().run(pipeline_input(Q, llm, top_k=2))

    trace = result.metrics.loop_trace
    assert trace["crag_action"] == "ambiguous"
    assert [c["query"] for c in backend.calls] == [Q, REWRITTEN]
    assert [c["chunk_id"] for c in result.chunks] == ["d1", "g1"]
    assert trace["llm_calls"] == 4


async def test_crag_with_nothing_retrieved_is_incorrect_and_re_retrieves(monkeypatch):
    backend = install_backend(monkeypatch, {REWRITTEN: [GOLD]})
    llm = Named([_graded({})] * 2)
    result = await _crag().run(pipeline_input(Q, llm, top_k=2))
    assert result.metrics.loop_trace["crag_action"] == "incorrect"
    assert [c["query"] for c in backend.calls] == [Q, REWRITTEN]
    assert result.metrics.loop_trace["llm_calls"] == 2  # rewrite, answer


async def test_crag_evaluator_fails_closed(monkeypatch):
    install_backend(monkeypatch, {Q: [GOLD], REWRITTEN: [GOLD]})
    with strict(), pytest.raises(RuntimeError, match="retrieval evaluator could not grade"):
        await _crag().run(pipeline_input(Q, Named(["It depends."]), top_k=1))

    # Serving: an unreadable grade counts as ambiguous, never as correct.
    llm = Named(["It depends.", f"Search query: {REWRITTEN}", "Syracuse."])
    result = await _crag().run(pipeline_input(Q, llm, top_k=1))
    trace = result.metrics.loop_trace
    assert trace["crag_action"] == "ambiguous" and trace["evaluator_errors"]


# ---------------------------------------------------------------------------
# Self-RAG-style: reflection, refinement, and gates that fail closed
# ---------------------------------------------------------------------------


def _self_rag():
    return registry.get("agentic_pipeline", "self_rag")


async def test_self_rag_refines_when_no_answer_passes_its_reflection(monkeypatch):
    backend = install_backend(monkeypatch, {Q: [D1], REWRITTEN: [D1, GOLD]})
    llm = Named(
        [
            "[Yes]",
            # round 1, d1: irrelevant and unsupported, so the gate fails
            "[Irrelevant]",
            "Delaware.",
            "[No support / Contradictory]",
            "2",
            # refinement
            f"Search query: {REWRITTEN}",
            # round 2: only the passage not critiqued yet
            "[Relevant]",
            "Syracuse University College of Law.",
            "[Fully supported]",
            "5",
        ]
    )
    config = ArmConfig(self_rag_max_refinements=1, self_rag_passages=2)
    result = await _self_rag().run(pipeline_input(Q, llm, config))

    trace = result.metrics.loop_trace
    assert [c["query"] for c in backend.calls] == [Q, REWRITTEN]
    assert [d["passed"] for d in trace["gate_decisions"] if d["gate"] == "reflection"] == [
        False,
        True,
    ]
    assert trace["refinements"] == 1 and trace["iterations"] == 2
    # 1 judgement + 4 per passage critiqued (2) + 1 rewrite.
    assert trace["llm_calls"] == 10
    assert trace["llm_calls_by_stage"] == {
        "retrieve_judgement": 1,
        "isrel": 2,
        "generate": 2,
        "issup": 2,
        "isuse": 2,
        "rewrite": 1,
    }
    assert trace["final_context"] == [{"chunk_id": "g1", "document_id": "doc-g1"}]
    assert result.agent_summary == "Syracuse University College of Law."
    assert result.agent_summary != no_gate_answer([D1])
    assert trace["models"]["isrel"] == "scripted-model"
    counters = trace["counters"]
    assert counters["gate.reflection_calls"] == 7  # judgement + ISREL, ISSUP, ISUSE twice
    assert counters["gate.refinements"] == 1 and counters["gate.reflection_passed"] == 1
    assert counters["gate.iterations"] == 2 and counters["gate.failed_open"] == 0


async def test_self_rag_without_refinement_is_the_papers_loop(monkeypatch):
    backend = install_backend(monkeypatch, {Q: [D1]})
    llm = Named(["[Yes]", "[Irrelevant]", "Delaware.", "[No support / Contradictory]", "2"])
    result = await _self_rag().run(pipeline_input(Q, llm))
    assert len(backend.calls) == 1 and result.agent_summary == "Delaware."
    assert result.metrics.loop_trace["llm_calls"] == 5  # 1 + 4 per passage


async def test_self_rag_reflection_in_no_label_raises(monkeypatch):
    install_backend(monkeypatch, {Q: [GOLD]})
    with pytest.raises(ValueError, match="relevance critique"):
        await _self_rag().run(pipeline_input(Q, Named(["[Yes]", "Maybe?"])))


def _gate_state(llm, **extra):
    state = {
        "llm": llm,
        "generation": "Syracuse.",
        "original_question": Q,
        "graded_chunks": [SimpleNamespace(content="GOLD: Syracuse.")],
        "quality_check_attempts": 0,
        "session_config": None,
    }
    state.update(extra)
    return state


@pytest.mark.parametrize(
    ("node", "key", "failing"),
    [
        ("check_hallucination_node", "hallucination_check", "not_supported"),
        ("check_answer_quality_node", "answer_quality", "does_not_address"),
    ],
)
async def test_quality_gates_fail_closed_and_raise_under_strict(node, key, failing):
    from lasagna.agentic.nodes import quality_gates

    gate = getattr(quality_gates, node)

    class Down:
        async def ainvoke(self, messages):
            raise ConnectionError("gateway down")

    for llm in (Named(["Looks fine to me."]), Down()):
        out = await gate(_gate_state(llm))
        assert out[key] == failing, "an ungraded answer must not pass the gate"
        assert out["quality_gate_decisions"][-1]["error"]

        retry = Named(["Looks fine to me."]) if isinstance(llm, Named) else Down()
        with strict(), pytest.raises(RuntimeError, match="could not grade"):
            await gate(_gate_state(retry))

    # A real label still passes as before, and is recorded.
    passing = "supported" if key == "hallucination_check" else "addresses_question"
    out = await gate(_gate_state(Named([passing])))
    assert out[key] == passing
    assert out["quality_gate_decisions"] == [
        {"gate": out["quality_gate_decisions"][0]["gate"], "label": passing, "error": ""}
    ]


async def test_a_quality_gate_without_an_llm_raises_under_strict():
    from lasagna.agentic.nodes.quality_gates import check_hallucination_node

    with strict(), pytest.raises(RuntimeError, match="no LLM"):
        await check_hallucination_node(_gate_state(None))


# ---------------------------------------------------------------------------
# Speculative: drafts, a verifier, and the verified draft returned
# ---------------------------------------------------------------------------

CONTEXTS = [
    "Biden was a senator from Delaware.",
    "Delaware is a small state.",
    "Biden was vice president.",
    "GOLD: Biden graduated from Syracuse University College of Law in 1968.",
    "Biden was born in Scranton.",
    "Scranton is in Pennsylvania.",
]


def _verifier(prompt: str) -> str:
    return "0.95" if "Candidate Answer: Syracuse" in prompt else "0.2"


async def test_speculative_returns_the_verified_draft_and_records_both_models(monkeypatch):
    import lasagna.providers as providers
    from lasagna.agentic.speculative_rag import SpeculativeRAG

    drafter = Named([first_passage_answer] * 2, model_name="small-drafter")
    verifier = Named([_verifier] * 2, model_name="large-verifier")
    asked = []

    def get_llm(model_name=None, **kwargs):
        asked.append(model_name)
        return drafter

    monkeypatch.setattr(providers, "get_llm_provider", lambda: SimpleNamespace(get_llm=get_llm))
    arm = {
        "enable_speculative_rag": True,
        "use_agentic_rag": False,
        "speculative_n_drafts": 2,
        "speculative_subset_size": 3,
        "speculative_drafter_model": "small-drafter",
    }
    spec = SpeculativeRAG.from_config(arm, verifier)
    result = await spec.run(Q, CONTEXTS)

    assert asked == ["small-drafter"]
    assert [d.context_indices for d in result.drafts] == [[0, 1, 2], [3, 4, 5]]
    assert result.answer == "Syracuse University College of Law."
    assert result.final_context_indices == [3, 4, 5]
    assert result.final_contexts == CONTEXTS[3:6]
    assert result.models == {"draft": "small-drafter", "verify": "large-verifier"}
    # One draft and one verification per window.
    assert result.llm_calls == 4 and result.llm_calls_by_stage == {"draft": 2, "verify": 2}
    assert result.gate_decisions[0]["selected"] == 1
    assert result.trace["final_context"] == [{"context_index": i} for i in (3, 4, 5)]
    counters = result.trace["counters"]
    assert counters["speculative.drafts"] == 2 and counters["speculative.verifier_calls"] == 2
    assert counters["speculative.drafter_model"] == "small-drafter"
    assert counters["speculative.verifier_model"] == "large-verifier"
    # The answer and its context differ from no gate (the first five, read in order).
    no_gate = first_passage_answer("\n".join(CONTEXTS[:5]))
    assert result.answer != no_gate and result.final_contexts != CONTEXTS[:5]


async def test_speculative_drafter_defaults_to_the_generators_model(monkeypatch):
    from lasagna.agentic.speculative_rag import SpeculativeRAG

    llm = Named([first_passage_answer, _verifier], model_name="generator")
    spec = SpeculativeRAG.from_config(
        {"speculative_n_drafts": 1, "speculative_subset_size": 6}, llm
    )
    answer, drafts = await spec.generate(Q, CONTEXTS)  # the harness's call
    assert answer == "Delaware." and len(drafts) == 1
    assert spec.last_result.models == {"draft": "generator", "verify": "generator"}


async def test_speculative_verification_fails_closed():
    from lasagna.agentic.speculative_rag import SpeculativeRAG

    def spec(replies):
        return SpeculativeRAG(Named(replies), n_drafts=2, subset_size=3)

    with strict(), pytest.raises(RuntimeError, match="verification failed"):
        await spec(["Delaware.", "Syracuse.", "Looks good", "0.9"]).run(Q, CONTEXTS)

    # Serving: an unverified draft is never the answer, even when it came first.
    result = await spec(["Delaware.", "Syracuse.", "Looks good", "0.3"]).run(Q, CONTEXTS)
    assert result.answer == "Syracuse." and result.errors

    # No draft verified: no answer, rather than an unchecked one.
    result = await spec(["Delaware.", "Syracuse.", "?", "?"]).run(Q, CONTEXTS)
    assert result.answer == "" and result.final_contexts == [] and len(result.errors) == 2


async def test_speculative_draft_failure_raises_under_strict():
    from lasagna.agentic.speculative_rag import SpeculativeRAG

    class Down:
        async def ainvoke(self, prompt):
            raise ConnectionError("gateway down")

    with strict(), pytest.raises(RuntimeError, match="draft failed"):
        await SpeculativeRAG(Down(), verifier_llm=Named([]), n_drafts=1).run(Q, CONTEXTS)


def test_no_gate_level_sleeps():
    # Rate limits are the harness's token bucket's job; a fixed pause in a
    # level would be billed as its latency.
    import inspect

    from lasagna.agentic import speculative_rag, trace
    from lasagna.agentic.loops import _base, crag, self_rag
    from lasagna.agentic.nodes import quality_gates

    for module in (speculative_rag, trace, _base, crag, self_rag, quality_gates):
        assert "sleep(" not in inspect.getsource(module), module.__name__
