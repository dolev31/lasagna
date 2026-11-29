"""With document awareness on, the structured graph's answer reads each source document's opening.

The released profiles Balanced and Max-Reliable set ``document_awareness``
(first tokens, 100 of them) and run the structured graph, yet no node of the
graph ever put a document snippet in a prompt: the trace counted 0 on every
question. Now the generate node's context ends, after the numbered passages,
with one line per distinct source document of its passages (at most
``max_documents_in_context``, in passage order): the document's first
``first_tokens_count`` words, read in one query from its leading chunks in the
vector store, under the ids both ingest paths give them. The prompt's own text
is unchanged. The hallucination check grades against the same context, the
trace counts the lines that reached a prompt, and an evaluation appends the
last answer's lines to the final context its judge reads.

With document awareness off, and on the direct path, nothing changes: no
lookup is made and every prompt is what it was.
"""

from __future__ import annotations

import hashlib
import queue
import re
from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage

from lasagna.agentic import document_awareness as da
from lasagna.agentic import trace as agentic_trace
from lasagna.agentic.graph_builder import BuiltinStructuredPipeline
from lasagna.agentic.nodes import generate, quality_gates
from lasagna.agentic.trace import TRACE_KEY
from lasagna.core.strict import strict
from tests import _loop_stubs
from tests._loop_stubs import STORE_COLLECTION, hit, install_backend, pipeline_input, store_document

Q = "Where did Joe Biden study law?"
SESSION = "arm-session"

GOLD = [
    hit(f"g{i}", f"GOLD-{i}: fact {i} on the law school.", document_id=f"doc-g{i}")
    for i in range(8)
]
NOISE = [hit(f"n{i}", f"NOISE-{i}: weather report.", document_id=f"doc-n{i}") for i in range(2)]


def opening_of(doc_id: str) -> str:
    return f"Title of {doc_id}. The {doc_id} article opens with these words about the topic"


def passage(doc_id: str, name: str = "", text: str = "a passage") -> SimpleNamespace:
    return SimpleNamespace(content=text, document_id=doc_id, document_name=name or f"{doc_id}.txt")


def aware(**settings) -> SimpleNamespace:
    values = dict(
        document_awareness_enabled=True,
        enrichment_strategy="first_tokens",
        first_tokens_count=4,
        max_documents_in_context=10,
        include_filename=True,
        collection_name=STORE_COLLECTION,
    )
    values.update(settings)
    return SimpleNamespace(**values)


@pytest.fixture
def store(monkeypatch):
    """The stand-in backend's vector store, counting its queries."""
    install_backend(monkeypatch, {})
    queries = []
    store = _loop_stubs.FakeBackend.store
    original = store.query

    def counted(collection_name, filter_expr=None, output_fields=None, limit=100, **kw):
        queries.append({"collection": collection_name, "filter": filter_expr, "limit": limit})
        return original(collection_name, filter_expr, output_fields, limit, **kw)

    store.query = counted
    store.queries = queries
    return store


# ---------------------------------------------------------------------------
# The snippet lines
# ---------------------------------------------------------------------------


def test_a_line_per_source_document_names_its_passages_and_cuts_the_opening(store):
    store_document("doc-a", ["Alpha one two three four five.", "Six seven."])
    store_document("doc-b", ["Beta one two."])
    chunks = [passage("doc-a", "report.pdf"), passage("doc-b"), passage("doc-a", "report.pdf")]

    lines = da.passage_snippets(chunks, SESSION, aware())

    assert lines == [
        # Cut to first_tokens_count words, with the name: it says more than the id.
        "Source of [1], [3] (report.pdf): Alpha one two three...",
        # Shorter than the cut: whole, no ellipsis; "doc-b.txt" only repeats the id.
        "Source of [2]: Beta one two.",
    ]
    assert len(store.queries) == 1  # every document in one query
    assert da.snippet_section(lines) == "\n".join([da.SNIPPET_HEADER, *lines])


def test_the_opening_joins_the_leading_chunks_without_overlap_or_contextual_prefix(store):
    text = "w0 w1 w2 w3 w4 w5 w6 w7 w8 w9"
    first, second = text[:14], text[9:]  # "w0 w1 w2 w3 w4" and "w3 w4 w5 ...": overlap
    store_document("doc-a", [f"CONTEXT FOR A\n\n{first}"], context="CONTEXT FOR A")
    store.collections[STORE_COLLECTION][0]["metadata"].update(start_char=0, end_char=14)
    store.insert(
        STORE_COLLECTION,
        [
            {
                "chunk_id": "doc-a_chunk_1",
                "document_id": "doc-a",
                "session_id": SESSION,
                "content": second,
                "metadata": {"start_char": 9, "end_char": len(text)},
            }
        ],
    )
    (line,) = da.passage_snippets([passage("doc-a")], SESSION, aware(first_tokens_count=100))
    assert line == f"Source of [1]: {text}"


def test_only_the_first_documents_up_to_the_cap_get_a_line(store):
    for i in range(12):
        store_document(f"doc-{i}", [opening_of(f"doc-{i}")])
    # Passage order: doc-5 first, a repeat of doc-5 later, then the rest.
    order = [5, 3, 5, 9, 0, 1, 2]
    chunks = [passage(f"doc-{i}") for i in order]

    lines = da.passage_snippets(chunks, SESSION, aware(max_documents_in_context=3))

    assert [line.split(":")[0] for line in lines] == [
        "Source of [1], [3]",
        "Source of [2]",
        "Source of [4]",
    ]
    assert "doc-5" in lines[0] and "doc-3" in lines[1] and "doc-9" in lines[2]
    # Only the three documents' leading chunks were asked for, by primary key alone.
    (query,) = store.queries
    assert query["filter"].field == "chunk_id" and not query["filter"].children
    assert {w.split("_chunk_")[0] for w in query["filter"].value} == {"doc-5", "doc-3", "doc-9"}


def test_a_row_of_another_session_with_the_same_id_is_not_used(store):
    store_document("doc-a", ["Theirs: another corpus opens here."], session_id="other-session")
    # Only another session holds the id: no line.
    assert da.passage_snippets([passage("doc-a")], SESSION, aware()) == []
    store_document("doc-a", ["Ours: this corpus opens here."])
    assert da.passage_snippets([passage("doc-a")], SESSION, aware()) == [
        "Source of [1]: Ours: this corpus opens..."
    ]
    # The session is read from the metadata when the row has no column for it.
    for row in store.collections[STORE_COLLECTION]:
        row.pop("session_id")
    assert da.passage_snippets([passage("doc-a")], SESSION, aware()) == [
        "Source of [1]: Ours: this corpus opens..."
    ]
    assert all(q["filter"].field == "chunk_id" for q in store.queries)


def test_when_other_sessions_fill_a_whole_read_the_store_selects_ours(store, monkeypatch):
    monkeypatch.setattr(da, "_LOOKUP_ROWS", 2)
    store_document("doc-a", ["Theirs: another corpus opens here."], session_id="other-session")
    store_document("doc-a", ["Third: yet another opening."], session_id="third-session")
    store_document("doc-a", ["Ours: this corpus opens here."])
    assert da.passage_snippets([passage("doc-a")], SESSION, aware()) == [
        "Source of [1]: Ours: this corpus opens..."
    ]
    first, second = (q["filter"] for q in store.queries)
    assert first.field == "chunk_id" and not first.children
    assert any(c.field == "session_id" for c in second.children)


def test_a_document_without_a_stored_first_chunk_gets_no_line(store):
    store_document("doc-a", [opening_of("doc-a")])
    lines = da.passage_snippets([passage("web-1"), passage("doc-a")], SESSION, aware())
    assert lines == ["Source of [2]: Title of doc-a. The..."]


def test_off_reads_nothing_and_gives_no_line(store):
    store_document("doc-a", [opening_of("doc-a")])
    assert (
        da.passage_snippets([passage("doc-a")], SESSION, aware(document_awareness_enabled=False))
        == []
    )
    assert da.passage_snippets([passage("doc-a")], SESSION, None) == []
    assert store.queries == []


def test_a_failed_read_raises_under_strict_stages_and_is_recorded_otherwise(store):
    def broken(*args, **kwargs):
        raise ConnectionError("store down")

    store.query = broken
    with strict():
        with pytest.raises(RuntimeError, match="opening text.*store down"):
            da.passage_snippets([passage("doc-a")], SESSION, aware())

    recorder = agentic_trace.GraphTrace()
    with agentic_trace.graph_node(recorder, "generate"):
        assert da.passage_snippets([passage("doc-a")], SESSION, aware()) == []
    assert recorder.errors == [{"stage": "generate", "error": "ConnectionError: store down"}]


def test_another_strategy_reads_the_first_tokens_too(store):
    store_document("doc-a", [opening_of("doc-a")])
    lines = da.passage_snippets(
        [passage("doc-a")], SESSION, aware(enrichment_strategy="llm_summary")
    )
    assert lines == ["Source of [1]: Title of doc-a. The..."]


# ---------------------------------------------------------------------------
# Through the graph: the answer, the hallucination check, the trace, the judge
# ---------------------------------------------------------------------------

KINDS = (
    ("refine", "extract only the information that is directly relevant"),
    ("generate", "knowledge-retrieval assistant"),
    ("hallucination", "hallucination auditor"),
    ("quality", "answer quality evaluator"),
)


class RecordingLLM:
    """Replies by the kind of prompt and keeps every prompt it was sent."""

    model_name = "scripted-graph-model"

    def __init__(self, generate="Syracuse [1].", hallucination="supported"):
        self.replies = {
            "generate": generate,
            "hallucination": hallucination,
            "quality": "addresses_question",
        }
        self.prompts = []

    async def ainvoke(self, messages, **kwargs):
        prompt = messages[-1].content
        kind = next(k for k, marker in KINDS if marker in prompt)
        self.prompts.append((kind, prompt))
        if kind == "refine":
            found = re.search(r"(GOLD|NOISE)-\d+[^\n]*", prompt)
            return AIMessage(
                content="NOT_RELEVANT" if found.group(1) == "NOISE" else found.group(0)
            )
        return AIMessage(content=self.replies[kind])

    def sent(self, kind):
        return [p for k, p in self.prompts if k == kind]


def graph_config(**settings):
    values = dict(
        enable_hallucination_check=True,
        enable_answer_quality_check=True,
        max_quality_check_attempts=2,
        max_agent_iterations=3,
        chunk_refinement_method="auto",
        auto_refine_avg_length_threshold=1000,
        auto_refine_chunk_count_threshold=7,
        refinement_model={"platform": "fake", "model_name": "refiner"},
        agent_temperature=0.0,
        enable_crag=False,
        crag_web_search_fallback=False,
        chunk_cite_retrieval={"strategy": "fixed", "fixed_size": 20},
        enable_query_decomposition=False,
        enable_hyde=False,
        agentic_hyde_strategy="off",
        use_final_search=False,
        enable_context_compression=False,
        coverage_scorer_mode="keyword",
        document_awareness_enabled=True,
        first_tokens_count=4,
        max_documents_in_context=5,
        collection_name=STORE_COLLECTION,
    )
    values.update(settings)
    return SimpleNamespace(**values)


@pytest.fixture
def graph_world(monkeypatch):
    from lasagna.agentic.nodes import refine_chunks, retrieve

    install_backend(monkeypatch, {Q: GOLD[:4] + NOISE + GOLD[4:]})
    for i in range(8):
        store_document(f"doc-g{i}", [opening_of(f"doc-g{i}")])
    monkeypatch.setattr(retrieve, "_embed_query_for_dedup", lambda query: None)
    monkeypatch.setattr(retrieve, "_find_semantically_similar_query", lambda *a, **k: None)
    world = SimpleNamespace(llm=None)
    monkeypatch.setattr(
        refine_chunks,
        "get_llm_provider",
        lambda: SimpleNamespace(get_chat_model=lambda *a, **k: world.llm),
    )
    return world


async def run_graph(world, llm, cfg):
    world.llm = llm
    with agentic_trace.observe_agentic_traces() as seen:
        result = await BuiltinStructuredPipeline().run(pipeline_input(Q, llm, cfg, top_k=10))
    return result, seen


def between(prompt: str, start: str, end: str) -> str:
    return prompt.split(start, 1)[1].split(end, 1)[0]


def numbered(texts):
    return "\n\n".join(f"[{i}]\n{t}" for i, t in enumerate(texts, 1))


#: The passages the answer is written from: the gold ones, after refinement.
KEPT = [f"GOLD-{i}: fact {i} on the law school." for i in range(8)]


async def test_the_answer_and_its_hallucination_check_read_the_snippets_and_the_trace_counts_them(
    graph_world,
):
    llm = RecordingLLM()
    result, seen = await run_graph(graph_world, llm, graph_config())
    trace = result.metrics.loop_trace

    # Five of the eight documents (the cap), each with its file name.
    lines = [f"Source of [{i + 1}] (g{i}.txt): Title of doc-g{i}. The..." for i in range(5)]
    context = numbered(KEPT) + "\n\n" + da.snippet_section(lines)
    (answer_prompt,) = llm.sent("generate")
    (check_prompt,) = llm.sent("hallucination")
    # The template's own text, filled with the passages and then the lines.
    assert answer_prompt == generate._GENERATION_PROMPT.format(question=Q, context=context)
    # The hallucination check grades against exactly what the answer read.
    assert between(check_prompt, "## Source Documents\n", "\n\n## Generated Answer") == context

    # Five lines in the answer's prompt and five in the check's.
    assert trace["document_awareness_snippets"] == 10
    assert trace["counters"]["graph.document_awareness_snippets"] == 10
    assert trace["document_awareness_context"] == lines
    assert trace["errors"] == []
    assert seen == [trace] and result.chunks[0]["metadata"][TRACE_KEY] == trace


async def test_a_regenerated_answer_counts_its_own_lines(graph_world):
    llm = RecordingLLM()
    llm.replies["quality"] = "does_not_address"  # one regeneration, then the cap
    result, _ = await run_graph(graph_world, llm, graph_config(max_quality_check_attempts=4))
    trace = result.metrics.loop_trace
    n_answers, n_checks = len(llm.sent("generate")), len(llm.sent("hallucination"))
    assert n_answers >= 2 and n_checks >= 2
    assert trace["document_awareness_snippets"] == 5 * (n_answers + n_checks)


async def test_the_judge_reads_the_passages_then_the_snippet_lines(graph_world):
    from lasagna.api._search_orchestrator import SearchOrchestrator
    from lasagna.knowledge_evaluation_sdk import recording

    llm = RecordingLLM()
    result, _ = await run_graph(graph_world, llm, graph_config())
    results = SearchOrchestrator._convert_agentic_results(None, result, SESSION)
    first = recording.first_metadata(results)
    final = recording.final_context_from_metadata(first, results)

    # The trace keeps the prompt's lines; the record drops their passage
    # numbers, which number the prompt's passages, not the final context's.
    prompt_lines = result.metrics.loop_trace["document_awareness_context"]
    assert prompt_lines[0] == "Source of [1] (g0.txt): Title of doc-g0. The..."
    recorded = [
        f"Opening text of a source document (g{i}.txt): Title of doc-g{i}. The..." for i in range(5)
    ]
    assert [t for t, _ in final] == KEPT + recorded
    assert recording.final_context_parts(first, results) == (final[:8], recorded)
    # The lines name no document: gold recall counts the passages only.
    assert [d for _, d in final] == [f"doc-g{i}" for i in range(8)] + [None] * 5
    assert recording.gold_recall(["doc-g7", "doc-x"], [d for _, d in final]) == 0.5
    counters = recording.trace_counters(first, results, {}, {}, [])
    assert counters["graph.document_awareness_snippets"] == 10


def test_a_recorded_line_drops_only_the_passage_numbers():
    assert (
        da.recorded_snippet("Source of [1], [3] (a [2] b.pdf): Text [4] here...")
        == "Opening text of a source document (a [2] b.pdf): Text [4] here..."
    )
    assert (
        da.recorded_snippet("Source of [12]: Text.") == "Opening text of a source document: Text."
    )


async def test_off_the_graph_prompts_are_what_they_were(graph_world):
    def no_read(*args, **kwargs):
        raise AssertionError("the store was read with document awareness off")

    _loop_stubs.FakeBackend.store.query = no_read
    llm = RecordingLLM()
    result, _ = await run_graph(graph_world, llm, graph_config(document_awareness_enabled=False))
    trace = result.metrics.loop_trace
    assert trace["errors"] == []

    (answer_prompt,) = llm.sent("generate")
    (check_prompt,) = llm.sent("hallucination")
    assert answer_prompt == generate._GENERATION_PROMPT.format(question=Q, context=numbered(KEPT))
    assert check_prompt == quality_gates._HALLUCINATION_PROMPT.format(
        context=numbered(KEPT), generation="Syracuse [1]."
    )
    assert (
        trace["document_awareness_snippets"] == 0 and trace["document_awareness_enabled"] is False
    )
    assert "document_awareness_context" not in trace


async def test_off_the_generate_node_returns_the_fields_it_always_did(store):
    store_document("doc-a", [opening_of("doc-a")])
    chunks = [passage("doc-a", text="GOLD-0: fact.")]
    llm = RecordingLLM()
    base = {"llm": llm, "original_question": Q, "graded_chunks": chunks, "session_id": SESSION}

    off = await generate.generate_node(
        {**base, "session_config": aware(document_awareness_enabled=False)}
    )
    assert set(off) == {"generation", "agent_summary", "generation_citations", "timing_spans"}
    on = await generate.generate_node({**base, "session_config": aware()})
    assert on["document_awareness_context"] == ["Source of [1]: Title of doc-a. The..."]
    off_prompt, on_prompt = llm.sent("generate")
    assert off_prompt == generate._GENERATION_PROMPT.format(
        question=Q, context="[1]\nGOLD-0: fact."
    )
    assert on_prompt.startswith(off_prompt.split("\n\n## Answer")[0])


# ---------------------------------------------------------------------------
# What stays as it was
# ---------------------------------------------------------------------------


def test_the_prompt_templates_are_unchanged():
    # The texts before this change; the answer prompt's sha256 is frozen.
    shas = {
        "generate": "fe6d9487ac2d97f86f41dc6476b4431081a60c6263f32e3c3d3c4f7c534f6983",  # pragma: allowlist secret
        "check_hallucination": "75bd128cba60134fa189312d278be65ed20d4f5a4381e4bf7c78304eecdf80eb",  # pragma: allowlist secret
    }
    for name, text in (
        ("generate", generate._GENERATION_PROMPT),
        ("check_hallucination", quality_gates._HALLUCINATION_PROMPT),
    ):
        assert hashlib.sha256(text.encode()).hexdigest() == shas[name], name
    from lasagna.agentic.prompts import NODE_PLACEHOLDERS

    assert NODE_PLACEHOLDERS["generate"] == {"question", "context"}
    assert NODE_PLACEHOLDERS["check_hallucination"] == {"context", "generation"}


def test_the_direct_path_and_the_loops_read_the_final_context_as_before():
    from lasagna.knowledge_evaluation_sdk import recording

    results = [
        SimpleNamespace(
            chunk=SimpleNamespace(
                chunk_id=f"c{i}", content=f"P{i}", document_id=f"d{i}", metadata={}
            ),
            document=None,
        )
        for i in range(2)
    ]
    # Direct: no trace, so the harness uses the passages the search returned.
    assert recording.final_context_from_metadata({}, results) is None
    # A loop's trace (CRAG here) has no snippet lines: the passages only.
    loop = {
        "method": "crag",
        "final_context": [
            {"chunk_id": "c1", "document_id": "d1"},
            {"chunk_id": "c0", "document_id": "d0"},
        ],
    }
    assert recording.final_context_from_metadata({"_agentic_loop": loop}, results) == [
        ("P1", "d1"),
        ("P0", "d0"),
    ]
    # Only the graph's generate node builds snippet lines.
    import pathlib

    import lasagna

    root = pathlib.Path(lasagna.__file__).parent
    callers = sorted(
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if "passage_snippets(" in p.read_text(encoding="utf-8")
    )
    assert callers == ["agentic/document_awareness.py", "agentic/nodes/generate.py"]


# ---------------------------------------------------------------------------
# On an index the evaluation's corpus ingest built (Milvus Lite)
# ---------------------------------------------------------------------------

LITE_SESSION = "bench_corpus_test"
LITE_COLLECTION = "da_lite_collection"


class ContextLLM:
    """Writes a contextual-retrieval context for any chunk."""

    model_name = "stub-context"
    temperature = 0.0
    max_tokens = 64

    def invoke(self, prompt):
        return SimpleNamespace(
            content="CTXWORD situates this chunk", response_metadata={"finish_reason": "stop"}
        )


def test_the_snippet_reads_an_ingested_hierarchical_contextual_index(tmp_path, monkeypatch):
    from lasagna.api import rag_backend
    from lasagna.knowledge_evaluation_sdk._fast_ingest import (
        _chunk_one_doc,
        _embed_stage,
        _insert_stage,
    )
    from lasagna.processing.enrichment import IngestEnrichment
    from tests._document_harness import FakeEmbedder, LiteVectors
    from tests.test_fast_ingest import MockConfig

    sentences = [
        f"Sentence {i} of the article tells fact number {i} in plain words." for i in range(40)
    ]
    text = "Hurricane Katrina\n\n" + " ".join(sentences)
    # The Balanced and Max-Reliable geometry: 2000-character parents, 500-character
    # children with 50 characters of overlap, and a written context on each chunk.
    config = MockConfig(
        chunking_strategy="hierarchical",
        enable_hierarchical=True,
        enable_contextual_retrieval=True,
        parent_chunk_size=2000,
        child_chunk_size=500,
    )
    enrichment = IngestEnrichment(
        SimpleNamespace(contextual_max_document_chars=50_000), llm=ContextLLM(), strict=True
    )
    doc_id, chunks, parents = _chunk_one_doc(
        "k1", text, "doc_katrina", LITE_SESSION, "doc_katrina.txt", config, enrichment=enrichment
    )
    assert parents and len(chunks) > 3 and chunks[0]["content"].startswith("CTXWORD")
    assert chunks[1]["metadata"]["start_char"] < chunks[0]["metadata"]["end_char"]  # overlap

    # The ingest's own stages give the ids and write the rows.
    chunk_q, insert_q = queue.Queue(), queue.Queue()
    chunk_q.put((doc_id, chunks, text))
    _embed_stage(chunk_q, insert_q, FakeEmbedder("m", 8), 64, 1, False, False, 4000)
    vectors = LiteVectors(str(tmp_path / "lite.db"))
    inserted, ids = _insert_stage(
        insert_q, vectors, LITE_COLLECTION, 64, None, LITE_SESSION, False, None
    )
    assert inserted == len(chunks) and ids == {doc_id}

    monkeypatch.setattr(
        rag_backend,
        "RAGBackend",
        lambda: SimpleNamespace(get_vector_backend=lambda s=None: vectors),
    )
    cfg = aware(first_tokens_count=100, collection_name=LITE_COLLECTION)
    (line,) = da.passage_snippets([passage("doc_katrina", "doc_katrina.txt")], LITE_SESSION, cfg)

    expected = " ".join(text.split()[:100]) + "..."
    assert line == f"Source of [1]: {expected}"
    assert "CTXWORD" not in line
    assert da.passage_snippets([passage("doc_katrina")], "nobody", cfg) == []

    # Another session writes a row with the same chunk id into the collection.
    # Milvus Lite then returns that row for the id, and it is not used for ours.
    from lasagna.vector_backends.filters import FilterExpression

    other = {
        "chunk_id": "doc_katrina_chunk_0",
        "document_id": "doc_katrina",
        "session_id": "other-session",
        "content": "OTHER corpus opening.",
        "embedding": [float(x) for x in chunks[0]["embedding"]],
        "metadata": {"session_id": "other-session", "start_char": 0, "end_char": 21},
    }
    vectors.insert(LITE_COLLECTION, [other])
    (visible,) = vectors.query(
        LITE_COLLECTION, FilterExpression.eq("chunk_id", "doc_katrina_chunk_0"), limit=10
    )
    assert visible["session_id"] == "other-session"
    assert da.passage_snippets([passage("doc_katrina")], LITE_SESSION, cfg) == []
    # The other session reads its own row, and none of ours.
    assert da.passage_snippets([passage("doc_katrina")], "other-session", cfg) == [
        "Source of [1]: OTHER corpus opening."
    ]


# ---------------------------------------------------------------------------
# In the evaluation's row: the judge and the common answer read the lines,
# final_context_n counts the passages
# ---------------------------------------------------------------------------

PROMPT_LINES = [
    "Source of [1], [2] (a.pdf): Tardigrades open the article.",
    "Source of [3]: Water bears.",
]
RECORDED_LINES = [
    "Opening text of a source document (a.pdf): Tardigrades open the article.",
    "Opening text of a source document: Water bears.",
]


@pytest.fixture
def harness(monkeypatch):
    """The live generation loop over a stand-in pipeline, generator and judge."""
    import asyncio

    import lasagna.providers as providers
    from lasagna.api import rag_backend
    from lasagna.core import pipeline as pipeline_mod
    from lasagna.knowledge_evaluation_sdk import answer_metrics
    from lasagna.knowledge_evaluation_sdk import experiment as exp
    from lasagna.knowledge_evaluation_sdk.benchmarks._base import BenchmarkSample
    from lasagna.knowledge_evaluation_sdk.runner import BenchmarkTask

    exp_ragas = pytest.importorskip("lasagna.knowledge_evaluation_sdk.ragas_evaluator")
    seen = SimpleNamespace(judged_contexts=[], prompts=[])

    class Pipeline:
        _config = {"enable_hybrid_search": False}
        _component_names: dict = {}
        _instances: dict = {}

        def __init__(self, lines):
            self.lines = lines

        def query(self, question, top_k, session_id, config):
            loop = {
                "method": "structured_graph",
                "final_context": [
                    {"chunk_id": "c0", "document_id": "v1"},
                    {"chunk_id": "c1", "document_id": "v2"},
                ],
            }
            if self.lines:
                loop["document_awareness_context"] = list(self.lines)
            meta = {
                "_routing_tier_used": "comprehensive",
                "_agentic_answer": "tardigrade [1]",
                "_agentic_loop": loop,
            }
            return [
                SimpleNamespace(
                    chunk=SimpleNamespace(
                        chunk_id="c0", document_id="v1", content="Tardigrades P0.", metadata=meta
                    ),
                    score=1.0,
                ),
                SimpleNamespace(
                    chunk=SimpleNamespace(
                        chunk_id="c1", document_id="v2", content="Water bears P1.", metadata={}
                    ),
                    score=0.9,
                ),
            ]

    class Generator:
        async def ainvoke(self, prompt):
            seen.prompts.append(str(prompt))
            return SimpleNamespace(content="tardigrade")

        def invoke(self, prompt):
            seen.prompts.append(str(prompt))
            return SimpleNamespace(content="tardigrade")

    class Judge:
        def __init__(self, llm=None):
            pass

        def evaluate_detailed(self, questions, answers, contexts, ground_truths=None, **kw):
            seen.judged_contexts.extend(contexts)
            rows = [{"faithfulness": 1.0} for _ in answers]
            return exp_ragas.DetailedEvalResult(aggregate={"faithfulness": 1.0}, per_sample=rows)

    async def ingested(*a, **k):
        return {
            "session_id": "bench_corpus_test",
            "corpus_to_valid": {"d1": "v1", "d2": "v2"},
            "valid_to_corpus": {"v1": "d1", "v2": "d2"},
            "corpus_fingerprint": "fp",
        }

    async def released(*a, **k):
        return None

    monkeypatch.setattr(exp, "_ensure_corpus_ingested", ingested)
    monkeypatch.setattr(exp, "_release_corpus", released)
    monkeypatch.setattr(
        exp,
        "_apply_overrides_to_pipeline",
        lambda pipeline, overrides, session_id: pipeline._config.update(overrides or {}),
    )
    monkeypatch.setattr(
        rag_backend,
        "get_rag_backend",
        lambda: SimpleNamespace(embedding_manager=SimpleNamespace(model_name="m", dimension=4)),
    )
    model = Generator()
    monkeypatch.setattr(
        providers,
        "get_llm_provider",
        lambda: SimpleNamespace(
            get_llm=lambda *a, **k: model, get_chat_model=lambda *a, **k: model
        ),
    )
    monkeypatch.setattr(exp_ragas, "RAGASEvaluator", Judge)
    monkeypatch.setattr(exp, "_build_judge_llm", lambda: None)
    monkeypatch.setenv("RAG_EVAL_SIMILARITY_MODEL", "stub")
    monkeypatch.setattr(
        answer_metrics, "load_similarity_encoder", lambda name=None: lambda t: [[1.0] for _ in t]
    )

    def run(lines):
        pipeline = Pipeline(lines)
        monkeypatch.setattr(
            pipeline_mod.KnowledgePipeline, "from_profile", classmethod(lambda cls, p: pipeline)
        )
        task = BenchmarkTask(
            benchmark_name="smoke",
            config_name="arm",
            run_index=0,
            mode="live",
            config_overrides={"agentic_pipeline": "default", "use_agentic_rag": True},
            tracks=("generation",),
        )
        sample = BenchmarkSample(
            query_id="q0",
            question="question 0?",
            expected_docs={"d1": 1},
            ground_truth="tardigrade",
        )
        result = asyncio.run(exp._eval_live(task, [sample]))
        assert result.error is None, result.error
        (row,) = [r for r in result.per_sample_scores if "_answer_pipeline" in r]
        return result, row

    seen.run = run
    return seen


def test_the_row_counts_passages_apart_from_the_lines_the_judge_reads(harness):
    result, row = harness.run(PROMPT_LINES)

    # Passages only; the lines counted on their own.
    assert row["final_context_n"] == 2.0 and row["final_context_snippets_n"] == 2.0
    assert result.metrics["final_context_n"] == 2.0
    assert result.metrics["final_context_snippets_n"] == 2.0
    # The recorded final context, the judge and the common answer read the lines.
    assert row["_final_context"] == [
        {"doc_id": "d1", "text": "Tardigrades P0."},
        {"doc_id": "d2", "text": "Water bears P1."},
        {"doc_id": None, "text": RECORDED_LINES[0]},
        {"doc_id": None, "text": RECORDED_LINES[1]},
    ]
    assert ["Tardigrades P0.", "Water bears P1.", *RECORDED_LINES] in harness.judged_contexts
    (common_prompt,) = harness.prompts
    assert all(line in common_prompt for line in RECORDED_LINES)
    assert "Source of [" not in common_prompt
    assert row["gold_recall_final_context"] == 1.0


def test_a_row_without_lines_is_as_before(harness):
    result, row = harness.run([])
    assert row["final_context_n"] == 2.0
    assert "final_context_snippets_n" not in row
    assert "final_context_snippets_n" not in result.metrics
    assert [c["text"] for c in row["_final_context"]] == ["Tardigrades P0.", "Water bears P1."]
