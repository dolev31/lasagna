# Benchmark Catalog

33 public benchmarks registered in the evaluation SDK, organized by category. The registry
can also hold names this count leaves out: the `smoke` fixture (always registered), the four
`private_eval/*` tasks (registered only when the private evaluation suite builds them), and
benchmarks from installed plugins, such as the plugin template's `template_tiny`.

## Regenerating This Table

If adapters are added or modified, regenerate the master table from the registry:

```bash
PYTHONPATH=src python3 -c "
from lasagna.knowledge_evaluation_sdk.benchmarks import benchmark_registry as r
for name, info in sorted(r.list_benchmarks().items()):
    if name != 'smoke' and r.is_builtin(name) and not name.startswith('private_eval'):
        desc = info.description.replace(' \u2014 ', ': ')
        print(f'| \`{name}\` | {info.category.value} | {info.eval_mode.value} | {desc} |')
"
```

---

## Master Table

| Name | Category | Eval Mode | Description |
|------|----------|-----------|-------------|
| `2wikimultihopqa` | multi_hop | end_to_end | 2WikiMultihopQA: retrieval and generation over full validation contexts |
| `bamboogle` | multi_hop | generation | Bamboogle: 125 multi-hop questions that Google cannot answer directly |
| `beir/arguana` | single_hop | retrieval | ArguAna: argument retrieval (1.4K queries, 8.7K docs) |
| `beir/climate-fever` | single_hop | retrieval | Climate-FEVER: climate claim verification (1.5K queries) |
| `beir/dbpedia-entity` | single_hop | retrieval | DBPedia-Entity: entity retrieval (400 queries, 4.6M docs) |
| `beir/fever` | single_hop | retrieval | FEVER (BEIR): fact verification retrieval (6.7K queries) |
| `beir/fiqa` | single_hop | retrieval | FiQA: financial opinion QA (6.6K queries, 57.6K docs) |
| `beir/hotpotqa` | single_hop | retrieval | HotpotQA (BEIR): multi-hop reasoning (7.4K queries, 5.2M docs) |
| `beir/msmarco` | single_hop | retrieval | MS MARCO (BEIR split): passage retrieval (6.9K dev queries) |
| `beir/nfcorpus` | single_hop | retrieval | NF Corpus: biomedical IR benchmark (3.2K queries, 3.6K docs) |
| `beir/nq` | single_hop | retrieval | Natural Questions (BEIR): Google search questions (3.5K queries) |
| `beir/quora` | single_hop | retrieval | Quora Duplicate Questions: duplicate detection (10K queries) |
| `beir/scidocs` | single_hop | retrieval | SciDocs: scientific document recommendations (1K queries) |
| `beir/scifact` | single_hop | retrieval | SciFact: scientific claim verification (1.1K claims, 5.2K docs) |
| `beir/trec-covid` | single_hop | retrieval | TREC-COVID: COVID-19 related retrieval (50 queries, 171K docs) |
| `fever` | fact_verification | generation | FEVER: Fact Extraction and VERification (185K claims) |
| `hotpotqa` | multi_hop | end_to_end | HotpotQA: multi-hop question answering with supporting facts |
| `kilt/nq` | single_hop | generation | KILT Natural Questions: knowledge-intensive QA |
| `kilt/triviaqa` | single_hop | generation | KILT TriviaQA: trivia questions as knowledge-intensive task |
| `miracl/sw` | single_hop | retrieval | MIRACL (Swahili): passage retrieval over Swahili Wikipedia |
| `ms_marco` | passage_ranking | generation | MS MARCO: passage ranking (8.8M passages) |
| `multihop_rag` | multi_hop | end_to_end | MultiHop-RAG: multi-hop RAG benchmark from news articles |
| `musique` | multi_hop | generation | MuSiQue: multi-hop questions requiring 2-4 composition steps |
| `natural_questions` | single_hop | generation | Natural Questions: Google search questions with Wikipedia answers |
| `popqa` | single_hop | generation | PopQA: entity-centric QA testing knowledge across popularity tiers (14K pairs) |
| `ragbench/hotpotqa` | single_hop | end_to_end | RAGBench (hotpotqa): TRACe-style RAG evaluation |
| `ragbench/msmarco` | single_hop | end_to_end | RAGBench (msmarco): TRACe-style RAG evaluation |
| `ragbench/pubmedqa` | single_hop | end_to_end | RAGBench (pubmedqa): TRACe-style RAG evaluation |
| `ragbench/squad` | single_hop | end_to_end | RAGBench (squad): TRACe-style RAG evaluation |
| `ragbench/techqa` | single_hop | end_to_end | RAGBench (techqa): TRACe-style RAG evaluation |
| `squad_v2` | single_hop | generation | SQuAD v2: reading comprehension with unanswerable questions |
| `triviaqa` | single_hop | generation | TriviaQA: trivia question answering (95K QA pairs) |
| `wiki_multihop` | multi_hop | generation | 2WikiMultihopQA: generation-only question/answer samples (no corpus) |

---

## Benchmarks by Category

### Single-Hop QA (8 standalone benchmarks)

| Name | Eval Mode | Description | Queries | Paper |
|------|-----------|-------------|---------|-------|
| `squad_v2` | generation | Reading comprehension with unanswerable questions | 11,873 | arxiv:1806.03822 |
| `natural_questions` | generation | Google search questions with Wikipedia answers | 7,830 | arxiv:1901.08634 |
| `triviaqa` | generation | Trivia question answering (95K QA pairs) | 95,000 | arxiv:1705.03551 |
| `popqa` | generation | Entity-centric QA across popularity tiers | 14,267 | arxiv:2212.10511 |
| `beir/nfcorpus` | retrieval | Biomedical IR benchmark | 3,237 | arxiv:2104.08663 |
| `beir/scifact` | retrieval | Scientific claim verification | 1,109 | arxiv:2004.14974 |
| `beir/fiqa` | retrieval | Financial opinion QA | 6,600 | |
| `miracl/sw` | retrieval | MIRACL Swahili: questions by native speakers, judged against Swahili Wikipedia passages (482 dev queries, 132K passages) | 482 | arxiv:2210.09984 |

### Multi-Hop Reasoning (6 benchmarks)

| Name | Eval Mode | Description | Queries | Paper |
|------|-----------|-------------|---------|-------|
| `hotpotqa` | end_to_end | Multi-hop QA with supporting facts | 112,779 | arxiv:1809.09600 |
| `musique` | generation | 2-4 step compositional questions | 25,000 | arxiv:2108.00573 |
| `wiki_multihop` | generation | 2WikiMultiHopQA: reasoning over two Wikipedia articles | 192,606 | arxiv:2011.01060 |
| `2wikimultihopqa` | end_to_end | 2WikiMultihopQA with its distractors: 55,020 validation paragraphs as the corpus | 12,576 (validation) | arxiv:2011.01060 |
| `multihop_rag` | end_to_end | MultiHop-RAG from news articles | 2,556 | arxiv:2401.15391 |
| `bamboogle` | generation | 125 curated multi-hop questions Google cannot answer directly | 125 | arxiv:2304.09848 |

### Passage Ranking (2 benchmarks)

| Name | Eval Mode | Description | Queries | Docs |
|------|-----------|-------------|---------|------|
| `ms_marco` | generation | MS MARCO passage ranking | 808,731 | 8.8M |
| `beir/msmarco` | retrieval | MS MARCO (BEIR split): dev queries | 6,900 | 8.8M |

### Fact Verification (3 benchmarks)

| Name | Eval Mode | Description | Queries | Paper |
|------|-----------|-------------|---------|-------|
| `fever` | generation | FEVER: Fact Extraction and VERification | 185,445 | arxiv:1803.05355 |
| `beir/fever` | retrieval | FEVER (BEIR): retrieval split | 6,700 | |
| `beir/climate-fever` | retrieval | Climate-FEVER: climate claim verification | 1,500 | |

### Full BEIR Suite (13 retrieval benchmarks)

All BEIR benchmarks use `eval_mode=retrieval` and `category=single_hop`. They ship with qrels
for computing NDCG@10, Recall@K, and MAP.

| Name | Description | Queries | Documents |
|------|-------------|---------|-----------|
| `beir/nfcorpus` | NF Corpus: biomedical IR | 3,237 | 3.6K |
| `beir/scifact` | SciFact: scientific claims | 1,109 | 5.2K |
| `beir/fiqa` | FiQA: financial opinion QA | 6,600 | 57.6K |
| `beir/hotpotqa` | HotpotQA: multi-hop reasoning | 7,400 | 5.2M |
| `beir/arguana` | ArguAna: argument retrieval | 1,400 | 8.7K |
| `beir/msmarco` | MS MARCO: passage retrieval | 6,900 | 8.8M |
| `beir/trec-covid` | TREC-COVID: COVID-19 retrieval | 50 | 171K |
| `beir/nq` | Natural Questions | 3,500 | 2.68M |
| `beir/quora` | Quora Duplicate Questions | 10,000 | 523K |
| `beir/dbpedia-entity` | DBPedia entity retrieval | 400 | 4.6M |
| `beir/fever` | FEVER: fact verification retrieval | 6,700 | 5.4M |
| `beir/climate-fever` | Climate-FEVER: climate claims | 1,500 | 5.4M |
| `beir/scidocs` | SciDocs: scientific document recs | 1,000 | 25K |

### End-to-End RAG: RAGBench (5 benchmarks)

RAGBench provides TRACe-style evaluation (retrieval + generation) across multiple domains.
All use `eval_mode=end_to_end` and `category=single_hop`.

| Name | Domain | Paper |
|------|--------|-------|
| `ragbench/hotpotqa` | Multi-hop QA | arxiv:2407.11005 |
| `ragbench/squad` | Reading comprehension | arxiv:2407.11005 |
| `ragbench/msmarco` | Passage ranking | arxiv:2407.11005 |
| `ragbench/pubmedqa` | Biomedical QA | arxiv:2407.11005 |
| `ragbench/techqa` | Technical QA | arxiv:2407.11005 |

### Knowledge-Intensive: KILT (2 benchmarks)

KILT wraps existing QA datasets as knowledge-intensive tasks with a shared Wikipedia corpus.
Both use `eval_mode=generation` and `category=single_hop`.

| Name | Description | Paper |
|------|-------------|-------|
| `kilt/nq` | KILT Natural Questions: knowledge-intensive QA | arxiv:2009.02252 |
| `kilt/triviaqa` | KILT TriviaQA: trivia as knowledge-intensive task | arxiv:2009.02252 |

---

## Evaluation Modes

The `eval_mode` field on each `BenchmarkInfo` tells the evaluation runner what to measure.

**retrieval**: IR metrics only. The benchmark ships qrels (query-document relevance
judgments). The pipeline retrieves documents and scores are computed against those judgments.
Metrics: NDCG@10, Recall@K, MAP, MRR. No LLM generation step. Used by all BEIR benchmarks.

**generation**: Answer quality only. The benchmark provides questions and gold answers.
The pipeline generates answers and scores are computed against gold references. Metrics:
Exact Match, F1, faithfulness. No retrieval evaluation. Used by SQuAD, NQ, TriviaQA, FEVER,
MuSiQue, Bamboogle, wiki_multihop, MS MARCO, KILT.

**end_to_end**: Both retrieval and generation. The benchmark provides qrels and gold
answers. The pipeline retrieves, generates, and both steps are scored. Metrics: all of the
above. Used by HotpotQA (full), MultiHop-RAG, and all RAGBench variants.

### Live vs. Generation-Only

Orthogonal to `eval_mode`, each run resolves its mode (`--mode`, or `mode:` in a sweep) per
benchmark, and records the resolved mode and the reason with the results:

- **auto** (default): `live` when the benchmark provides a corpus, or pools one from its gold
  passages (below); otherwise `generation_only`.

- **live**: Ingest the benchmark corpus into the vector store, run the search pipeline, and
  compute IR metrics against qrels. This covers embedding, indexing, retrieval, and reranking.
  The default store, Milvus Lite, runs inside the process; any other backend needs its server.

- **generation_only**: Score answers written from the benchmark's own context or gold
  passages, with no retrieval. Needs no vector store, which makes it quick to run in CI.
  `offline` is accepted as another name for it.

### Pooled-gold corpora

Eight benchmarks ship each question's supporting passages inline and no corpus:
`squad_v2`, `hotpotqa`, `musique`, and the five `ragbench/*` domains. `auto` runs them
live against a corpus pooled from those passages across the whole sample, so each query
must find its own among every other query's.

**These numbers are not comparable with a native-corpus run.** HotpotQA and MuSiQue drop
their distractor paragraphs at conversion, so the pool contains no hard negatives (only
other questions' answers), and recall reads higher than it would against a real corpus of
the same size. Results carry `corpus_provenance: pooled_gold`, which is part of the
comparability key, so a pooled row can never join a BEIR row in a leaderboard group. For
the same questions against a real corpus, use `beir/hotpotqa`.

Ten benchmarks carry no context at all (`natural_questions`, `triviaqa`, `fever`,
`popqa`, `bamboogle`, `wiki_multihop`, `multihop_rag`, `ms_marco`, and the two
`kilt/*`) and stay generation-only. There is nothing to pool.

```bash
# auto (default): live here, since BEIR ships a corpus
python -m lasagna benchmark run beir/nfcorpus --samples 100

# generation only, from gold passages
python -m lasagna benchmark run squad_v2 --samples 100 --mode generation_only
```

---

## Your Own Data, Without an Adapter

A JSONL or CSV file of questions, or a folder in the BEIR layout, runs as a
benchmark with no code: `benchmarks: [{path: data/my.jsonl}]` in a sweep, or
`lasagna benchmark run ./my.jsonl`. `lasagna benchmark validate-data <path>`
checks it and says which tracks it supports. The file registers as
`local/<file name>@<12 hex digits of its sha256>`, so an edited file is a new
benchmark with its own checkpoints, corpus and comparability key.
`lasagna benchmark synthesize ./docs` writes a development set from your
documents with an LLM. Formats and details: [docs/own-data.md](../../../../docs/own-data.md).

---

## Adding Custom Benchmarks

### 1. Implement the adapter

Subclass `BaseBenchmarkAdapter` and implement `info()` and `load()`:

```python
from lasagna.knowledge_evaluation_sdk.benchmarks import (
    BaseBenchmarkAdapter,
    BenchmarkInfo,
    BenchmarkSample,
    BenchmarkCategory,
    BenchmarkEvalMode,
    benchmark_registry,
)

@benchmark_registry.register("my_dataset")
class MyBenchmarkAdapter(BaseBenchmarkAdapter):
    def info(self) -> BenchmarkInfo:
        return BenchmarkInfo(
            name="my_dataset",
            description="My custom benchmark: 500 domain-specific questions",
            category=BenchmarkCategory.SINGLE_HOP,
            eval_mode=BenchmarkEvalMode.GENERATION,
            num_queries=500,
            license="MIT",
            tags=["custom", "domain_specific"],
        )

    def load(self, split="test", n_samples=None, seed=42,
             cache_dir=None, filters=None):
        # Load your data from any source: HuggingFace, local files, API, etc.
        data = _load_my_data(split)

        samples = [
            BenchmarkSample(
                query_id=str(i),
                question=row["question"],
                ground_truth=row["answer"],
            )
            for i, row in enumerate(data)
        ]

        if n_samples and n_samples < len(samples):
            import random
            rng = random.Random(seed)
            samples = rng.sample(samples, n_samples)

        return samples

    def load_corpus(self, cache_dir=None, max_docs=100_000):
        """Optional: return {doc_id: text} for live-mode ingestion."""
        return _load_my_corpus(max_docs=max_docs)

    def available_splits(self):
        return ["train", "test"]

    def available_filters(self):
        return {"difficulty": ["easy", "hard"]}
```

### 2. Register via entry points (for pip-installable packages)

Add a `lasagna_benchmarks` entry-point group to your `pyproject.toml`:

```toml
[project.entry-points.lasagna_benchmarks]
my_dataset = "my_package.benchmarks:MyBenchmarkAdapter"
```

The registry discovers entry points automatically on first access. No import or manual
registration needed: install the package and the benchmark appears in `benchmark_registry.list_benchmarks()`.

### 3. Verify registration

```bash
PYTHONPATH=src python3 -c "
from lasagna.knowledge_evaluation_sdk.benchmarks import benchmark_registry
assert 'my_dataset' in benchmark_registry
info = benchmark_registry.get('my_dataset').info()
print(f'{info.name}: {info.description} ({info.category.value}, {info.eval_mode.value})')
"
```
