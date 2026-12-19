# Configuration

Which settings are in force, where Lasagna keeps its data, and which LLM it
calls. Every setting, with its type, default and environment variable, is in
[the settings reference](reference/settings.md), which is generated from the
code.

To see what applies to a session right now:

```bash
lasagna doctor -s my-corpus      # session, profile, settings file and data directory in force
```

## Where a setting comes from

A setting is looked up in this order, and the first place that has it wins:

| Order | Source | Set by | Scope |
|---|---|---|---|
| 1 | Per-query overrides | the evaluation harness, for each arm of a sweep | one query |
| 2 | Session overrides | `lasagna configure`, `lasagna import`, `lasagna init`, the REST config routes, the MCP config tools, the configurator page | one session |
| 3 | Environment variables | `LASAGNA_<NAME>` or `RAG_<NAME>` | the process |
| 4 | The settings file | the packaged `settings.lasagna.toml`, or the file `LASAGNA_SETTINGS_FILE` (or `RAG_SETTINGS_FILE`) names | the process |
| 5 | Built-in defaults | the code | the process |

So the settings file and the environment set the defaults for a process, and
the session overrides that `lasagna configure` writes win for that session.
`lasagna configure --profile speed -s A` changes session `A` only; another
session, and a new one, still start from the settings file and the
environment. A profile sets only the settings that define it (for `speed`, the
MiniLM model, no reranking and the rest of its list); the vector backend and
every other setting it does not name still come from the environment and the
settings file.

**What a session can set.** Session overrides hold retrieval and generation
settings: the ones that reach a pipeline stage (chunking, embedding model,
retrieval, query enhancement, reranking, agentic retrieval, generation) and how
results are cited. Where data lives and how the server reaches it (the vector
backend and its connection settings, the collection, index settings, paths,
URLs, credentials, limits) are the process's, from the environment and the
settings file. Every surface that writes session overrides refuses those keys,
and keys that are no setting, with an error naming each one; a value equal to
the one already in force is dropped instead, so an exported configuration
imports again. A model named by a path or URL is refused the same way.

**Where session overrides are kept.** In the metadata database (SQLite under
the data directory, or PostgreSQL when `database_backend` is `postgresql`), for
every surface: the `lasagna` command, `lasagna-mcp`, `lasagna serve` and Python
code. A profile set by one command applies in the next one, in a running
server and in a `KnowledgeClient` for that session; the compose stack's api
workers, Celery worker and MCP server read one session's settings alike.
`RAG_SESSION_BACKEND=memory` keeps a process's sessions in memory, for the life
of the process (tests, or a notebook that should leave saved sessions alone).

**From Python**, a `KnowledgeConfig` passed to `KnowledgeClient` splits the
same way: the fields that choose what the process connects to (vector backend,
database, cache) are written where environment variables go, before the
backend starts, and apply to the whole process; the search and chunking fields
become session overrides for the client's session. The embedding model is
both: the process's default, and the client's session setting, which wins, so
each session indexes and searches with its own model and two clients in one
process on different sessions can use different models. The
[SDK configuration page](https://github.com/dolev31/lasagna/blob/main/src/lasagna/sdk/docs/configuration.md) lists which
is which.

**Environment variables.** Every setting reads from `LASAGNA_<NAME>` and from
`RAG_<NAME>`, in capitals (`LASAGNA_CHUNK_SIZE=512`). When both are set, the
`LASAGNA_` one wins. A value that does not parse, is out of range or is not one
of the allowed values stops the process with an error naming the variable, its
value and what it takes. A `RAG_` name that is no setting prints one warning
with the closest setting. An empty value counts as unset. `on`, `off`, `yes`,
`no`, `1` and `0` are booleans.

The log level is the `log_level` setting, `LASAGNA_LOG_LEVEL` or
`RAG_LOG_LEVEL`: the console level of the `lasagna` command (`WARNING` unless
set), the MCP server and the REST server. A value it does not take warns and
is ignored, so a typo never stops `lasagna doctor`.

A few `LASAGNA_` variables are not settings: `LASAGNA_DATA_DIR`,
`LASAGNA_DB_DIR` and `LASAGNA_UPLOAD_DIR` (below), `LASAGNA_SETTINGS_FILE`,
`LASAGNA_LOG_FORMAT=json`, `LASAGNA_MCP_TOOLS`,
`LASAGNA_LLM_CACHE=0` (turns the [experiment cache](guide.md#re-running-a-sweep-replays-llm-calls)
off) and `LASAGNA_STRICT_PLUGINS=1`.

**`.env` files.** Lasagna does not load `.env` into the environment. The one
exception: the `lasagna` command reads `RAG_SETTINGS_FILE` from `./.env` in
the working directory when the variable is not already set, because that is
where `lasagna init` records the settings file it wrote. Python code, other
directories and `lasagna-mcp` do not; there, `export RAG_SETTINGS_FILE=...`
first. API keys are never read from `.env`: export them in your shell.

## Profiles

A profile is a set of session overrides with a name. `lasagna configure` lists
them and `lasagna configure --profile NAME -s SESSION` applies one. There are
five: `default`, which is the settings file as it stands, and four presets.

| Profile | What it runs | Downloads on first use | Calls an LLM during search |
|---|---|---|---|
| `default` | the settings file: BGE-M3, hierarchical chunking, hybrid search, reranking with mxbai-rerank-large-v1, MMR, query routing with agentic retrieval | 3.2 GB | for queries routed to agentic retrieval |
| `speed` | dense vector search only, all-MiniLM-L6-v2; no reranking, hybrid, MMR, HyDE or agentic loop | 92 MB | never |
| `standard` | hybrid search, reranking with mxbai-rerank-large-v1, MMR, query routing with agentic retrieval, BGE-M3 | 3.2 GB | for queries routed to agentic retrieval |
| `balanced` | `standard` plus hierarchical chunking, the structured agentic graph with a hallucination check, and adaptive routing | 3.2 GB | for queries routed to agentic retrieval |
| `max_quality` | `balanced` plus HyDE, query expansion, RAG fusion, CRAG, an answer quality check and contextual retrieval (an LLM call per chunk at ingest); every query goes to the agentic loop | 3.2 GB | on every search and every upload |

The sizes are the model weights, which `lasagna init` also prints. With query
routing on, each query is classified by rules: a short factual one runs vector
search only, most run the profile's pipeline, and one judged complex goes to the
agentic loop, which calls an LLM. Without an API key such a query runs the
profile's pipeline instead, and the result names `agentic` in
`degraded_stages`; the MCP `search` tool does the same for a session that sends
every query to the agentic loop. `speed` is the
profile that never calls an LLM and downloads no large model. A benchmark run
picks its profile with
`lasagna benchmark run --profile`, or `base_profile:` in a sweep file.
`lasagna benchmark run` starts from `speed` unless told otherwise, and a sweep
file without `base_profile:` starts from `standard`; `--dry-run` and the run
header print the profile each arm starts from.

## Where data lives

Everything a user stores is under one data directory, `~/.lasagna`: the
metadata database and the Milvus Lite store in `dbs/`, uploaded files in
`uploads/`, experiment results in `research/results/` (for a sweep without
`output_dir:`), and the experiment LLM cache in `cache/llm.sqlite`.

| Variable | Default | What it places |
|---|---|---|
| `LASAGNA_DATA_DIR` (or `RAG_DATA_DIR`) | `~/.lasagna` | the whole data directory |
| `LASAGNA_DB_DIR` (or `RAG_DB_DIR`) | `<data dir>/dbs` | the metadata database and the Milvus Lite store |
| `LASAGNA_UPLOAD_DIR` (or `RAG_UPLOAD_DIR`) | `<data dir>/uploads` | uploaded files |

`LASAGNA_DATA_DIR` moves the results and the cache with the rest;
`llm_cache: {path: ...}` in a sweep puts the cache file elsewhere.

Milvus Lite admits one process per store. When another process holds the
default one (a running `lasagna serve`, an MCP server, or another benchmark),
`lasagna benchmark run` and `lasagna benchmark experiment` use a store of
their own in `<data dir>/bench/dbs` and say so. Benchmark corpora are ingested
there once and reused by later runs that find the default store held; a run
that finds it free uses `dbs/` as before. A store chosen with `LASAGNA_DB_DIR`
or a `db_path` is never moved: the run stops before it starts and says what to
do. An experiment started from Python stops the same way.

Before 0.1.0 the data directory was `~/.rag_knowledge`. The first time the
default is used and only `~/.rag_knowledge` exists, it is renamed to
`~/.lasagna`. When both exist nothing is moved or deleted, and a warning gives
the `mv` command, or `LASAGNA_DATA_DIR=~/.rag_knowledge` to keep using the old
one.

**The metadata store records its version.** SQLite and PostgreSQL stores keep
a store version, and a Lasagna that finds a store written by a newer version
refuses to open it, naming both versions. Upgrade the package, or point
`LASAGNA_DB_DIR` (or the PostgreSQL DSN) at another store. Downgrading over a
store is therefore not possible. The deployment guide covers
[upgrading a running stack](https://github.com/dolev31/lasagna/blob/main/src/lasagna/deploy/README.md).

## One collection per embedding model

Vectors from two embedding models cannot be compared, even at the same size
(`BAAI/bge-large-en-v1.5` and `BAAI/bge-m3` both produce 1024 dimensions). So
each model writes to a collection of its own, named
`rag_documents_v2__<model>__<dimensions>`, for example
`rag_documents_v2__all_minilm_l6_v2__384` for the `speed` profile.

- Setting `embedding_model` without `embedding_dim` (in the environment, a
  session or `KnowledgeConfig`) uses that model's own size, read from a table
  of common models or from the model's files in the Hugging Face cache. When
  neither has it, an upload is refused before anything is stored, naming the
  setting to add.
- Sessions on the same model share its collection, and each session sees only
  its own documents in it.
- Switching a session to a profile with another model makes it search that
  model's collection, so a session that holds documents is refused the switch,
  even at the same embedding size: none of its documents would be found.
  Use a new session for the new model, or switch and reindex in one step:
  `lasagna configure --profile <name> -s <session> --reindex`
  (`reindex=true` on `PUT /api/v1/config/profiles/{name}` and
  `PUT /api/config/knowledge/active`, and on the MCP tool
  `set_active_profile`). It first checks that the new profile's models load
  (downloaded, or downloadable here), then reindexes every document with the
  new profile while the session stays on the old one, and switches only once
  all of them are reindexed. If one fails, the documents already moved are
  moved back, the session keeps its profile, and the error names the document
  and why. While it runs, an upload, reindex, delete or settings change of
  that session from anywhere else is refused (409 over REST) and a second
  switch waits for it; stopped part way (Ctrl-C), it moves the documents back
  first. One whose process died is reported by `lasagna doctor -s <session>`
  and finished by `lasagna configure --resume-switch -s <session>`.
  `lasagna doctor -s <session>` also reports documents that sit in another
  model's collection as blocking.
  To switch without moving them, use
  `lasagna configure --profile <name> -s <session> --force` (`force=true`
  over REST and MCP), which also checks that the new models load, and reindex
  the documents with the new model afterwards:
  `client.documents.reindex(document_id)` in the SDK,
  `POST /api/v1/documents/{id}/reindex` (or `POST /api/knowledge/reindex` for
  all of a session's documents) over REST, or the MCP tool
  `reindex_document`. A reindex moves each document to the new model's
  collection and keeps answering from the old one until the new chunks are
  stored; one that fails leaves the document as it was. Until then the
  documents stay where they were, and a session on the old model still finds
  them. Uploading a file again also indexes it for the new model: an upload
  is a duplicate only of a copy in the collection the session searches now.
- A session's own settings (written by an SDK client, a patch or an import)
  stay in force across a switch. `lasagna configure --reset -s <session>`
  drops them, so the profile's settings apply as they are; with `--profile`
  it switches as well, and `--force` and `--reindex` work as above
  (`reset=true` on `PUT /api/config/knowledge/active`). In Python these
  refusals are `KnowledgeError`s you can import:
  `from lasagna.sdk import DocumentsLeftBehind, ProfileCannotLoad, ReindexFailed`
  (with `EmbeddingSizeConflict`, `ProfileSwitchInProgress`,
  `UnknownProfileError`, and `SettingsNotSaved` when the metadata store did not
  record a change: then nothing changed, and REST answers 503).
- A `collection_name` you set yourself (in the settings file or as
  `RAG_COLLECTION_NAME`) is used as given. The evaluation
  harness names one per sweep arm this way, so sweeps are unaffected.
- Each collection records the model and size it was created with. Opening it
  with another model is refused with a message naming both models and the
  command that switches back, and nothing is changed.

A store from before 0.1.0 has one collection, `rag_documents_v2`, shared by
every model, and nothing recorded which model wrote it. Name that model with
`LASAGNA_LEGACY_COLLECTION_MODEL` (for example `BAAI/bge-m3`), and that model
keeps using the collection under its old name; any other model gets its own.
Until then a model of the same size logs a warning saying so, and
`lasagna status` lists the collection.

## LLM providers and models

With no LLM configured, Lasagna uses the first of these API keys it finds in
the environment, in this order, with that provider's default model:

| Provider | Key | Default model |
|---|---|---|
| OpenAI | `OPENAI_API_KEY` | `gpt-6-luna` |
| Anthropic | `ANTHROPIC_API_KEY` | `claude-sonnet-5-5` |
| Groq | `GROQ_API_KEY` | `openai/gpt-oss-120b` |
| Mistral | `MISTRAL_API_KEY` | `mistral-large-latest` |
| Together | `TOGETHER_API_KEY` | `meta-models/Muse-Glimmer-30B` |
| DeepSeek | `DEEPSEEK_API_KEY` | `deepseek-flash` |
| Google | `GOOGLE_API_KEY` | `gemini-3.6-flash` |
| Azure OpenAI | `AZURE_OPENAI_API_KEY` | `gpt-5.6-luna` (a deployment name) |
| OpenRouter | `OPENROUTER_API_KEY` | `anthropic/claude-sonnet-5.5` |
| Fireworks | `FIREWORKS_API_KEY` | `accounts/fireworks/models/llama-v3p1-70b-instruct` |
| Cohere | `COHERE_API_KEY` | `command-a-03-2025` |
| NVIDIA | `NVIDIA_API_KEY` | `meta/llama-3.1-70b-instruct` |
| Perplexity | `PERPLEXITY_API_KEY` | `sonar` |
| watsonx | `WATSONX_APIKEY` (or `WATSONX_API_KEY`) | `meta-llama/llama-4-maverick-17b-128e-instruct-fp8` |
| Ollama | `OLLAMA_BASE_URL` | `llama3.2` |
| vLLM | `VLLM_BASE_URL` | the model the server loaded |
| llama.cpp | `LLAMACPP_MODEL_PATH` | the file it names |
| Hugging Face (local) | `HF_MODEL_ID` | the model it names |

`MODEL_NAME` picks another model on that provider. A model reference takes one
of four forms: `model`, `model:tag`, `platform:model` or `platform:model:tag`.
The part before the first colon is read as a platform only when it is a
platform Lasagna knows (`ollama`, `openai`, ...); otherwise the whole value is
a model name. So on Ollama, `MODEL_NAME=llama3:latest`,
`MODEL_NAME=llama3.1:8b` and `MODEL_NAME=qwen3:8b` pick those tags, and
`RAG_REFINEMENT_MODEL=ollama:qwen3:8b` picks the same model with the platform
written out. A dotted tag is not looked up as a dotted settings path. The same
forms work for `refinement_model`, `summary_model` (under `document_awareness`),
`hyde_model`, `llm_reranker_model`, `graph_extraction_model`,
`proposition_model`, `contextual_model`, `adaptive_rag_classifier_model` and
each per-node value in `agentic_models`. A reference that fails validation
raises an error naming the known platforms. A name that is also a known platform
(such as `mistral`) is read as that platform when it is configured in this
environment; on an Ollama default with no `MISTRAL_API_KEY` it is kept as a
model name, so `ollama:mistral:7b` is always unambiguous.
The core install talks to
OpenAI, Azure OpenAI and every OpenAI-compatible endpoint (Together, DeepSeek,
OpenRouter, Fireworks, Perplexity, Ollama, vLLM). Anthropic, Google, Mistral,
Cohere and NVIDIA need the `providers` extra
(`pip install "lasagna-rag[providers]"`), a local Hugging Face model needs the
`local` extra, and Groq, watsonx and llama.cpp need their LangChain package
(`langchain-groq`, `langchain-ibm`, `langchain-community` with
`llama-cpp-python`), which no extra installs. Writing your own provider, or
configuring one in code, is covered in
[the providers package](https://github.com/dolev31/lasagna/blob/main/src/lasagna/providers/README.md).

**In an experiment**, the answers come from `RAG_EVAL_GENERATOR_MODEL`, else
`MODEL_NAME`, else the provider default above. The judge is separate:
`RAG_EVAL_JUDGE_MODEL`, else `judge_model:` in the sweep file, else
`gpt-6-luna`. It uses its own OpenAI-compatible client (`RAG_EVAL_JUDGE_BASE_URL`
and `RAG_EVAL_JUDGE_API_KEY`, falling back to `OPENAI_BASE_URL` and
`OPENAI_API_KEY`) so its credentials do not alter provider auto-detection for
the generator, and it does not follow `OLLAMA_BASE_URL` or the generator's LLM
provider. To point the judge at a local OpenAI-compatible server (such as
Ollama's `/v1` or vLLM's `/v1`), set both its `/v1` base URL and a non-empty
key:

```bash
export RAG_EVAL_JUDGE_MODEL=llama3.2
export RAG_EVAL_JUDGE_BASE_URL=http://ollama:11434/v1
export RAG_EVAL_JUDGE_API_KEY=ollama
```

Here `ollama` is the name of an Ollama container on the stack's Docker
network (the Compose stack does not start one). With Ollama on the same
machine as a local install, use `http://localhost:11434/v1` instead.

A reasoning model as judge (Qwen3, the DeepSeek-R1 distills, gpt-oss) reasons
before it answers, and the reasoning counts against the judge's output-token
limit, RAGAS's 1024. A reply cut off there loses its judgement. The log says
how many replies were cut off, and so does the task's error when a metric is
left with no score; the check a run makes before it writes answers says so
too. Raise the limit for such a judge:

```bash
export RAG_EVAL_JUDGE_MAX_TOKENS=8192
```

Or turn the judge's reasoning off, where the server takes that per request.
`RAG_EVAL_JUDGE_EXTRA_BODY` is a JSON object added to every judge request; for
Qwen3 on vLLM or SGLang:

```bash
export RAG_EVAL_JUDGE_EXTRA_BODY='{"chat_template_kwargs": {"enable_thinking": false}}'
```

With its reasoning on, Qwen3-8B on vLLM sometimes answered a judge request with
an empty object, `{}`, which no metric can read; with it off it answered with
the object asked for, in a few tokens. vLLM and SGLang read
`chat_template_kwargs`. For Qwen3 on Ollama's `/v1`, `reasoning_effort` does
it; Ollama ignores `think`, its own API's field, there:

```bash
export RAG_EVAL_JUDGE_EXTRA_BODY='{"reasoning_effort": "none"}'
```

Other servers have their own fields for this. The extra body's fields replace
the request's own, so it may not set the ones the judge sets (`model`,
`messages`, `response_format`, `max_tokens`, `max_completion_tokens`,
`temperature`, `top_p`); a `reasoning_effort` in it replaces the one Lasagna
sends gpt-6-luna. It is recorded with any key that names a credential hidden,
but give the judge its key through `RAG_EVAL_JUDGE_API_KEY`, not here.

Unset, the judge sends the request RAGAS sends. The run metadata records the
limit (`sampling.judge.max_tokens`) and both settings (`rag_overrides`), and
`--resume` does not restore judgements made under others.

A reasoning model as generator meets a limit too. Every call through `get_llm`
that names no limit asks for at most `llm_max_tokens` output tokens, 1000
unless set: the harness's generator, every loop, agentic RAG's agent, the LLM
rerankers, and at ingestion contextual retrieval, RAPTOR and graph extraction. A reasoning
model reasons inside it, so an answer that needs more comes back empty, and a
task with too many empty answers fails with "could not be generated", saying
how many replies came back empty at the limit. Raise it:

```bash
export RAG_LLM_MAX_TOKENS=8192
```

A caller that passes its own limit (the LLM chunkers) keeps it. The setting is
the process's, so a sweep arm cannot set it. To an OpenAI-compatible provider
(`ollama` through `OLLAMA_BASE_URL` without the `local` extra, `vllm`,
`together` and the others), Lasagna sends the limit as `max_tokens`, which they
all read; Ollama's `/v1` ignores the `max_completion_tokens` that LangChain
sends. With the `local` extra, `ollama` uses Ollama's own API, which takes the
limit as `num_predict`. Through `OPENAI_BASE_URL` Lasagna sends
`max_completion_tokens`, as OpenAI's reasoning models require, so reach Ollama
as the `ollama` provider. The run metadata records the limit
(`sampling.generator.max_tokens`) and the setting (`rag_overrides`).

A loop also decodes at `agent_temperature`, 0 by default. With its reasoning
on, Qwen3-8B at temperature 0 reasoned to every limit it was given (up to
20,480 tokens) on one server start and stopped at 1,635 on another, while
sampled (Qwen's advice for thinking is 0.6) the same call answered in under 900
tokens each time. For such a model in a loop, set `RAG_AGENT_TEMPERATURE=0.6`
as well. The harness's own generator stays at temperature 0, so for an arm
without a loop, turn the model's reasoning off instead.

The run metadata and the comparability key name the judge, so
results judged by different models never share a leaderboard group. A run
that writes no answers (a live run with no generation track) judges nothing,
so it names no judge, and no answer-similarity model, whatever the
environment sets. A benchmark answered offline (`generation_only`, or `auto`
on a benchmark with no corpus) is judged whatever the tracks.

## Temperature and repeatable runs

Lasagna asks for temperature 0 wherever it wants a repeatable answer, and
builds each request for the model it goes to, because current models do not
all accept a temperature:

| Model | What is sent |
|---|---|
| Claude 4.7 and later (`claude-sonnet-5-5`, `claude-haiku-5-5`, ...) | no `temperature`, `top_p` or `top_k`; the API refuses them |
| Claude 4.6 and earlier | `temperature` as asked |
| OpenAI reasoning models that allow it (`gpt-6-luna`, `gpt-6-sol`, `gpt-5.6-luna`, ...) | `reasoning_effort: "none"` with the temperature |
| OpenAI reasoning models that do not (`gpt-6-astra`, `gpt-6.1-sol`, `gpt-5`) | no `temperature` |
| Any other model | `temperature` as asked |

Setting `reasoning_effort` in the model settings to anything but `"none"`
means no temperature is sent. The RAGAS judge's requests are built the same
way, at the 0.01 RAGAS asks for.

A model that is sent no temperature answers differently from run to run, and
Lasagna says so rather than claim otherwise: `lasagna doctor` and the start of
an experiment print one line naming the model, the run metadata records
`sampling: provider-default` for the generator or the judge, and the
experiment cache never replays its answers. Repeat runs (`n_runs: 3` or more)
to measure that spread. Retrieval with fixed models does not sample, so a
retrieval-only sweep needs one run.
