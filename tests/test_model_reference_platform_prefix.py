"""A model reference names a platform only when its prefix is a known platform (#46).

Every Ollama tag contains a colon (``llama3:latest``, ``qwen3:8b``).
``resolve_model_settings`` split any reference containing a colon as
``platform:model``, so ``MODEL_NAME=llama3:latest`` asked for platform
``llama3`` and failed validation; the same happened for every setting that took
the default model name. A reference is now read as ``platform:model`` only when
the part before the first colon is a platform the provider knows, and the
provider's ``get_llm`` path reads references the same way so the settings that
call it directly (``llm_reranker_model``, ``graph_extraction_model``,
``proposition_model``, ``contextual_model``,
``adaptive_rag_classifier_model``) accept the same four forms.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from lasagna.providers import SimpleLLMProvider
from lasagna.utils.model_utils import resolve_model_settings


class _FakeLLM:
    """A chat model that records prompts and answers with fixed content."""

    def __init__(self, content: str = "##final score: 2"):
        self.content = content
        self.prompts: list = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return SimpleNamespace(content=self.content)


def _install(monkeypatch, default_provider: str = "ollama") -> SimpleLLMProvider:
    """Install a recording provider; returns it with ``asked`` settings list."""
    provider = SimpleLLMProvider(default_provider=default_provider)
    provider.asked = []

    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)

    def record_chat_model(model_settings, temperature=0.0, max_tokens=None):
        provider.asked.append(dict(model_settings))
        return _FakeLLM()

    provider.get_chat_model = record_chat_model

    import lasagna.providers as providers

    monkeypatch.setattr(providers, "get_llm_provider", lambda: provider)

    # enhancer.py imports these at module level.
    import lasagna.retrieval.enhancement.enhancer as enhancer

    monkeypatch.setattr(enhancer, "get_llm_provider", lambda: provider)
    monkeypatch.setattr(enhancer, "get_default_model_settings", lambda: {})
    return provider


# --- One resolver per setting, exercising the real code path it uses --------


def _resolve_by_context(context: str):
    return lambda ref, provider: resolve_model_settings(
        model_ref=ref, default_settings={}, max_tokens=128, context=context
    )


def _resolve_hyde(ref, provider):
    from lasagna.retrieval.enhancement.enhancer import HyDEGenerator

    return HyDEGenerator()._resolve_model_settings(ref, 128)


def _resolve_query_expansion(ref, provider):
    from lasagna.retrieval.enhancement.enhancer import QueryExpander

    llm = QueryExpander()._get_llm(ref, 128)
    assert llm is not None, "query_expansion_model failed to resolve"
    return provider.asked[-1]


def _resolve_query_decomposition(ref, provider):
    from lasagna.retrieval.enhancement.enhancer import QueryDecomposer

    llm = QueryDecomposer()._get_llm(ref, 128)
    assert llm is not None, "query_decomposition_model failed to resolve"
    return provider.asked[-1]


def _resolve_llm_reranker_pointwise(ref, provider):
    from lasagna.retrieval.search import rerankers

    llm = rerankers._chat_model("llm_pointwise", ref)
    assert llm is not None
    return provider.asked[-1]


def _resolve_llm_reranker_listwise(ref, provider):
    from lasagna.retrieval.search.ranker import LLMListwiseReranker

    llm = LLMListwiseReranker()._llm_for(ref)
    assert llm is not None
    return provider.asked[-1]


def _resolve_graph_extraction(ref, provider):
    from lasagna.retrieval.graph.entity_extractor import extract_graph

    extract_graph([], SimpleNamespace(graph_extraction_model=ref))
    return provider.asked[-1]


def _resolve_proposition(ref, provider):
    from lasagna.processing.chunker.llm_chunkers import PropositionChunker

    config = SimpleNamespace(proposition_model=ref)
    llm = PropositionChunker(config=config)._resolve_llm(config)
    assert llm is not None
    return provider.asked[-1]


def _resolve_contextual(ref, provider):
    from lasagna.processing.chunker.llm_chunkers import ContextualChunker

    config = SimpleNamespace(
        contextual_model=ref,
        contextual_max_document_chars=50000,
    )
    ContextualChunker(config=config)._enricher(config)
    return provider.asked[-1]


def _resolve_adaptive_classifier(ref, provider):
    from lasagna.agentic.loops.adaptive import AdaptiveRAGPipeline

    run = SimpleNamespace(
        config=SimpleNamespace(adaptive_rag_classifier_model=ref),
        llm=None,
    )
    llm = AdaptiveRAGPipeline._classifier(None, run)
    assert llm is not None
    return provider.asked[-1]


RESOLVERS = {
    "refinement_model": _resolve_by_context("refinement_model"),
    "summary_model": _resolve_by_context("summary_model"),
    "crag_grading_model": _resolve_by_context("crag_grading_model"),
    "hyde_model": _resolve_hyde,
    "query_expansion_model": _resolve_query_expansion,
    "query_decomposition_model": _resolve_query_decomposition,
    "llm_reranker_model": _resolve_llm_reranker_pointwise,
    "llm_reranker_model_listwise": _resolve_llm_reranker_listwise,
    "graph_extraction_model": _resolve_graph_extraction,
    "proposition_model": _resolve_proposition,
    "contextual_model": _resolve_contextual,
    "adaptive_rag_classifier_model": _resolve_adaptive_classifier,
}


@pytest.mark.parametrize("setting", sorted(RESOLVERS))
@pytest.mark.parametrize(
    "ref, platform, model_name",
    [
        ("llama3:latest", "ollama", "llama3:latest"),
        ("qwen3:8b", "ollama", "qwen3:8b"),
        # Dotted tags contain a dot and a colon: they must not be taken for
        # dotted settings paths.
        ("llama3.1:8b", "ollama", "llama3.1:8b"),
        ("qwen2.5:7b", "ollama", "qwen2.5:7b"),
        ("mistral:7b", "ollama", "mistral:7b"),
        ("ollama:llama3:latest", "ollama", "llama3:latest"),
        ("ollama:qwen3:8b", "ollama", "qwen3:8b"),
        ("ollama:llama3.1:8b", "ollama", "llama3.1:8b"),
    ],
)
def test_each_model_setting_accepts_an_ollama_tag(setting, ref, platform, model_name, monkeypatch):
    provider = _install(monkeypatch)
    settings = RESOLVERS[setting](ref, provider)
    assert settings["platform"] == platform
    assert settings["model_name"] == model_name


def test_a_dotted_tag_is_not_looked_up_as_a_dotted_settings_path(monkeypatch):
    _install(monkeypatch)
    import lasagna.utils.model_utils as model_utils

    looked_up = []

    def lookup(path):
        looked_up.append(path)
        return {"platform": "openai", "model_name": "gpt-6-luna"}

    monkeypatch.setattr(model_utils, "_resolve_settings_path_via_provider", lookup)
    settings = resolve_model_settings(
        model_ref="llama3.1:8b",
        default_settings={},
        max_tokens=None,
        context="refinement_model",
    )
    assert settings["platform"] == "ollama"
    assert settings["model_name"] == "llama3.1:8b"
    assert looked_up == []


def test_a_dotted_path_still_resolves_through_the_provider(monkeypatch):
    _install(monkeypatch)
    import lasagna.utils.model_utils as model_utils

    def lookup(path):
        assert path == "agent.action.model"
        return {"platform": "ollama", "model_name": "llama3.2"}

    monkeypatch.setattr(model_utils, "_resolve_settings_path_via_provider", lookup)
    settings = resolve_model_settings(
        model_ref="agent.action.model",
        default_settings={},
        max_tokens=None,
        context="refinement_model",
    )
    assert settings["platform"] == "ollama"
    assert settings["model_name"] == "llama3.2"


def test_issue_46_reproduction_resolves_all_three_references(monkeypatch):
    """The reproduction in #46 prints a platform, not ValueError, for each reference."""
    import lasagna.providers as providers
    from lasagna.utils.model_utils import get_default_model_name, get_default_model_settings

    for env_var, _ in providers._API_KEY_TO_PLATFORM:
        if env_var != "OLLAMA_BASE_URL":
            monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setenv("MODEL_NAME", "llama3:latest")
    monkeypatch.setattr(providers, "_llm_provider", None)
    monkeypatch.setattr(providers, "_auto_config_done", False)

    assert get_default_model_name() == "llama3:latest"
    defaults = get_default_model_settings()
    for ref in (None, "llama3:latest", "ollama:llama3:latest"):
        settings = resolve_model_settings(
            model_ref=ref,
            default_settings=defaults,
            max_tokens=None,
            context="refinement_model",
        )
        assert settings["platform"] == "ollama"
        assert settings["model_name"] == "llama3:latest"


@pytest.mark.parametrize(
    "model_name, platform, resolved_name",
    [
        ("llama3:latest", "ollama", "llama3:latest"),
        ("llama3.1:8b", "ollama", "llama3.1:8b"),
        ("ollama:qwen3:8b", "ollama", "qwen3:8b"),
    ],
)
def test_get_llm_reads_a_tag_or_a_platform_prefix(model_name, platform, resolved_name, monkeypatch):
    provider = _install(monkeypatch)
    provider.get_llm(model_name=model_name)
    assert provider.asked[-1]["platform"] == platform
    assert provider.asked[-1]["model_name"] == resolved_name


def test_get_llm_with_no_model_name_reads_the_environment_reference(monkeypatch):
    provider = _install(monkeypatch)
    monkeypatch.setenv("MODEL_NAME", "ollama:qwen3:8b")
    provider.get_llm()
    assert provider.asked[-1]["platform"] == "ollama"
    assert provider.asked[-1]["model_name"] == "qwen3:8b"


def test_an_unknown_prefix_is_kept_as_a_model_name(monkeypatch):
    _install(monkeypatch)
    settings = resolve_model_settings(
        model_ref="not-a-platform:llama3",
        default_settings={},
        max_tokens=None,
        context="refinement_model",
    )
    assert settings["platform"] == "ollama"
    assert settings["model_name"] == "not-a-platform:llama3"


def test_unknown_prefix_error_names_the_known_platforms(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = _install(monkeypatch, default_provider="openai")

    with pytest.raises(ValueError) as excinfo:
        resolve_model_settings(
            model_ref="olama:llama3",
            default_settings={},
            max_tokens=None,
            context="refinement_model",
        )

    message = str(excinfo.value)
    assert "prefix 'olama' is not a known platform" in message
    assert "read as a model name" in message
    assert "known platforms:" in message
    assert "openai" in message
    assert "ollama" in message
    assert provider.asked == []


def test_unknown_prefix_error_from_validation_exception_names_the_platforms(monkeypatch):
    provider = _install(monkeypatch, default_provider="openai")

    def reject(_settings):
        raise RuntimeError("provider rejected the model")

    monkeypatch.setattr(provider, "validate_model_settings", reject)

    with pytest.raises(ValueError) as excinfo:
        resolve_model_settings(
            model_ref="olama:llama3",
            default_settings={},
            max_tokens=None,
            context="refinement_model",
        )

    message = str(excinfo.value)
    assert "provider rejected the model" in message
    assert "prefix 'olama' is not a known platform" in message
    assert "read as a model name" in message
    assert "known platforms:" in message
    assert "ollama" in message
    assert provider.asked == []


def test_unknown_platform_in_settings_says_so_and_names_the_platforms(monkeypatch):
    _install(monkeypatch)

    with pytest.raises(ValueError) as excinfo:
        resolve_model_settings(
            model_ref={"platform": "lmstudio", "model_name": "local-model"},
            default_settings={},
            max_tokens=None,
            context="refinement_model",
        )

    message = str(excinfo.value)
    assert "model validation failed for platform 'lmstudio'" in message
    assert "known platforms:" in message
    assert "ollama" in message
    assert "openai" in message


def test_an_explicit_platform_stays_authoritative_for_a_colon_tag(monkeypatch):
    _install(monkeypatch)
    settings = resolve_model_settings(
        model_ref={"platform": "ollama", "model_name": "mistral:7b"},
        default_settings={},
        max_tokens=None,
        context="refinement_model",
    )
    assert settings["platform"] == "ollama"
    assert settings["model_name"] == "mistral:7b"


def test_resolve_model_keeps_an_explicit_platform_for_a_colon_tag():
    from lasagna.providers import SimpleLLMProvider

    provider = SimpleLLMProvider(default_provider="ollama")
    platform, model_name = provider._resolve_model(
        {"platform": "ollama", "model_name": "mistral:7b"}
    )
    assert platform == "ollama"
    assert model_name == "mistral:7b"


def test_mistral_tag_resolves_to_ollama_when_mistral_is_not_configured(monkeypatch):
    monkeypatch.delenv("MISTRAL_API_KEY", raising=False)
    _install(monkeypatch, default_provider="ollama")
    settings = resolve_model_settings(
        model_ref="mistral:7b",
        default_settings={},
        max_tokens=None,
        context="refinement_model",
    )
    assert settings["platform"] == "ollama"
    assert settings["model_name"] == "mistral:7b"
