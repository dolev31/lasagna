"""Model utilities for RAG system using provider abstraction.

This module provides utilities for resolving model references to
LLM-compatible settings. It uses the provider abstraction layer
to support both Lasagna and standalone deployments.

Backward Compatibility:
- Same function signatures as before
- Same behavior when running in the host application
- Uses provider registry for model resolution
"""

import os
from typing import Any, Dict, Optional

from loguru import logger


def message_text(message: Any) -> str:
    """The text of a chat model's reply, whatever shape its content has.

    ``content`` is a string for most providers but a list of blocks for
    Anthropic models with thinking or tool use, and for OpenAI's Responses
    API: ``[{"type": "thinking", ...}, {"type": "text", "text": "Paris"}]``.
    Code that called ``.strip()`` on it crashed, or, inside a ``try``, quietly
    took its fallback on every call. Only text blocks are kept; a plain string
    is returned as it is.
    """
    content = getattr(message, "content", message)
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


def get_default_model_name(fallback: str = "gpt-6-luna") -> str:
    """Get the default model name from environment or config.

    Resolution order:
        1. MODEL_NAME environment variable
        2. Config provider's agent.action.model model_name
        3. Hardcoded fallback (gpt-6-luna)

    This centralises the model name resolution so that every component
    in the knowledge package picks up the same default.
    """
    env_model = os.environ.get("MODEL_NAME", "")
    if env_model:
        return env_model

    try:
        from lasagna.providers import get_config_provider

        provider = get_config_provider()
        settings = provider.get_llm_settings("agent.action.model")
        if settings and settings.get("model_name"):
            return settings["model_name"]
    except (RuntimeError, Exception):
        pass

    return fallback


def known_platforms(provider: Any = None) -> Any:
    """The platform names a provider knows, for reading ``platform:model`` references.

    Uses the provider's ``SUPPORTED_PLATFORMS`` when it has one. A custom
    provider that does not declare a table falls back to the built-in names
    plus its ``default_provider``; with no provider at all the built-in names
    are still known.
    """
    if provider is not None:
        platforms = getattr(provider, "SUPPORTED_PLATFORMS", None)
        if platforms:
            return platforms
        default = getattr(provider, "default_provider", None)
    else:
        default = None

    from lasagna.providers.llm_provider import SimpleLLMProvider

    names = set(SimpleLLMProvider.SUPPORTED_PLATFORMS)
    if default:
        names.add(default)
    return names


def split_model_reference(
    model_ref: str,
    platforms: Any = None,
    *,
    default_platform: Optional[str] = None,
    provider: Any = None,
) -> "tuple[Optional[str], str]":
    """Read a model reference as (platform, model_name).

    Accepted forms are model, model:tag, platform:model and
    platform:model:tag. The part before the first colon is a platform only
    when it is in platforms (the platforms the provider knows) and the
    platform is actually configured in this environment. A known prefix that is
    not configured (no API key / base URL for it) is kept as part of the model
    name when the default platform is one whose tags contain colons (such as
    Ollama), so mistral:7b keeps working as an Ollama tag instead of being
    misread as the mistral platform. platform:model is always
    unambiguous.

    platforms may be omitted when provider is given; default_platform
    defaults to provider.default_provider.
    """
    if not isinstance(model_ref, str) or ":" not in model_ref:
        return None, model_ref
    if provider is not None:
        platforms = known_platforms(provider)
        if default_platform is None:
            default_platform = getattr(provider, "default_provider", None)
    if not platforms:
        return None, model_ref
    prefix, rest = model_ref.split(":", 1)
    prefix = prefix.strip()
    rest = rest.strip()
    if prefix not in platforms:
        return None, model_ref

    # A known prefix is a platform unless it is not configured in this
    # environment and the default platform is one whose model names contain
    # colons (Ollama). In that case the reference is kept as a model name.
    colon_tag_platforms = {"ollama"}
    if default_platform in colon_tag_platforms and prefix != default_platform:
        configured = True
        if provider is not None and hasattr(provider, "validate_model_settings"):
            try:
                configured = bool(
                    provider.validate_model_settings(
                        {"platform": prefix, "model_name": rest or "x"}
                    )
                )
            except Exception:
                configured = False
        if not configured:
            return None, model_ref

    return prefix, rest


def get_default_model_settings() -> Dict[str, Any]:
    """Get default model settings via the config provider.

    Resolves 'agent.action.model' through the provider abstraction layer.
    Returns empty dict if no provider is configured.
    """
    from lasagna.providers import get_config_provider

    try:
        provider = get_config_provider()
        settings = provider.get_llm_settings("agent.action.model")
        if settings:
            return settings
    except RuntimeError:
        pass
    return {}


def is_langfuse_tracing_enabled() -> bool:
    """Check if Langfuse tracing is enabled via environment variable.

    Set RAG_LANGFUSE_TRACING=true to enable.
    """
    from lasagna.core.config import env_flag

    return env_flag("RAG_LANGFUSE_TRACING")


def _to_dict(obj: Any) -> Dict[str, Any]:
    """Convert various object types to dictionary.

    Args:
        obj: Object to convert (dict, Dynaconf, or object with to_dict())

    Returns:
        Dictionary representation

    Raises:
        ValueError: If object type not supported
    """
    if obj is None:
        return {}
    if hasattr(obj, "to_dict"):
        return obj.to_dict()
    if isinstance(obj, dict):
        return obj.copy()
    raise ValueError(f"Unsupported model settings type: {type(obj)}")


def _resolve_settings_path_via_provider(path: str) -> Optional[Any]:
    """Resolve settings path using the config provider.

    Args:
        path: Dotted path like 'agent.action.model'

    Returns:
        Settings value or None if not found
    """
    from lasagna.providers import get_config_provider

    try:
        provider = get_config_provider()
        return provider.get_llm_settings(path)
    except RuntimeError:
        # No provider configured - will fall back to default_settings
        return None


def resolve_model_settings(
    model_ref: Any, default_settings: Any, max_tokens: Optional[int], context: str
) -> Dict[str, Any]:
    """Resolve a model reference to provider-compatible settings.

    This function maintains full backward compatibility while using
    the provider abstraction internally.

    Accepted model reference forms:
        - ``model`` - a model name on the default platform (e.g. ``gpt-6-luna``)
        - ``model:tag`` - a model name with a tag on the default platform
          (e.g. ``llama3:latest``, ``qwen3:8b``)
        - ``platform:model`` - a model on a named platform (e.g. ``openai:gpt-6-luna``)
        - ``platform:model:tag`` - a tagged model on a named platform
          (e.g. ``ollama:llama3:latest``)

    The part before the first colon is read as a platform only when it names a
    platform the provider knows; otherwise the whole reference is a model name.

    Args:
        model_ref: Model reference - can be:
            - None: Use default_settings
            - str "default", "lasagna_default", "agent_default": Use default_settings
            - str with ".": Path like "agent.action.model" - resolve via provider
            - str with ":": Platform:model like "openai:gpt-6-luna" when the
              prefix is a known platform; otherwise a model name/tag
            - str (other): Use as model_name override with default_settings
            - dict: Use directly as settings
        default_settings: Fallback settings if model_ref not resolved
        max_tokens: Required max tokens for output
        context: Description for error messages (e.g., "Query enhancement")

    Returns:
        Dictionary with model settings including 'platform', 'model_name', etc.

    Raises:
        ValueError: If required fields missing or model unavailable
    """
    from lasagna.providers import get_llm_provider

    model_name_override: Optional[str] = None
    model_settings_obj: Optional[Any] = None
    unknown_prefix: Optional[str] = None
    platform_prefix: Optional[str] = None

    # Handle special default references
    if isinstance(model_ref, str) and model_ref.strip().lower() in {
        "default",
        "lasagna_default",
        "agent_default",
        "agent.action.model",
    }:
        model_ref = None

    # Resolve model reference to settings object
    if model_ref is None:
        model_settings_obj = default_settings
    elif isinstance(model_ref, str):
        # Try dotted path (e.g., "agent.action.model"). A colon marks a model
        # reference, not a path: Ollama tags such as "llama3.1:8b" contain both
        # a dot and a colon and must not be looked up as settings.
        if "." in model_ref and ":" not in model_ref:
            model_settings_obj = _resolve_settings_path_via_provider(model_ref)

        # Try platform:model format (e.g., "openai:gpt-6-luna",
        # "ollama:llama3:latest") only when the prefix is a known platform.
        if model_settings_obj is None and ":" in model_ref:
            try:
                llm_provider = get_llm_provider()
            except RuntimeError:
                llm_provider = None
            platform, model_name = split_model_reference(model_ref, provider=llm_provider)
            if platform is not None:
                model_settings_obj = {
                    "platform": platform,
                    "model_name": model_name,
                }
                platform_prefix = platform
            else:
                unknown_prefix = model_ref.split(":", 1)[0].strip() or model_ref

        # Use as model name override
        if model_settings_obj is None:
            model_settings_obj = default_settings
            model_name_override = model_ref
    else:
        # Assume dict-like object
        model_settings_obj = model_ref

    # Convert to dict
    model_settings = _to_dict(model_settings_obj)

    # Apply model name override
    if model_name_override:
        model_settings["model_name"] = model_name_override

    # Apply max_tokens
    if max_tokens is not None:
        model_settings["max_tokens"] = max_tokens

    # Default max_tokens if not set (common for standalone knowledge package)
    if "max_tokens" not in model_settings or model_settings["max_tokens"] is None:
        model_settings["max_tokens"] = 4096

    if "platform" not in model_settings:
        # Try to infer platform from the LLM provider's default
        try:
            llm_provider = get_llm_provider()
            if hasattr(llm_provider, "default_provider"):
                model_settings["platform"] = llm_provider.default_provider
                if "model_name" not in model_settings:
                    model_settings["model_name"] = get_default_model_name(
                        getattr(llm_provider, "SUPPORTED_PLATFORMS", {}).get(
                            llm_provider.default_provider, "gpt-6-luna"
                        )
                    )
                logger.debug(f"Inferred platform={model_settings['platform']} for {context}")
            else:
                raise ValueError(f"{context} model settings missing required 'platform' field")
        except RuntimeError:
            raise ValueError(f"{context} model settings missing required 'platform' field")

    # Validate model is available via provider
    try:
        llm_provider = get_llm_provider()
    except RuntimeError as e:
        # No provider configured - skip validation
        logger.warning(f"Skipping model validation (no provider): {e}")
    else:
        platform = model_settings.get("platform")
        known = known_platforms(llm_provider)
        known_list = ", ".join(sorted(str(name) for name in known)) if known else ""
        default_platform = getattr(llm_provider, "default_provider", None)
        colon_tag_platforms = {"ollama"}

        def _did_you_mean() -> str:
            if (
                platform_prefix is not None
                and platform_prefix != default_platform
                and default_platform in colon_tag_platforms
                and isinstance(model_ref, str)
            ):
                return f"; did you mean {default_platform}:{model_ref}?"
            return ""

        try:
            valid = llm_provider.validate_model_settings(model_settings)
        except Exception as e:
            message = f"{context} model unavailable: {e}"
            if unknown_prefix:
                message += (
                    f"; prefix '{unknown_prefix}' is not a known platform, so the "
                    f"reference was read as a model name"
                )
            message += _did_you_mean()
            if known_list:
                message += f"; known platforms: {known_list}"
            raise ValueError(message) from e
        if not valid:
            message = (
                f"{context} model unavailable: model validation failed for platform "
                f"'{platform}', model '{model_settings.get('model_name')}'"
            )
            if unknown_prefix:
                message += (
                    f"; prefix '{unknown_prefix}' is not a known platform, so the "
                    f"reference was read as a model name"
                )
            message += _did_you_mean()
            if known_list:
                message += f"; known platforms: {known_list}"
            raise ValueError(message)

    logger.debug(
        f"Resolved {context} model settings: platform={model_settings.get('platform')}, "
        f"model_name={model_settings.get('model_name')}"
    )
    return model_settings
