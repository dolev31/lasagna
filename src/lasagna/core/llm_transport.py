"""The HTTP clients every OpenAI-compatible LLM client of the process sends through.

Each request names its model in its JSON body (``"model"``; an Azure
deployment in its URL). Before it goes on the wire it takes a slot of that
model's in-flight gate (:func:`lasagna.core.rate_limiter.inflight_gate`), and
gives it back when the response's headers arrive or the attempt fails. A
timed-out, unconnected or refused (408, 409, 425, 429, 5xx) attempt is counted
for the model, process-wide and on the usage meter of the row it belongs to
(:meth:`lasagna.utils.token_usage.UsageMeter.note_transport`), so a run shows
when an endpoint was slow. The sampling settings each request sends
(temperature, seed, output limit, reasoning effort; :data:`SAMPLING_FIELDS`)
are recorded there too, as sent, after any rewrite of the request. The client (the OpenAI SDK) retries such an attempt
with jittered exponential backoff, honouring a Retry-After, up to its
``max_retries``; each retry is a new attempt through the gate.

``RAG_EVAL_LLM_EXTRA_BODY`` (a JSON object, read once per process) is merged
into the body of every chat-completion request of the process, sync and async,
whichever role sends it (:func:`with_extra_body`): ``{"cache": {"no-cache":
true}}`` asks a LiteLLM proxy for a fresh reply every time, so the process's
own caches are its only caches. A field the request already sends wins, so
``RAG_EVAL_JUDGE_EXTRA_BODY`` and its retry variant apply on top.

:func:`client_settings` gives the keyword arguments a LangChain OpenAI chat
model or an ``openai.OpenAI`` client is built with: these HTTP clients, the
timeout (``RAG_EVAL_LLM_TIMEOUT_S``) and the retries
(``RAG_EVAL_LLM_MAX_RETRIES``).
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import threading
from typing import Any, Dict, Iterator, List, Optional, Tuple

import httpx

#: Statuses the OpenAI SDK retries (it also retries timeouts and connection errors).
RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})


#: The request fields that decide how a reply is sampled, recorded as sent
#: (None: not sent, so the provider's default applied).
SAMPLING_FIELDS = (
    "temperature",
    "top_p",
    "seed",
    "max_tokens",
    "max_completion_tokens",
    "reasoning_effort",
    "n",
    "presence_penalty",
    "frequency_penalty",
)


def _body(request: httpx.Request) -> Dict[str, Any]:
    try:
        raw = request.content
    except httpx.RequestNotRead:
        return {}
    if not raw:
        return {}
    try:
        body = json.loads(raw)
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


#: ``RAG_EVAL_LLM_EXTRA_BODY``, parsed on first use (see :func:`llm_extra_body`).
_EXTRA_BODY: Optional[Dict[str, Any]] = None
_EXTRA_BODY_READ = False
_EXTRA_BODY_LOCK = threading.Lock()


def llm_extra_body() -> Dict[str, Any]:
    """``RAG_EVAL_LLM_EXTRA_BODY``: the JSON object merged into every chat-completion
    request of the process ({} when unset). Read once; a value that is not a JSON
    object raises ``ValueError``."""
    global _EXTRA_BODY, _EXTRA_BODY_READ
    with _EXTRA_BODY_LOCK:
        if not _EXTRA_BODY_READ:
            import os

            raw = (os.environ.get("RAG_EVAL_LLM_EXTRA_BODY") or "").strip()
            value: Any = {}
            if raw:
                try:
                    value = json.loads(raw)
                except ValueError as exc:
                    raise ValueError(f"RAG_EVAL_LLM_EXTRA_BODY is not JSON: {exc}") from exc
                if not isinstance(value, dict):
                    raise ValueError("RAG_EVAL_LLM_EXTRA_BODY must be a JSON object")
            _EXTRA_BODY, _EXTRA_BODY_READ = value, True
        return dict(_EXTRA_BODY or {})


def reset_llm_extra_body() -> None:
    """Read ``RAG_EVAL_LLM_EXTRA_BODY`` again on next use (tests)."""
    global _EXTRA_BODY, _EXTRA_BODY_READ
    with _EXTRA_BODY_LOCK:
        _EXTRA_BODY, _EXTRA_BODY_READ = None, False


def _merged(extra: Dict[str, Any], body: Dict[str, Any]) -> Dict[str, Any]:
    """``extra`` under ``body``: nested objects merge, and the body's own value wins."""
    out = dict(extra)
    for key, value in body.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merged(out[key], value)
        else:
            out[key] = value
    return out


def with_extra_body(request: httpx.Request) -> httpx.Request:
    """``request`` with ``RAG_EVAL_LLM_EXTRA_BODY`` merged into its JSON body when it is a
    chat-completion request (the same request otherwise)."""
    extra = llm_extra_body()
    if not extra or request.method != "POST" or not request.url.path.endswith("/chat/completions"):
        return request
    body = _body(request)
    if not body:
        return request
    merged = _merged(extra, body)
    if merged == body:
        return request
    content = json.dumps(merged).encode("utf-8")
    headers = httpx.Headers(request.headers)
    headers["content-length"] = str(len(content))
    return httpx.Request(
        request.method, request.url, headers=headers, content=content, extensions=request.extensions
    )


def request_sampling(request: httpx.Request) -> Dict[str, Any]:
    """The sampling fields a request sends (:data:`SAMPLING_FIELDS`), None for each it leaves out."""
    body = _body(request)
    return {field: body.get(field) for field in SAMPLING_FIELDS}


def request_model(request: httpx.Request) -> Optional[str]:
    """The model a request asks for: its JSON body's ``model``, else an Azure deployment."""
    model = _body(request).get("model")
    if isinstance(model, str) and model:
        return model
    parts = request.url.path.split("/")
    if "deployments" in parts:
        i = parts.index("deployments")
        if i + 1 < len(parts) and parts[i + 1]:
            return parts[i + 1]
    return None


def _note(model: Optional[str], what: str) -> None:
    from lasagna.core.rate_limiter import inflight_gate
    from lasagna.utils.token_usage import active_meter

    inflight_gate(model).note(what)
    meter = active_meter()
    if meter is not None:
        meter.note_transport(model or "", what)


def _sent(model: Optional[str], request: httpx.Request) -> None:
    """Record, on the row's meter, the sampling settings this request sends."""
    from lasagna.utils.token_usage import active_meter

    meter = active_meter()
    if meter is not None:
        meter.note_sampling(model or "", request_sampling(request))


#: A response header a LiteLLM proxy sets only on a reply its response cache served.
CACHE_HIT_HEADER = "x-litellm-cache-key"

#: Replies a proxy's response cache served, seen by this context (see :func:`watch_cache_hits`).
_CACHE_HITS: "contextvars.ContextVar[Optional[List[str]]]" = contextvars.ContextVar(
    "lasagna_llm_cache_hits", default=None
)


@contextlib.contextmanager
def watch_cache_hits() -> Iterator[List[str]]:
    """Collect the models whose replies a proxy's response cache served, for calls made
    inside (threads started inside with a copy of the context carry it)."""
    token = _CACHE_HITS.set([])
    try:
        yield _CACHE_HITS.get()
    finally:
        _CACHE_HITS.reset(token)


def _outcome(model: Optional[str], response: httpx.Response) -> None:
    from lasagna.utils.token_usage import active_meter

    meter = active_meter()
    if meter is not None:
        meter.note_transport(model or "", "attempts")
    if response.status_code in RETRYABLE_STATUS:
        _note(model, "retryable_status")
    if response.status_code == 200 and CACHE_HIT_HEADER in response.headers:
        _note(model, "proxy_cache_hits")
        seen = _CACHE_HITS.get()
        if seen is not None:
            seen.append(model or "")


#: Refusals by a content filter seen by this context (see :func:`watch_refusals`).
_REFUSALS: "contextvars.ContextVar[Optional[List[str]]]" = contextvars.ContextVar(
    "lasagna_llm_refusals", default=None
)


@contextlib.contextmanager
def watch_refusals() -> Iterator[List[str]]:
    """Collect the models whose replies a content filter refused, for calls made inside
    (threads and event loops started inside carry the context)."""
    token = _REFUSALS.set([])
    try:
        yield _REFUSALS.get()
    finally:
        _REFUSALS.reset(token)


def _refused(status: int, body: str) -> bool:
    """A content-filter refusal on the wire: a 400 whose body names a content filter or
    policy, or a reply (200) whose ``finish_reason`` is ``content_filter``. Azure's
    ordinary replies carry ``content_filter_results``, which is no refusal."""
    from lasagna.core.rate_limiter import CONTENT_FILTER_MARKERS

    text = body.lower().replace(" ", "")
    if status == 400:
        return any(m.replace(" ", "") in text for m in CONTENT_FILTER_MARKERS)
    return '"finish_reason":"content_filter"' in text


def _check_refusal(model: Optional[str], response: httpx.Response, body: Optional[str]) -> None:
    if body is None or not _refused(response.status_code, body):
        return
    _note(model, "content_filter_refusals")
    seen = _REFUSALS.get()
    if seen is not None:
        seen.append(model or "")


def _failure(model: Optional[str], exc: BaseException) -> None:
    from lasagna.utils.token_usage import active_meter

    meter = active_meter()
    if meter is not None:
        meter.note_transport(model or "", "attempts")
    if isinstance(exc, httpx.TimeoutException):
        _note(model, "timeouts")
    elif isinstance(exc, httpx.TransportError):
        _note(model, "connection_errors")


class GatedTransport(httpx.BaseTransport):
    """A sync transport that holds the model's in-flight slot for each attempt."""

    def __init__(self, inner: Optional[httpx.BaseTransport] = None) -> None:
        self._inner = inner or httpx.HTTPTransport()

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        from lasagna.core.rate_limiter import inflight_gate

        request = with_extra_body(request)
        model = request_model(request)
        _sent(model, request)
        gate = inflight_gate(model)
        gate.enter()
        try:
            response = self._inner.handle_request(request)
            body = None
            if response.status_code == 400 or (
                response.status_code == 200 and "json" in response.headers.get("content-type", "")
            ):
                response.read()
                body = response.text
        except Exception as exc:
            _failure(model, exc)
            raise
        finally:
            gate.exit()
        _outcome(model, response)
        _check_refusal(model, response, body)
        return response

    def close(self) -> None:
        self._inner.close()


class AsyncGatedTransport(httpx.AsyncBaseTransport):
    """The async :class:`GatedTransport`: waits for a slot without blocking the loop.

    One connection pool per event loop. The process shares one async client,
    and the harness runs a sample's agentic search in an ``asyncio.run`` of its
    own, so several loops send through it at once; an httpx pool's locks belong
    to the loop that made them, and a pool shared across loops left requests
    waiting for a wake-up that came on another loop (a run that stalled with
    nothing on the wire). Each loop now gets a pool of its own; a pool is
    dropped with its loop.
    """

    def __init__(self, inner: Optional[httpx.AsyncBaseTransport] = None) -> None:
        import weakref

        self._fixed = inner
        self._pools: "weakref.WeakKeyDictionary[Any, httpx.AsyncBaseTransport]" = (
            weakref.WeakKeyDictionary()
        )
        self._pools_lock = threading.Lock()

    def _inner(self) -> httpx.AsyncBaseTransport:
        if self._fixed is not None:
            return self._fixed
        import asyncio

        loop = asyncio.get_running_loop()
        with self._pools_lock:
            pool = self._pools.get(loop)
            if pool is None:
                pool = self._pools[loop] = httpx.AsyncHTTPTransport(limits=_LIMITS)
            return pool

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        from lasagna.core.rate_limiter import inflight_gate

        request = with_extra_body(request)
        model = request_model(request)
        _sent(model, request)
        gate = inflight_gate(model)
        await gate.aenter()
        try:
            response = await self._inner().handle_async_request(request)
            body = None
            if response.status_code == 400 or (
                response.status_code == 200 and "json" in response.headers.get("content-type", "")
            ):
                await response.aread()
                body = response.text
        except Exception as exc:
            _failure(model, exc)
            raise
        finally:
            gate.exit()
        _outcome(model, response)
        _check_refusal(model, response, body)
        return response

    async def aclose(self) -> None:
        if self._fixed is not None:
            await self._fixed.aclose()
            return
        import asyncio

        loop = asyncio.get_running_loop()
        with self._pools_lock:
            pool = self._pools.pop(loop, None)
        if pool is not None:
            await pool.aclose()


#: Enough connections for every model's cap; the gates do the limiting.
_LIMITS = httpx.Limits(max_connections=2000, max_keepalive_connections=200)

_clients: Dict[float, Tuple[httpx.Client, httpx.AsyncClient]] = {}
_clients_lock = threading.Lock()


def http_clients(timeout_s: float) -> Tuple[httpx.Client, httpx.AsyncClient]:
    """The process's gated sync and async HTTP clients for ``timeout_s``.

    One pair per process and timeout, as LangChain keeps its own default
    clients, so every model of the process shares one connection pool.
    """
    key = float(timeout_s)
    with _clients_lock:
        pair = _clients.get(key)
        if pair is None:
            timeout = httpx.Timeout(timeout_s, connect=min(30.0, timeout_s))
            pair = _clients[key] = (
                httpx.Client(transport=GatedTransport(), timeout=timeout, limits=_LIMITS),
                httpx.AsyncClient(transport=AsyncGatedTransport(), timeout=timeout, limits=_LIMITS),
            )
        return pair


def client_settings() -> Dict[str, Any]:
    """``timeout``, the gated HTTP clients and, when set, ``max_retries``.

    ``max_retries`` is ``RAG_EVAL_LLM_MAX_RETRIES`` when that variable is set,
    else the client's own default (the OpenAI SDK retries twice).
    """
    import os

    from lasagna.core.config import eval_recording_settings

    s = eval_recording_settings()
    llm_extra_body()  # a malformed RAG_EVAL_LLM_EXTRA_BODY fails here, before any call
    sync_client, async_client = http_clients(s.llm_timeout_s)
    out: Dict[str, Any] = {
        "timeout": s.llm_timeout_s,
        "http_client": sync_client,
        "http_async_client": async_client,
    }
    if (os.environ.get("RAG_EVAL_LLM_MAX_RETRIES") or "").strip():
        out["max_retries"] = s.llm_max_retries
    return out
