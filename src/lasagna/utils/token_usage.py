"""Count the tokens a run actually spent, and refuse to price them.

Every cost number this package reported was zero. `input_tokens` and
`output_tokens` were read off ``chunk.metadata`` in the experiment harness, and
nothing anywhere ever wrote those keys, so ``estimated_cost_usd``,
``system_cost_usd`` and ``eval_cost_usd`` summed zeros, every report printed
``$0.00000``, and ``quality_per_dollar`` divided by zero and came out ``inf``.
Meanwhile the ``AIMessage`` carrying the real usage was reduced to ``.content``
on the line after it arrived.

**Counted at the provider, not at the call sites.** Every chat model in the
package comes from ``SimpleLLMProvider.get_chat_model``, so attaching a callback
there counts the agentic graph, HyDE, query enhancement, generation and the
LangChain judge alike. Instrumenting call sites instead means the number is
wrong the moment somebody adds a call, and wrong in the direction that flatters
the result — a technique that quietly spends more looks free.

**Tokens, never dollars.** A price table in a published bundle is a fabricated
number: prices change, they differ by tier, region and commitment, and a reader
in a year cannot tell a stale rate from a real measurement. Tokens are what was
actually observed; anyone who wants a cost multiplies by the rate they actually
pay. This is why ``_get_cost_rates`` and ``_DEFAULT_COST_TABLE`` are gone rather
than fixed. A sweep can still ask for a dollar figure (``prices:``): it is
computed from these counts in ``knowledge_evaluation_sdk/cost.py``, named
``cost_usd_estimate``, and recorded with the table and rates it came from, so
the counts here remain the record and the dollars a labelled estimate.

**A replayed response counts as it did cold.** A call the experiment's LLM
cache serves carries the usage of the call that produced it, so a warm run
reports the tokens the system spends, not the zero it paid this time.

**Zero and unmeasured are different.** ``llm_calls == 0`` means no call was seen,
which for a retrieval-only arm is the truth and for an uninstrumented client is
a silent undercount. Consumers should read :meth:`TokenUsage.measured` rather
than treating a zero as a measurement.
"""

from __future__ import annotations

import contextvars
import functools
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional, Tuple

from loguru import logger

#: The two things worth separating. A researcher comparing techniques cares
#: what the *system* spent; what the judge spent is the price of measuring, and
#: adding them together makes an expensive judge look like an expensive
#: pipeline.
SYSTEM = "system"
EVAL = "eval"


@dataclass
class TokenUsage:
    """Tokens and calls observed in one scope."""

    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0
    #: Replies that came back empty at their output-token limit (``length`` in
    #: ``finish_reason`` or Ollama's ``done_reason``, Anthropic's ``stop_reason``
    #: ``max_tokens``, Google's ``MAX_TOKENS``, and no text):
    #: a reasoning model can spend the limit before it answers. A reply cut off
    #: mid-text is not one. Not a number in the results; the error that
    #: reports empty answers names it (#114).
    cut_off: int = 0

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def measured(self) -> bool:
        """Whether anything was actually observed.

        An all-zero record is ambiguous — no calls were made, or the client
        making them was not instrumented — and the two must not be reported the
        same way.
        """
        return self.llm_calls > 0

    def add(self, other: "TokenUsage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.llm_calls += other.llm_calls
        self.cut_off += other.cut_off

    def to_dict(self, prefix: str = "") -> Dict[str, float]:
        return {
            f"{prefix}input_tokens": float(self.input_tokens),
            f"{prefix}output_tokens": float(self.output_tokens),
            f"{prefix}llm_calls": float(self.llm_calls),
        }


def _first_int(mapping: Any, *keys: str) -> Optional[int]:
    """First present, integer-coercible value among ``keys``."""
    if not isinstance(mapping, dict):
        return None
    for key in keys:
        value = mapping.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except (TypeError, ValueError):
            continue
    return None


def extract_usage(response: Any) -> TokenUsage:
    """Pull token counts off whatever an LLM call returned.

    Providers disagree on where usage lives and on what to call it, and a
    wrong guess here shows up as a confident zero rather than an error. The
    orderings below are widest-first: ``usage_metadata`` is the normalised
    LangChain field, then the provider-native blobs, then the aggregate
    ``LLMResult`` shape.

    A response with no recognisable usage returns a record with
    ``llm_calls == 0``, so it reads as unmeasured rather than as free.
    """
    # LangChain >=0.2 normalises onto the message itself.
    meta = getattr(response, "usage_metadata", None)
    tokens_in = _first_int(meta, "input_tokens", "prompt_tokens")
    tokens_out = _first_int(meta, "output_tokens", "completion_tokens")

    if tokens_in is None and tokens_out is None:
        for holder in ("response_metadata", "additional_kwargs", "llm_output"):
            blob = getattr(response, holder, None)
            if not isinstance(blob, dict):
                continue
            usage = blob.get("token_usage") or blob.get("usage") or {}
            tokens_in = _first_int(usage, "prompt_tokens", "input_tokens")
            tokens_out = _first_int(usage, "completion_tokens", "output_tokens")
            if tokens_in is not None or tokens_out is not None:
                break

    # OpenAI SDK responses carry a `usage` object, not a dict.
    if tokens_in is None and tokens_out is None:
        usage_obj = getattr(response, "usage", None)
        if usage_obj is not None and not isinstance(usage_obj, dict):
            tokens_in = getattr(usage_obj, "prompt_tokens", None) or getattr(
                usage_obj, "input_tokens", None
            )
            tokens_out = getattr(usage_obj, "completion_tokens", None) or getattr(
                usage_obj, "output_tokens", None
            )
        elif isinstance(usage_obj, dict):
            tokens_in = _first_int(usage_obj, "prompt_tokens", "input_tokens")
            tokens_out = _first_int(usage_obj, "completion_tokens", "output_tokens")

    if tokens_in is None and tokens_out is None:
        return TokenUsage()

    return TokenUsage(
        input_tokens=int(tokens_in or 0),
        output_tokens=int(tokens_out or 0),
        llm_calls=1,
    )


def _identity_from(blob: Any) -> Tuple[Optional[str], Optional[str]]:
    if not isinstance(blob, dict):
        return None, None
    model = blob.get("model_name") or blob.get("model") or blob.get("model_id")
    fingerprint = blob.get("system_fingerprint")
    return (str(model) if model else None, str(fingerprint) if fingerprint else None)


def extract_identity(response: Any) -> Tuple[Optional[str], Optional[str]]:
    """The model id and system fingerprint the API returned with a response.

    What the endpoint says served the call, which can differ from the name
    that was asked for (an alias, a dated snapshot, a proxy's routing). Read
    from an OpenAI SDK response (``model``, ``system_fingerprint``), a
    LangChain message (``response_metadata``) or an ``LLMResult``
    (``llm_output``, then each generation's message). ``(None, None)`` when
    the response names neither.
    """
    model = fingerprint = None
    if response is None:
        return None, None
    raw_model = getattr(response, "model", None)
    if isinstance(raw_model, str) and raw_model:
        model = raw_model
    raw_fp = getattr(response, "system_fingerprint", None)
    if isinstance(raw_fp, str) and raw_fp:
        fingerprint = raw_fp
    for holder in ("response_metadata", "llm_output"):
        m, f = _identity_from(getattr(response, holder, None))
        model, fingerprint = model or m, fingerprint or f
    if model is None or fingerprint is None:
        for batch in getattr(response, "generations", None) or []:
            for generation in batch or []:
                message = getattr(generation, "message", None)
                m, f = _identity_from(getattr(message, "response_metadata", None))
                if not (m or f):
                    m, f = _identity_from(getattr(generation, "generation_info", None))
                model, fingerprint = model or m, fingerprint or f
    return model, fingerprint


class UsageMeter:
    """Accumulates token usage across everything running inside a ``with``.

    Held in a :mod:`contextvars` variable rather than passed down, because the
    calls being counted happen inside a graph several layers below the code
    that wants the total, and threading a counter through every signature would
    be a change to every signature.

    Nothing is counted when no meter is active, which is the normal case for
    library users. The cost of the instrumentation is then one attribute read
    per LLM call.
    """

    def __init__(self) -> None:
        self._by_scope: Dict[str, TokenUsage] = {}
        #: Usage by the stage it was spent in (:func:`llm_stage`), across scopes.
        self._by_stage: Dict[str, TokenUsage] = {}
        #: (model, system_fingerprint) -> responses, per scope.
        self._models: Dict[str, Dict[Tuple[str, str], int]] = {}
        #: model -> what its HTTP attempts met (lasagna.core.llm_transport).
        self._transport: Dict[str, Dict[str, int]] = {}
        #: model -> the distinct sampling settings its requests sent, as JSON.
        self._sampling: Dict[str, Dict[str, int]] = {}
        self._token: Any = None
        self._lock = threading.Lock()

    # -- accumulation -------------------------------------------------------

    def record(
        self,
        usage: TokenUsage,
        scope: Optional[str] = None,
        identity: Optional[Tuple[Optional[str], Optional[str]]] = None,
    ) -> None:
        """Add one observation. Safe to call from several threads.

        The harness runs RAGAS in worker threads via ``asyncio.to_thread`` and
        can have more than one in flight, all reporting into the same meter.
        ``+=`` on an attribute is a read and a write, so without the lock two
        threads finishing together can drop one of the counts -- an undercount
        that looks like a plausible number.
        """
        name = scope or _active_scope.get()
        if identity is not None and (identity[0] or identity[1]):
            key = (identity[0] or "", identity[1] or "")
            with self._lock:
                seen = self._models.setdefault(name, {})
                seen[key] = seen.get(key, 0) + 1
        if not usage.measured and not usage.cut_off:
            return
        stage = _active_stage.get() or name
        with self._lock:
            self._by_scope.setdefault(name, TokenUsage()).add(usage)
            self._by_stage.setdefault(stage, TokenUsage()).add(usage)

    def usage(self, scope: str) -> TokenUsage:
        return self._by_scope.get(scope, TokenUsage())

    def models(self, scope: Optional[str] = None) -> List[Dict[str, Any]]:
        """The model ids and system fingerprints the API returned, with how many responses each.

        One scope's, or every scope's when ``scope`` is None.
        """
        with self._lock:
            merged: Dict[Tuple[str, str], int] = {}
            for name, seen in self._models.items():
                if scope is not None and name != scope:
                    continue
                for key, n in seen.items():
                    merged[key] = merged.get(key, 0) + n
        return [
            {"model": m or None, "system_fingerprint": f or None, "responses": n}
            for (m, f), n in sorted(merged.items())
        ]

    def note_transport(self, model: str, what: str) -> None:
        """Count one HTTP attempt to ``model`` (``attempts``) or what it met
        (``timeouts``, ``connection_errors``, ``retryable_status``)."""
        with self._lock:
            seen = self._transport.setdefault(model, {})
            seen[what] = seen.get(what, 0) + 1

    def note_sampling(self, model: str, sent: Dict[str, Any]) -> None:
        """Record the sampling settings one request to ``model`` sent."""
        import json

        key = json.dumps(sent, sort_keys=True, default=str)
        with self._lock:
            seen = self._sampling.setdefault(model, {})
            seen[key] = seen.get(key, 0) + 1

    def sampling(self) -> Dict[str, List[Dict[str, Any]]]:
        """Per model: each distinct set of sampling settings its requests sent, with
        how many requests sent it (``requests``); a field it left out is None."""
        import json

        with self._lock:
            return {
                model: [{**json.loads(k), "requests": n} for k, n in sorted(seen.items())]
                for model, seen in sorted(self._sampling.items())
            }

    def transport(self) -> Dict[str, Dict[str, int]]:
        """Per model: HTTP attempts, and the ones that timed out, failed to connect
        or were refused with a retryable status (each one the client retries)."""
        with self._lock:
            out = {}
            for model, seen in sorted(self._transport.items()):
                row = {k: int(seen.get(k, 0)) for k in _TRANSPORT_KEYS}
                row["retries"] = (
                    row["timeouts"] + row["connection_errors"] + row["retryable_status"]
                )
                out[model] = row
            return out

    def stages(self) -> Dict[str, Dict[str, float]]:
        """Tokens and LLM calls by the stage they were spent in (:func:`llm_stage`)."""
        with self._lock:
            return {name: usage.to_dict() for name, usage in sorted(self._by_stage.items())}

    def merge(self, other: "UsageMeter") -> None:
        """Add everything ``other`` observed to this meter."""
        with other._lock:
            scopes = {k: TokenUsage(**vars(v)) for k, v in other._by_scope.items()}
            stages = {k: TokenUsage(**vars(v)) for k, v in other._by_stage.items()}
            models = {k: dict(v) for k, v in other._models.items()}
            transport = {k: dict(v) for k, v in other._transport.items()}
            sampling = {k: dict(v) for k, v in other._sampling.items()}
        with self._lock:
            for model, seen in sampling.items():
                mine_s = self._sampling.setdefault(model, {})
                for key, n in seen.items():
                    mine_s[key] = mine_s.get(key, 0) + n
            for model, seen in transport.items():
                mine_t = self._transport.setdefault(model, {})
                for key, n in seen.items():
                    mine_t[key] = mine_t.get(key, 0) + n
            for name, usage in scopes.items():
                self._by_scope.setdefault(name, TokenUsage()).add(usage)
            for name, usage in stages.items():
                self._by_stage.setdefault(name, TokenUsage()).add(usage)
            for name, seen in models.items():
                mine = self._models.setdefault(name, {})
                for key, n in seen.items():
                    mine[key] = mine.get(key, 0) + n

    def total(self) -> TokenUsage:
        combined = TokenUsage()
        for usage in self._by_scope.values():
            combined.add(usage)
        return combined

    def snapshot(self) -> Dict[str, TokenUsage]:
        with self._lock:
            return {
                name: TokenUsage(
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    llm_calls=usage.llm_calls,
                    cut_off=usage.cut_off,
                )
                for name, usage in self._by_scope.items()
            }

    def reset(self) -> None:
        with self._lock:
            self._by_scope.clear()
            self._by_stage.clear()
            self._models.clear()
            self._transport.clear()
            self._sampling.clear()

    # -- activation ---------------------------------------------------------

    def __enter__(self) -> "UsageMeter":
        self._token = _active_meter.set(self)
        return self

    def __exit__(self, *exc: Any) -> None:
        if self._token is not None:
            _active_meter.reset(self._token)
            self._token = None

    @contextmanager
    def scope(self, name: str) -> Iterator["UsageMeter"]:
        """Attribute everything inside to ``name`` (``SYSTEM`` or ``EVAL``)."""
        token = _active_scope.set(name)
        try:
            yield self
        finally:
            _active_scope.reset(token)


_active_meter: contextvars.ContextVar[Optional[UsageMeter]] = contextvars.ContextVar(
    "lasagna_usage_meter", default=None
)
_active_scope: contextvars.ContextVar[str] = contextvars.ContextVar(
    "lasagna_usage_scope", default=SYSTEM
)
#: What :meth:`UsageMeter.transport` reports per model.
_TRANSPORT_KEYS = ("attempts", "timeouts", "connection_errors", "retryable_status")

#: The pipeline stage an LLM call belongs to, when the code making it says so.
_active_stage: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "lasagna_usage_stage", default=None
)


@contextmanager
def llm_stage(name: str) -> Iterator[None]:
    """Attribute the LLM calls made inside to stage ``name`` (``hyde``, ``crag``, ...).

    The innermost stage wins, so a pipeline stage that wraps its own calls is
    counted under its name inside the harness's coarser ``search`` region.
    A meter reports the split through :meth:`UsageMeter.stages`.
    """
    token = _active_stage.set(name)
    try:
        yield
    finally:
        _active_stage.reset(token)


def active_meter() -> Optional[UsageMeter]:
    return _active_meter.get()


def record_usage(response: Any, scope: Optional[str] = None) -> TokenUsage:
    """Count one response against the active meter, if there is one."""
    usage = extract_usage(response)
    meter = _active_meter.get()
    if meter is not None:
        meter.record(usage, scope, identity=extract_identity(response))
    return usage


@contextmanager
def usage_scope(name: str) -> Iterator[None]:
    """Attribute usage to ``name`` whether or not a meter is active."""
    token = _active_scope.set(name)
    try:
        yield
    finally:
        _active_scope.reset(token)


# ---------------------------------------------------------------------------
# LangChain
# ---------------------------------------------------------------------------


def usage_callback_handler() -> Any:
    """A LangChain callback that reports every completion to the active meter.

    Built lazily so importing this module does not import langchain_core, which
    the offline paths do without ever making a call.
    """
    from langchain_core.callbacks import BaseCallbackHandler

    class _UsageCallbackHandler(BaseCallbackHandler):
        #: Callbacks must never break the call they observe. A provider that
        #: reports usage in a shape not handled here should cost the run a
        #: missing number, not a failed benchmark.
        raise_error = False

        def __init__(self) -> None:
            super().__init__()
            #: Tokens booked with the model's limiter per run, settled at its end.
            self._booked: Dict[Any, Tuple[int, Optional[str]]] = {}
            #: The model of each run, for a Retry-After on its error.
            self._model_of: Dict[Any, Optional[str]] = {}

        def _book(self, payload: Any, kwargs: Dict[str, Any]) -> None:
            run_id = kwargs.get("run_id")
            model = _invoked_model(kwargs)
            self._model_of[run_id] = model
            limiter = _shared_limiter(model)
            if limiter is None:
                return
            from lasagna.core.rate_limiter import estimate_tokens

            tokens = estimate_tokens(payload)
            self._booked[run_id] = (tokens, model)
            limiter.acquire(tokens)

        def on_chat_model_start(self, serialized: Any, messages: Any, **kwargs: Any) -> None:
            self._book(messages, kwargs)

        def on_llm_start(self, serialized: Any, prompts: Any, **kwargs: Any) -> None:
            self._book(prompts, kwargs)

        def on_llm_end(self, response: Any, **kwargs: Any) -> None:
            _count_llm_call("ok")
            self._model_of.pop(kwargs.get("run_id"), None)
            booked = self._booked.pop(kwargs.get("run_id"), None)
            meter = _active_meter.get()
            if meter is None and booked is None:
                return
            usage = extract_usage(response)
            if not usage.measured:
                # LLMResult keeps usage on the generated message when the
                # provider does not fill llm_output.
                for batch in getattr(response, "generations", None) or []:
                    for generation in batch or []:
                        message = getattr(generation, "message", None)
                        if message is not None:
                            usage = extract_usage(message)
                            if usage.measured:
                                break
                    if usage.measured:
                        break
            usage.cut_off += _cut_off_replies(response)
            if booked is not None:
                tokens, model = booked
                limiter = _shared_limiter(model)
                if limiter is not None:
                    limiter.settle(tokens, usage.total_tokens or tokens)
            if meter is not None:
                meter.record(usage, identity=extract_identity(response))

        def on_llm_error(self, error: BaseException, **kwargs: Any) -> None:
            _count_llm_call("error")
            self._booked.pop(kwargs.get("run_id"), None)
            _honour_retry_after(error, self._model_of.pop(kwargs.get("run_id"), None))

    return _UsageCallbackHandler()


def _invoked_model(kwargs: Dict[str, Any]) -> Optional[str]:
    """The model a LangChain call asked for, from its callback arguments."""
    params = kwargs.get("invocation_params") or {}
    for key in ("model", "model_name", "deployment_name", "model_id"):
        value = params.get(key)
        if isinstance(value, str) and value:
            return value
    value = (kwargs.get("metadata") or {}).get("ls_model_name")
    return value if isinstance(value, str) and value else None


def _shared_limiter(model: Optional[str] = None) -> Any:
    """The limiter of ``model`` when it paces anything, else None. Never raises."""
    try:
        from lasagna.core.rate_limiter import get_llm_limiter

        limiter = get_llm_limiter(model)
    except Exception as exc:  # noqa: BLE001 - pacing must never break a call
        logger.debug(f"LLM limiter unavailable: {exc}")
        return None
    return limiter if limiter.enabled else None


def _honour_retry_after(error: BaseException, model: Optional[str] = None) -> None:
    """Hold every caller of ``model`` back for the Retry-After a failed call carried."""
    try:
        from lasagna.core.rate_limiter import get_llm_limiter, retry_after_seconds

        wait = retry_after_seconds(error)
        if wait:
            get_llm_limiter(model).pause_for(wait)
    except Exception as exc:  # noqa: BLE001 - see _shared_limiter
        logger.debug(f"Could not read a Retry-After: {exc}")


#: How each provider says a reply stopped at its output-token limit, lowercased,
#: as the chat route reads it (``_finish_reason`` in ``api/rest/routes/chat.py``).
_AT_LIMIT = frozenset({"length", "max_tokens"})


def _cut_off_replies(response: Any) -> int:
    """How many generations of an ``LLMResult`` came back empty at their output-token limit."""
    count = 0
    for batch in getattr(response, "generations", None) or []:
        for generation in batch or []:
            info = dict(getattr(generation, "generation_info", None) or {})
            message = getattr(generation, "message", None)
            info.update(getattr(message, "response_metadata", None) or {})
            reasons = (info.get(k) for k in ("finish_reason", "done_reason", "stop_reason"))
            ended_at_limit = any(str(r).lower() in _AT_LIMIT for r in reasons if r)
            if ended_at_limit and not (getattr(generation, "text", "") or "").strip():
                count += 1
    return count


def _count_llm_call(outcome: str) -> None:
    """``lasagna_llm_calls_total{outcome}`` on a server's /metrics; a no-op otherwise."""
    from lasagna.utils.monitoring import METRICS

    METRICS.counter("lasagna_llm_calls", 1, tags={"outcome": outcome})


def attach_usage_meter(model: Any) -> Any:
    """Add usage counting to a chat model, in place, and return it.

    Called from the one provider that constructs every chat model in the
    package. Failure is non-fatal: a model that cannot carry callbacks is worth
    less accounting, not a crash at construction time.
    """
    try:
        existing = list(getattr(model, "callbacks", None) or [])
        if any(type(h).__name__ == "_UsageCallbackHandler" for h in existing):
            return model
        model.callbacks = existing + [usage_callback_handler()]
    except Exception as exc:  # noqa: BLE001 - see docstring
        logger.debug(f"Could not attach the usage meter to {type(model).__name__}: {exc}")
    return model


# ---------------------------------------------------------------------------
# OpenAI SDK (RAGAS builds its judge on a raw client, not on LangChain)
# ---------------------------------------------------------------------------


#: Marks a client whose completions are already counted, so instrumenting the
#: same client twice does not double every judge call.
_COUNTED_MARKER = "_lasagna_usage_counted"


def instrument_openai_client(client: Any, scope: str = EVAL) -> Any:
    """Count an OpenAI client's completions, and return *that same client*.

    RAGAS builds its judge with ``llm_factory(model, client=OpenAI(...))``, so
    the judge never passes through the LangChain provider and its tokens — the
    entire cost of *measuring* — went uncounted.

    **The client is patched in place rather than wrapped**, and that is the
    whole design. The first version of this returned a transparent proxy object
    with ``__getattr__`` delegation, which reads as the safer choice and was
    not: RAGAS hands the client to ``instructor.from_openai``, which dispatches
    on ``isinstance(client, OpenAI)``. A proxy is not an ``OpenAI``, so the
    dispatch fell through and returned ``None``, ``InstructorLLM.client`` became
    ``None``, and every judge call died with ``AttributeError: 'NoneType' object
    has no attribute 'chat'`` before reaching the network — inside an
    ``except Exception`` that logged and moved on, so every RAGAS metric
    silently vanished from the results. Instrumentation that disables the thing
    it measures is worse than no instrumentation.

    Patching the bound method keeps the object a real ``OpenAI``, so every
    ``isinstance`` check downstream still passes.

    Returns the client untouched if it does not look like one, or if patching
    fails: an uncounted judge is a missing number, a broken judge is a missing
    evaluation.
    """
    try:
        completions = client.chat.completions
    except Exception as exc:  # noqa: BLE001 - see docstring: never break the judge
        # Deliberately broad. Narrowing this to AttributeError let any other
        # error from a client's `chat` property escape and take the judge down,
        # which contradicts the promise above -- a missing number must never
        # become a missing evaluation.
        logger.debug(f"Could not reach chat.completions to instrument it: {exc}")
        return client

    # `getattr(..., default)` is truthy on any object with a permissive
    # `__getattr__` (a MagicMock, most hand-rolled fakes), which would skip
    # instrumentation silently and report zero tokens -- indistinguishable from
    # "no calls were made". Check the instance dictionary instead.
    if _COUNTED_MARKER in getattr(completions, "__dict__", {}):
        return client

    def _wrap(method_name: str) -> None:
        original = getattr(completions, method_name, None)
        if original is None:
            return

        @functools.wraps(original)
        def counted(*args: Any, **kwargs: Any) -> Any:
            # Paced with every other model call in the process, and a
            # Retry-After it gets holds the others back too.
            model = kwargs.get("model")
            model = model if isinstance(model, str) and model else None
            limiter = _shared_limiter(model)
            booked = 0
            if limiter is not None:
                from lasagna.core.rate_limiter import estimate_tokens

                booked = estimate_tokens(kwargs.get("messages"))
                limiter.acquire(booked)
            try:
                response = original(*args, **kwargs)
            except Exception as exc:
                _honour_retry_after(exc, model)
                raise
            usage = record_usage(response, scope)
            if limiter is not None:
                limiter.settle(booked, usage.total_tokens or booked)
            return response

        setattr(completions, method_name, counted)

    try:
        # `parse` is the structured-output path; instructor may use either.
        for name in ("create", "parse"):
            _wrap(name)
        setattr(completions, _COUNTED_MARKER, True)
    except Exception as exc:  # noqa: BLE001 - see docstring
        logger.debug(f"Could not instrument the judge client: {exc}")

    return client
