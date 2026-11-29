"""Adaptive rate limiter with priority-based throttling.

Implements a token-bucket per tenant that adjusts refill rate based on
system load, ensuring fair resource distribution under heavy traffic while
maximizing throughput when the system is idle.

Dual-mode:
    - **Disabled** (default, single-user): All requests pass through.
    - **Enabled** (production): Token bucket + load-aware throttling.

Priority tiers allow critical internal operations (health checks, admin)
to bypass throttling while background/low-priority tenants are throttled
first during overload.

Usage::

    from lasagna.core.rate_limiter import get_rate_limiter

    rl = get_rate_limiter()
    allowed, retry_after = rl.try_acquire("session_abc", "/api/v1/search")
    if not allowed:
        return 429, {"Retry-After": retry_after}
"""

from __future__ import annotations

import enum
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from loguru import logger


# ---------------------------------------------------------------------------
# Priority tiers
# ---------------------------------------------------------------------------


class RateTier(enum.Enum):
    """Tenant priority tier — determines throttling order."""

    CRITICAL = "critical"  # Never throttled (admin, health probes)
    HIGH = "high"  # Throttled last
    NORMAL = "normal"  # Default tier
    LOW = "low"  # Throttled first


_TIER_MULTIPLIERS: Dict[RateTier, float] = {
    RateTier.CRITICAL: 999.0,
    RateTier.HIGH: 1.5,
    RateTier.NORMAL: 1.0,
    RateTier.LOW: 0.5,
}


# ---------------------------------------------------------------------------
# Token bucket
# ---------------------------------------------------------------------------


@dataclass
class _TokenBucket:
    """Per-tenant token bucket with fractional tokens."""

    capacity: float
    tokens: float = 0.0
    last_refill: float = field(default_factory=time.monotonic)

    def refill(self, rate: float, now: float) -> None:
        """Add tokens based on elapsed time and current rate."""
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * rate)
        self.last_refill = now

    def try_consume(self, cost: float = 1.0) -> bool:
        """Try to consume *cost* tokens.  Returns True on success."""
        if self.tokens >= cost:
            self.tokens -= cost
            return True
        return False


# ---------------------------------------------------------------------------
# Load estimator
# ---------------------------------------------------------------------------


class _LoadEstimator:
    """Lightweight system load estimator.

    Uses a simple exponential moving average of request latency to
    estimate system load without depending on OS-level metrics (which
    vary across platforms and container runtimes).
    """

    def __init__(self, overload_threshold: float = 0.8, idle_threshold: float = 0.3) -> None:
        self._overload_threshold = overload_threshold
        self._idle_threshold = idle_threshold
        # EMA of normalised latency (0.0 = fast, 1.0 = at target ceiling)
        self._ema: float = 0.0
        self._alpha: float = 0.1  # EMA smoothing factor
        self._target_latency_ms: float = 500.0  # Latency ceiling for "fully loaded"
        self._lock = threading.Lock()

    @property
    def load_score(self) -> float:
        """Current load estimate in [0.0, 1.0]."""
        return min(1.0, max(0.0, self._ema))

    @property
    def is_overloaded(self) -> bool:
        return self.load_score >= self._overload_threshold

    @property
    def is_idle(self) -> bool:
        return self.load_score <= self._idle_threshold

    def record_latency(self, latency_ms: float) -> None:
        """Feed a request latency sample into the estimator."""
        normalised = min(1.0, latency_ms / self._target_latency_ms)
        with self._lock:
            self._ema = self._alpha * normalised + (1.0 - self._alpha) * self._ema


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------


@dataclass
class RateLimiterConfig:
    """Rate limiter settings."""

    enabled: bool = False
    strategy: str = "adaptive"  # "adaptive" or "fixed"
    requests_per_minute: float = 60.0  # Base rate per tenant
    burst_capacity: float = 10.0  # Max burst tokens
    burst_multiplier: float = 2.0  # Capacity multiplier when idle
    overload_threshold: float = 0.8
    idle_threshold: float = 0.3


class RateLimiter:
    """Adaptive rate limiter with per-tenant token buckets.

    Thread-safe.

    In **fixed** mode, every tenant gets ``requests_per_minute / 60`` tokens
    per second, regardless of system load.

    In **adaptive** mode:
      - When the system is idle (load < idle_threshold), tenants get up to
        ``burst_multiplier`` times their base rate.
      - When the system is overloaded (load > overload_threshold), tenants
        are throttled to ``0.5×`` their base rate (tier-adjusted).
      - Priority tiers further scale the effective rate.
    """

    _MAX_BUCKETS: int = 50_000  # Eviction threshold for in-memory buckets

    def __init__(self, config: Optional[RateLimiterConfig] = None) -> None:
        self._config = config or RateLimiterConfig()
        self._buckets: Dict[str, _TokenBucket] = {}
        self._tenant_tiers: Dict[str, RateTier] = {}
        self._load_estimator = _LoadEstimator(
            overload_threshold=self._config.overload_threshold,
            idle_threshold=self._config.idle_threshold,
        )
        self._lock = threading.Lock()

    @property
    def is_enabled(self) -> bool:
        return self._config.enabled

    @property
    def load_estimator(self) -> _LoadEstimator:
        return self._load_estimator

    # -----------------------------------------------------------------------
    # Tenant tier management
    # -----------------------------------------------------------------------

    def set_tenant_tier(self, session_id: str, tier: RateTier) -> None:
        """Override priority tier for a specific tenant."""
        with self._lock:
            self._tenant_tiers[session_id] = tier

    def get_tenant_tier(self, session_id: str) -> RateTier:
        """Get the priority tier for a tenant (default: NORMAL)."""
        return self._tenant_tiers.get(session_id, RateTier.NORMAL)

    # -----------------------------------------------------------------------
    # Core rate limiting
    # -----------------------------------------------------------------------

    def try_acquire(
        self,
        session_id: str,
        path: str = "",
    ) -> Tuple[bool, Optional[float]]:
        """Try to acquire a token for the given tenant.

        Args:
            session_id: Tenant identifier.
            path: Request path (for logging/metrics).

        Returns:
            (allowed, retry_after_seconds).
            If allowed is True, retry_after is None.
            If allowed is False, retry_after is the estimated seconds
            until a token becomes available.
        """
        if not self._config.enabled:
            return True, None

        tier = self.get_tenant_tier(session_id)

        # CRITICAL tier is never throttled
        if tier == RateTier.CRITICAL:
            return True, None

        now = time.monotonic()

        # Compute effective rate and refill+consume atomically under a single
        # lock acquisition so the load-score snapshot used for the rate cannot
        # change between rate computation and token consumption.
        with self._lock:
            effective_rate = self._effective_rate(tier)
            bucket = self._get_or_create_bucket_locked(session_id)
            bucket.refill(effective_rate, now)
            if bucket.try_consume(1.0):
                return True, None

        # Estimate retry time: tokens needed / refill rate
        retry_after = max(0.1, 1.0 / effective_rate) if effective_rate > 0 else 1.0
        logger.debug(
            f"Rate limited session={session_id[:12]}... path={path} "
            f"tier={tier.value} load={self._load_estimator.load_score:.2f} "
            f"retry_after={retry_after:.1f}s"
        )
        return False, retry_after

    def record_request_latency(self, latency_ms: float) -> None:
        """Feed a request latency sample for load estimation."""
        self._load_estimator.record_latency(latency_ms)

    # -----------------------------------------------------------------------
    # Internals
    # -----------------------------------------------------------------------

    def _get_or_create_bucket_locked(self, session_id: str) -> _TokenBucket:
        """Get or create a token bucket for *session_id*.

        Must be called while ``self._lock`` is held.  Evicts the oldest
        bucket when the in-memory store exceeds ``_MAX_BUCKETS`` to
        prevent unbounded memory growth from ephemeral sessions.
        """
        if session_id not in self._buckets:
            # Evict oldest bucket when limit is reached
            if len(self._buckets) >= self._MAX_BUCKETS:
                oldest = next(iter(self._buckets))
                del self._buckets[oldest]
            capacity = self._config.burst_capacity
            self._buckets[session_id] = _TokenBucket(
                capacity=capacity,
                tokens=capacity,  # Start full
            )
        return self._buckets[session_id]

    def _effective_rate(self, tier: RateTier) -> float:
        """Compute effective token refill rate (tokens/second)."""
        base_rate = self._config.requests_per_minute / 60.0
        tier_multiplier = _TIER_MULTIPLIERS.get(tier, 1.0)

        if self._config.strategy == "fixed":
            return base_rate * tier_multiplier

        # Adaptive: adjust based on load
        load = self._load_estimator.load_score

        if self._load_estimator.is_idle:
            # Idle system: allow bursting
            load_factor = self._config.burst_multiplier
        elif self._load_estimator.is_overloaded:
            # Overloaded: throttle
            load_factor = 0.5
        else:
            # Linear interpolation between idle and overload thresholds
            idle = self._config.idle_threshold
            overload = self._config.overload_threshold
            t = (load - idle) / (overload - idle) if overload > idle else 0.5
            load_factor = self._config.burst_multiplier * (1 - t) + 0.5 * t

        return base_rate * tier_multiplier * load_factor


# ---------------------------------------------------------------------------
# Redis-backed Rate Limiter
# ---------------------------------------------------------------------------


class RedisRateLimiter(RateLimiter):
    """Rate limiter using Redis for cross-worker token bucket state.

    Stores token bucket state (tokens + last_refill timestamp) in Redis
    using a Lua script for atomic refill + consume.  The ``_LoadEstimator``
    stays in-memory per worker since each worker has its own latency view.

    Falls back to in-memory buckets if Redis is unavailable.
    """

    # Lua script for atomic token bucket refill + consume
    _LUA_TOKEN_BUCKET = """
    local tokens_key = KEYS[1]
    local ts_key = KEYS[2]
    local capacity = tonumber(ARGV[1])
    local rate = tonumber(ARGV[2])
    local now = tonumber(ARGV[3])
    local cost = tonumber(ARGV[4])
    local ttl = tonumber(ARGV[5])

    -- Read current state
    local tokens = tonumber(redis.call('GET', tokens_key) or capacity)
    local last_refill = tonumber(redis.call('GET', ts_key) or now)

    -- Refill based on elapsed time
    local elapsed = now - last_refill
    tokens = math.min(capacity, tokens + elapsed * rate)

    -- Try consume
    if tokens >= cost then
        tokens = tokens - cost
        redis.call('SET', tokens_key, tostring(tokens))
        redis.call('SET', ts_key, tostring(now))
        redis.call('EXPIRE', tokens_key, ttl)
        redis.call('EXPIRE', ts_key, ttl)
        return 1
    else
        -- Update refill timestamp even on failure
        redis.call('SET', tokens_key, tostring(tokens))
        redis.call('SET', ts_key, tostring(now))
        redis.call('EXPIRE', tokens_key, ttl)
        redis.call('EXPIRE', ts_key, ttl)
        return 0
    end
    """

    def __init__(
        self,
        config: Optional[RateLimiterConfig] = None,
        redis_url: str = "redis://localhost:6379",
    ) -> None:
        super().__init__(config=config)
        self._redis = None
        self._lua_bucket = None
        try:
            import redis

            self._redis = redis.Redis.from_url(redis_url, decode_responses=True)
            self._redis.ping()
            self._lua_bucket = self._redis.register_script(self._LUA_TOKEN_BUCKET)
            from lasagna.core.provenance import redact_url

            logger.info(f"RedisRateLimiter connected: {redact_url(redis_url)}")
        except Exception as exc:
            logger.warning(f"RedisRateLimiter Redis connect failed, using in-memory: {exc}")
            self._redis = None

    def try_acquire(
        self,
        session_id: str,
        path: str = "",
    ) -> Tuple[bool, Optional[float]]:
        if not self._config.enabled:
            return True, None

        tier = self.get_tenant_tier(session_id)
        if tier == RateTier.CRITICAL:
            return True, None

        if self._redis is None or self._lua_bucket is None:
            return super().try_acquire(session_id, path)

        try:
            # Use wall clock (not monotonic) because this timestamp is shared
            # across workers via Redis.  time.monotonic() is process-local.
            now = time.time()
            effective_rate = self._effective_rate(tier)
            capacity = self._config.burst_capacity

            tokens_key = f"rag:rl:{session_id}:tokens"
            ts_key = f"rag:rl:{session_id}:ts"
            ttl = 300  # 5 minute TTL for inactive buckets

            result = self._lua_bucket(
                keys=[tokens_key, ts_key],
                args=[capacity, effective_rate, now, 1.0, ttl],
            )

            if result == 1:
                return True, None

            retry_after = max(0.1, 1.0 / effective_rate) if effective_rate > 0 else 1.0
            logger.debug(
                f"Rate limited session={session_id[:12]}... path={path} "
                f"tier={tier.value} load={self._load_estimator.load_score:.2f} "
                f"retry_after={retry_after:.1f}s (Redis)"
            )
            return False, retry_after

        except Exception as exc:
            logger.warning(f"Redis rate limit failed, using in-memory: {exc}")
            return super().try_acquire(session_id, path)


# ---------------------------------------------------------------------------
# Singleton
# ---------------------------------------------------------------------------

_instance: Optional[RateLimiter] = None
_instance_lock = threading.Lock()


def get_rate_limiter() -> RateLimiter:
    """Return the global RateLimiter singleton.

    Uses ``RedisRateLimiter`` when ``RAG_CACHE_BACKEND=redis``.
    """
    global _instance
    if _instance is None:
        with _instance_lock:
            if _instance is None:
                from lasagna.core.config import rag_config

                cfg = RateLimiterConfig(
                    enabled=getattr(rag_config, "rate_limiting_enabled", False),
                    strategy=getattr(rag_config, "rate_limiting_strategy", "adaptive"),
                    requests_per_minute=getattr(rag_config, "rate_limiting_rpm", 60.0),
                    burst_capacity=getattr(rag_config, "rate_limiting_burst", 10.0),
                    burst_multiplier=getattr(rag_config, "rate_limiting_burst_multiplier", 2.0),
                    overload_threshold=getattr(rag_config, "rate_limiting_overload_threshold", 0.8),
                    idle_threshold=getattr(rag_config, "rate_limiting_idle_threshold", 0.3),
                )
                cache_backend = getattr(rag_config, "cache_backend", "memory")
                if cache_backend == "redis" and cfg.enabled:
                    redis_url = getattr(rag_config, "redis_url", "redis://localhost:6379")
                    _instance = RedisRateLimiter(config=cfg, redis_url=redis_url)
                else:
                    _instance = RateLimiter(config=cfg)
                logger.debug(
                    f"RateLimiter initialised: enabled={cfg.enabled}, "
                    f"strategy={cfg.strategy}, type={type(_instance).__name__}"
                )
    return _instance


def configure_rate_limiter(config: Optional[RateLimiterConfig] = None) -> None:
    """Reconfigure the global RateLimiter, honouring the cache backend.

    This unconditionally constructed the in-memory `RateLimiter`, and
    `RAGBackend._do_init` calls it on every startup -- so it overwrote whatever
    `get_rate_limiter()` would have selected and `RedisRateLimiter` was
    unreachable in the served app. The shipped k8s manifests set
    `RAG_CACHE_BACKEND: redis` and run two replicas behind an HPA, so each
    replica enforced its own private bucket: the effective limit was N times the
    configured one, and ~250 lines of Lua token-bucket never executed.
    """
    global _instance

    use_redis = False
    redis_url = "redis://localhost:6379"
    try:
        from lasagna.core.config import rag_config

        use_redis = getattr(rag_config, "cache_backend", "memory") == "redis"
        redis_url = getattr(rag_config, "redis_url", redis_url)
    except Exception as exc:  # noqa: BLE001 - config must not break startup
        logger.debug(f"Could not read cache backend for the rate limiter: {exc}")

    with _instance_lock:
        if use_redis and config is not None and config.enabled:
            _instance = RedisRateLimiter(config=config, redis_url=redis_url)
            logger.info("RateLimiter using Redis (shared across replicas)")
        else:
            _instance = RateLimiter(config=config)
    if config:
        logger.info(f"RateLimiter configured: enabled={config.enabled}, strategy={config.strategy}")


# ---------------------------------------------------------------------------
# Outbound LLM calls: one shared limiter for every model call a process makes
# ---------------------------------------------------------------------------
#
# The limiter above guards the server's own endpoints. This one paces the
# calls the process makes *to* a model endpoint: the generator, the pipeline's
# LLM stages and the judge share one requests-per-minute bucket and one
# tokens-per-minute bucket, so a sweep that runs several tasks at once stays
# under the endpoint's quota instead of each task hitting it alone.
#
# It replaces two fixed waits in the evaluation harness: a pause of ten
# seconds after every agentic query and retries spaced 5, 15, 30 and 60
# seconds apart. Every wait here is computed: from the buckets' state, from a
# Retry-After the endpoint sent, or from a jittered exponential backoff.


def _now() -> float:
    return time.monotonic()


#: HTTP statuses worth retrying: rate limited, timed out, conflict, server error.
_RETRYABLE_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504})

#: Phrases that mark a request the endpoint will refuse again however often it
#: is sent: a content filter, a malformed request, a missing model.
_NOT_RETRYABLE_TEXT = ("content_filter", "contentpolicy", "content policy", "needs an llm")


def _status_of(exc: BaseException) -> Optional[int]:
    """The HTTP status an exception carries (OpenAI, httpx, LiteLLM shapes), if any."""
    for holder in (exc, getattr(exc, "response", None)):
        for attr in ("status_code", "status", "http_status"):
            value = getattr(holder, attr, None)
            if isinstance(value, int):
                return value
    return None


#: What a provider's content filter names in a refusal: Azure OpenAI's
#: ``content_filter`` code and "content management policy" text, LiteLLM's
#: ``ContentPolicyViolationError``, Azure's ``ResponsibleAIPolicyViolation``.
CONTENT_FILTER_MARKERS = (
    "content_filter",
    "contentpolicyviolation",
    "content_policy_violation",
    "content management policy",
    "responsibleaipolicyviolation",
)


class ContentFilterRefusal(RuntimeError):
    """The provider's content filter refused a request, or filtered its reply.

    A deterministic property of the model and the input: recorded as data,
    never retried, never a crash of the task that met it.
    """


def _refusal_texts(exc: BaseException) -> List[str]:
    texts = [str(exc), type(exc).__name__]
    for attr in ("body", "message", "code", "type"):
        value = getattr(exc, attr, None)
        if value:
            texts.append(str(value))
    response = getattr(exc, "response", None)
    if response is not None:
        try:
            texts.append(str(response.text))
        except Exception:  # noqa: BLE001 - an unread streaming body
            pass
    return texts


def is_content_filter_refusal(exc: BaseException) -> bool:
    """Whether ``exc`` (or an exception it was raised from) is a content-filter refusal.

    True for :class:`ContentFilterRefusal` (a completion that came back with
    ``finish_reason`` ``content_filter``), and for an HTTP 400 (or an error
    that names no status) whose message or body names a content filter or
    content policy. Never retried by any layer (:func:`is_retryable`).
    """
    seen = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ContentFilterRefusal):
            return True
        status = _status_of(current)
        if status in (None, 400):
            text = " ".join(_refusal_texts(current)).lower().replace(" ", "")
            if any(m.replace(" ", "") in text for m in CONTENT_FILTER_MARKERS):
                return True
        current = current.__cause__ or current.__context__
    return False


def raise_if_filtered(response: Any) -> Any:
    """``response``, unless it is a completion the content filter cut (``finish_reason``
    ``content_filter``): then :class:`ContentFilterRefusal`."""
    reasons = []
    meta = getattr(response, "response_metadata", None)
    if isinstance(meta, dict):
        reasons.append(meta.get("finish_reason"))
    for choice in getattr(response, "choices", None) or []:
        reasons.append(getattr(choice, "finish_reason", None))
    if "content_filter" in reasons:
        raise ContentFilterRefusal(
            "the reply was filtered by the provider's content filter (finish_reason content_filter)"
        )
    return response


def retry_after_seconds(exc: BaseException) -> Optional[float]:
    """The wait an endpoint asked for in a failed call, in seconds, if it named one.

    Reads ``retry-after-ms`` and ``retry-after`` (seconds or an HTTP date) from
    the response headers, a ``retry_after`` attribute, then "retry after N
    seconds" in the message.
    """
    import re

    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None) or getattr(exc, "headers", None) or {}
    try:
        lowered = {str(k).lower(): v for k, v in dict(headers).items()}
    except Exception:  # noqa: BLE001 - a header object of an unknown shape
        lowered = {}
    raw_ms = lowered.get("retry-after-ms")
    if raw_ms is not None:
        try:
            return max(0.0, float(raw_ms) / 1000.0)
        except (TypeError, ValueError):
            pass
    raw = lowered.get("retry-after", getattr(exc, "retry_after", None))
    if raw is not None:
        try:
            return max(0.0, float(raw))
        except (TypeError, ValueError):
            from email.utils import parsedate_to_datetime

            try:
                when = parsedate_to_datetime(str(raw))
                return max(0.0, when.timestamp() - time.time())
            except (TypeError, ValueError):
                pass
    match = re.search(
        r"(?:retry|try again) (?:after|in) (\d+(?:\.\d+)?)\s*(ms|milliseconds?|s|sec|seconds?)?",
        str(exc),
        re.IGNORECASE,
    )
    if match:
        value = float(match.group(1))
        return value / 1000.0 if (match.group(2) or "").lower().startswith("m") else value
    return None


def is_retryable(exc: BaseException) -> bool:
    """Whether sending the same request again could succeed.

    Not for a content filter, a missing model or a client error (4xx other
    than 408, 409, 425 and 429); yes for rate limits, timeouts, connection
    errors and server errors, and for an error that names no status.
    """
    if is_content_filter_refusal(exc):
        return False
    text = str(exc).lower()
    if any(phrase in text for phrase in _NOT_RETRYABLE_TEXT):
        return False
    status = _status_of(exc)
    if status is not None:
        return status in _RETRYABLE_STATUS
    if isinstance(exc, (ValueError, TypeError, KeyError, AttributeError)):
        return False
    return True


class LLMCallLimiter:
    """A token bucket for requests and one for tokens, shared by every caller.

    ``reserve`` books a call and returns how long the caller must wait before
    sending it. A caller that finds a bucket empty borrows against it, so the
    next caller waits longer: concurrent callers are spaced evenly at the
    configured rate rather than retrying in a burst. ``pause_for`` holds every
    caller back when an endpoint answers with a Retry-After. A rate of zero
    turns that bucket off; with both off the limiter never waits for capacity,
    though ``call`` and ``acall`` still retry with backoff.

    Thread-safe. ``clock``, ``sleep``, ``asleep`` and ``rng`` are injectable so
    the spacing can be tested without waiting.
    """

    def __init__(
        self,
        requests_per_minute: float = 0.0,
        tokens_per_minute: float = 0.0,
        *,
        max_retries: int = 5,
        backoff_base_s: float = 1.0,
        backoff_max_s: float = 60.0,
        clock: Any = None,
        sleep: Any = None,
        asleep: Any = None,
        rng: Any = None,
    ) -> None:
        import random

        self.requests_per_minute = float(requests_per_minute or 0.0)
        self.tokens_per_minute = float(tokens_per_minute or 0.0)
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_s = float(backoff_base_s)
        self.backoff_max_s = float(backoff_max_s)
        self._clock = clock or _now
        self._sleep = sleep or time.sleep
        self._asleep = asleep
        self._rng = rng or random.random
        self._lock = threading.Lock()
        start = self._clock()
        # Burst of one second's worth, at least one call: a full bucket lets the
        # first calls through at once, then the rate holds.
        self._req_capacity = max(1.0, self.requests_per_minute / 60.0)
        self._tok_capacity = max(1.0, self.tokens_per_minute / 60.0)
        self._req = self._req_capacity
        self._tok = self._tok_capacity
        self._last = start
        self._blocked_until = start
        #: What happened, for the run record.
        self.stats: Dict[str, float] = {
            "calls": 0,
            "waited_s": 0.0,
            "retries": 0,
            "retry_after_pauses": 0,
        }

    # -- buckets --------------------------------------------------------------

    @property
    def enabled(self) -> bool:
        return self.requests_per_minute > 0 or self.tokens_per_minute > 0

    def _refill(self, now: float) -> None:
        elapsed = max(0.0, now - self._last)
        self._last = now
        if self.requests_per_minute > 0:
            self._req = min(self._req_capacity, self._req + elapsed * self.requests_per_minute / 60)
        if self.tokens_per_minute > 0:
            self._tok = min(self._tok_capacity, self._tok + elapsed * self.tokens_per_minute / 60)

    def reserve(self, tokens: float = 0.0) -> float:
        """Book one call of about ``tokens`` tokens; return the seconds to wait before it."""
        with self._lock:
            now = self._clock()
            self._refill(now)
            wait = max(0.0, self._blocked_until - now)
            if self.requests_per_minute > 0:
                self._req -= 1.0
                if self._req < 0:
                    wait = max(wait, -self._req / (self.requests_per_minute / 60.0))
            if self.tokens_per_minute > 0 and tokens > 0:
                # A call larger than the bucket waits for the bucket to refill
                # completely, not forever.
                self._tok -= min(float(tokens), self._tok_capacity)
                if self._tok < 0:
                    wait = max(wait, -self._tok / (self.tokens_per_minute / 60.0))
            self.stats["calls"] += 1
            self.stats["waited_s"] += wait
            return wait

    def settle(self, estimated: float, actual: float) -> None:
        """Charge the tokens bucket the difference between a call's estimate and its usage."""
        if self.tokens_per_minute <= 0:
            return
        with self._lock:
            self._refill(self._clock())
            self._tok = min(self._tok_capacity, self._tok - (float(actual) - float(estimated)))

    def pause_for(self, seconds: float) -> None:
        """Hold every caller back for ``seconds`` (an endpoint's Retry-After)."""
        if not seconds or seconds <= 0:
            return
        with self._lock:
            self._blocked_until = max(self._blocked_until, self._clock() + float(seconds))
            self.stats["retry_after_pauses"] += 1

    def acquire(self, tokens: float = 0.0) -> float:
        """Wait (blocking) until a call may be sent; return the seconds waited."""
        wait = self.reserve(tokens)
        if wait > 0:
            self._sleep(wait)
        return wait

    async def aacquire(self, tokens: float = 0.0) -> float:
        """Wait (without blocking the loop) until a call may be sent."""
        import asyncio

        wait = self.reserve(tokens)
        if wait > 0:
            await (self._asleep or asyncio.sleep)(wait)
        return wait

    # -- retries --------------------------------------------------------------

    def backoff_s(self, attempt: int) -> float:
        """Jittered exponential backoff for retry ``attempt`` (0-based): half fixed, half random."""
        ceiling = min(self.backoff_max_s, self.backoff_base_s * (2.0**attempt))
        return ceiling / 2.0 + self._rng() * ceiling / 2.0

    def _retry_delay(self, exc: BaseException, attempt: int) -> float:
        hinted = retry_after_seconds(exc)
        if hinted is not None:
            self.pause_for(hinted)
        with self._lock:
            self.stats["retries"] += 1
        return max(hinted or 0.0, self.backoff_s(attempt))

    def call(self, fn: Any, *args: Any, tokens: float = 0.0, **kwargs: Any) -> Any:
        """``fn(*args, **kwargs)`` paced by the buckets, retried on a retryable failure."""
        for attempt in range(self.max_retries + 1):
            self.acquire(tokens)
            try:
                return fn(*args, **kwargs)
            except Exception as exc:
                if attempt >= self.max_retries or not is_retryable(exc):
                    raise
                delay = self._retry_delay(exc, attempt)
                logger.warning(
                    f"LLM call failed ({type(exc).__name__}: {exc}); retry {attempt + 1}/"
                    f"{self.max_retries} in {delay:.1f}s"
                )
                self._sleep(delay)
        raise RuntimeError("unreachable")  # pragma: no cover

    async def acall(self, afn: Any, *, tokens: float = 0.0, acquire: bool = True) -> Any:
        """``await afn()`` paced and retried as :meth:`call`.

        ``acquire=False`` when the call is paced elsewhere (a LangChain model
        whose callback books it, an instrumented client), so it is not booked twice.
        """
        import asyncio

        for attempt in range(self.max_retries + 1):
            if acquire:
                await self.aacquire(tokens)
            try:
                return await afn()
            except Exception as exc:
                if attempt >= self.max_retries or not is_retryable(exc):
                    raise
                delay = self._retry_delay(exc, attempt)
                logger.warning(
                    f"LLM call failed ({type(exc).__name__}: {exc}); retry {attempt + 1}/"
                    f"{self.max_retries} in {delay:.1f}s"
                )
                await (self._asleep or asyncio.sleep)(delay)
        raise RuntimeError("unreachable")  # pragma: no cover


def estimate_tokens(payload: Any) -> int:
    """About four characters a token, over the text in a prompt or message list."""
    if payload is None:
        return 0
    if isinstance(payload, str):
        return len(payload) // 4 + 1
    if isinstance(payload, dict):
        return estimate_tokens(payload.get("content"))
    if isinstance(payload, (list, tuple)):
        return sum(estimate_tokens(p) for p in payload)
    content = getattr(payload, "content", None)
    if content is not None:
        return estimate_tokens(content)
    return len(str(payload)) // 4 + 1


_llm_limiter: Optional[LLMCallLimiter] = None
#: True when a caller installed the limiter (tests, an embedding program): it
#: then paces every model, instead of each model having its own.
_llm_limiter_injected = False
_model_limiters: Dict[str, LLMCallLimiter] = {}
_llm_limiter_lock = threading.Lock()


def _limiter_from_settings(model: Optional[str]) -> LLMCallLimiter:
    from lasagna.core.config import eval_recording_settings

    s = eval_recording_settings()
    limits = s.limits_for(model)
    return LLMCallLimiter(
        limits["rpm"],
        limits["tpm"],
        max_retries=s.llm_max_retries,
        backoff_base_s=s.llm_backoff_base_s,
        backoff_max_s=s.llm_backoff_max_s,
    )


def get_llm_limiter(model: Optional[str] = None) -> LLMCallLimiter:
    """The limiter that paces calls to ``model``, built from ``RAG_EVAL_LLM_*`` on first use.

    Each model has its own requests and tokens buckets (``RAG_EVAL_LLM_LIMITS``
    names a model's own rates; the others take ``RAG_EVAL_LLM_RPM`` and
    ``RAG_EVAL_LLM_TPM``). ``model=None`` is the limiter of calls whose model
    is not known, and of the harness's own retries.
    """
    global _llm_limiter
    with _llm_limiter_lock:
        if _llm_limiter is None:
            _llm_limiter = _limiter_from_settings(None)
        if model is None or _llm_limiter_injected:
            return _llm_limiter
        limiter = _model_limiters.get(model)
        if limiter is None:
            limiter = _model_limiters[model] = _limiter_from_settings(model)
        return limiter


def configure_llm_limiter(limiter: Optional[LLMCallLimiter] = None) -> None:
    """Install one limiter for every model (None: rebuild them from the settings on next use).

    Also resets the in-flight gates, which are rebuilt from the settings.
    """
    global _llm_limiter, _llm_limiter_injected
    with _llm_limiter_lock:
        _llm_limiter = limiter
        _llm_limiter_injected = limiter is not None
        _model_limiters.clear()
    with _gates_lock:
        _gates.clear()


# ---------------------------------------------------------------------------
# Calls in flight, per model
# ---------------------------------------------------------------------------
#
# An endpoint has a throughput ceiling that more parallel calls do not raise:
# past it they only queue, until they time out, and a proxy that queues
# returns no 429 to back off from. So each model's calls in flight are capped
# (``max_inflight`` in ``RAG_EVAL_LLM_LIMITS``, else ``RAG_EVAL_LLM_MAX_INFLIGHT``),
# at the HTTP transport every OpenAI-compatible client of the process sends
# through (``lasagna.core.llm_transport``), so each attempt, retries included,
# holds a slot while it is on the wire.


class InflightGate:
    """At most ``cap`` calls to one model in flight (0: no cap), and what they met.

    Thread-safe; :meth:`aenter` waits without blocking the event loop or a
    worker thread, so it works in any loop of any thread.
    """

    def __init__(self, model: str, cap: int) -> None:
        self.model = model
        self.cap = max(0, int(cap))
        self._lock = threading.Lock()
        self._inflight = 0
        self.stats: Dict[str, float] = {
            "attempts": 0,
            "peak_inflight": 0,
            "waited_s": 0.0,
            "timeouts": 0,
            "connection_errors": 0,
            "retryable_status": 0,
        }

    @property
    def inflight(self) -> int:
        return self._inflight

    def _try_enter(self) -> bool:
        with self._lock:
            if self.cap and self._inflight >= self.cap:
                return False
            self._inflight += 1
            self.stats["attempts"] += 1
            self.stats["peak_inflight"] = max(self.stats["peak_inflight"], self._inflight)
            return True

    def enter(self) -> None:
        """Take a slot, waiting (blocking this thread) while the model is at its cap."""
        start = _now()
        delay = 0.001
        while not self._try_enter():
            time.sleep(delay)
            delay = min(delay * 2, 0.05)
        self._waited(start)

    async def aenter(self) -> None:
        """Take a slot, waiting without blocking the event loop."""
        import asyncio

        start = _now()
        delay = 0.001
        while not self._try_enter():
            await asyncio.sleep(delay)
            delay = min(delay * 2, 0.05)
        self._waited(start)

    def _waited(self, start: float) -> None:
        waited = _now() - start
        if waited > 0:
            with self._lock:
                self.stats["waited_s"] += waited

    def exit(self) -> None:
        with self._lock:
            self._inflight = max(0, self._inflight - 1)

    def note(self, what: str) -> None:
        """Count a ``timeouts``, ``connection_errors`` or ``retryable_status`` outcome."""
        with self._lock:
            self.stats[what] = self.stats.get(what, 0) + 1


_gates: Dict[str, InflightGate] = {}
_gates_lock = threading.Lock()


def inflight_gate(model: Optional[str]) -> InflightGate:
    """The in-flight gate of ``model`` (``""`` for a request that names none)."""
    name = model or ""
    with _gates_lock:
        gate = _gates.get(name)
        if gate is None:
            from lasagna.core.config import eval_recording_settings

            cap = int(eval_recording_settings().limits_for(name or None)["max_inflight"])
            gate = _gates[name] = InflightGate(name, cap)
        return gate


def model_name_of(model: Any) -> Optional[str]:
    """The model name a client is asked for (a string is taken as it is)."""
    if model is None or isinstance(model, str):
        return model or None
    for attr in ("model_name", "model", "deployment_name", "model_id"):
        value = getattr(model, attr, None)
        if isinstance(value, str) and value:
            return value
    return None


def clamp_to_inflight(n: int, model: Any = None) -> int:
    """``n`` workers, at most the calls-in-flight cap of ``model`` (a name or a client).

    For a pool or semaphore created to send LLM calls in parallel, so it never
    asks for more than the process may have in flight for that model (the
    gated transport would queue the rest anyway). Unchanged when no cap is set.
    """
    from lasagna.core.config import eval_recording_settings

    n = max(1, int(n))
    try:
        cap = int(eval_recording_settings().limits_for(model_name_of(model))["max_inflight"])
    except Exception:  # noqa: BLE001 - a pool size must never fail a run
        return n
    return min(n, cap) if cap > 0 else n


def llm_model_stats() -> Dict[str, Dict[str, float]]:
    """Per model: its in-flight cap and what its calls met, for a run's record."""
    with _gates_lock:
        gates = dict(_gates)
    return {name or "(unnamed)": {"max_inflight": g.cap, **g.stats} for name, g in gates.items()}
