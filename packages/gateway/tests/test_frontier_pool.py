"""FrontierPool: the router escalates to the frontier once and the pool commits
to a single best-value cloud, never walking several. Offline, mock members.
Run: PYTHONPATH=src pytest -q"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from router.config import CloudTier, TierConfig  # noqa: E402
from router.providers.base import Provider  # noqa: E402
from router.providers.frontier_pool import FrontierPool  # noqa: E402
from router.providers.mock import MockProvider  # noqa: E402
from router.router import Router  # noqa: E402
from router.types import CompletionRequest, Tier  # noqa: E402


class _Counting:
    """Wraps a provider to count how many times it was actually called."""

    def __init__(self, inner: Provider):
        self.inner = inner
        self.model = inner.model
        self.tier = inner.tier
        self.calls = 0

    def complete(self, request):
        self.calls += 1
        return self.inner.complete(request)


def _member(name, price, competence):
    ct = CloudTier(name=name, backend="mock", model=f"{name}-model",
                   price_per_1k=price, base_latency_ms=500.0, competence=competence)
    prov = _Counting(MockProvider(Tier.FRONTIER, ct.as_tier_config()))
    return ct, prov


def test_best_value_selects_one_cloud_and_calls_only_it():
    # cheap+strong deepseek should win on quality-per-dollar over a dear sonnet
    # and a dear-and-weaker gpt5; and only the winner is called (no cascade).
    ds = _member("deepseek", price=0.0007, competence=0.90)
    sonnet = _member("sonnet", price=0.003, competence=0.85)
    gpt5 = _member("gpt5", price=0.010, competence=0.80)
    pool = FrontierPool([ds, sonnet, gpt5], policy="best_value")

    reply = pool.complete(CompletionRequest(prompt="hard reasoning task",
                                            metadata={"difficulty": "hard"}))
    assert reply.raw["frontier_cloud"] == "deepseek"
    assert reply.tier == Tier.FRONTIER
    assert ds[1].calls == 1
    assert sonnet[1].calls == 0 and gpt5[1].calls == 0  # never walks the others


def test_cheapest_policy_picks_lowest_price():
    a = _member("a", price=0.005, competence=0.99)
    b = _member("b", price=0.001, competence=0.70)
    pool = FrontierPool([a, b], policy="cheapest")
    reply = pool.complete(CompletionRequest(prompt="x", metadata={"difficulty": "hard"}))
    assert reply.raw["frontier_cloud"] == "b"
    assert b[1].calls == 1 and a[1].calls == 0


def test_router_escalates_to_pool_without_cascading_clouds():
    ds = _member("deepseek", price=0.0007, competence=0.92)
    sonnet = _member("sonnet", price=0.003, competence=0.85)
    pool = FrontierPool([ds, sonnet], policy="best_value")
    providers = {
        Tier.EDGE: MockProvider(Tier.EDGE, TierConfig("edge", 0.0, 90.0, 0.74)),
        Tier.CHEAP: MockProvider(Tier.CHEAP, TierConfig("cheap", 0.0006, 350.0, 0.85)),
        Tier.FRONTIER: pool,
    }
    r = Router(providers=providers)
    res = r.route(CompletionRequest(
        prompt="Design a distributed rate limiter and reason about the consistency trade-offs."))
    assert res.tier_answered == Tier.FRONTIER
    assert res.final.raw["frontier_cloud"] == "deepseek"
    # frontier appears at most once in the attempt trail -- routed to, not walked.
    assert [a.tier for a in res.attempts].count(Tier.FRONTIER) == 1
    assert ds[1].calls == 1 and sonnet[1].calls == 0


# ---- the gateway service uses the same rule through an async pool ----

class _AsyncCounting:
    def __init__(self, inner):
        self.inner = inner
        self.model = inner.model
        self.tier = inner.tier
        self.calls = 0

    async def complete(self, request):
        self.calls += 1
        return await self.inner.complete(request)


def _async_member(name, price, competence):
    from gateway.providers.mock import AsyncMockProvider

    ct = CloudTier(name=name, backend="mock", model=f"{name}-model",
                   price_per_1k=price, base_latency_ms=1.0, competence=competence)
    return ct, _AsyncCounting(AsyncMockProvider(Tier.FRONTIER, ct.as_tier_config()))


def test_async_pool_selects_one_cloud_and_calls_only_it():
    import asyncio

    from gateway.providers.frontier_pool import AsyncFrontierPool

    ds = _async_member("deepseek", price=0.0007, competence=0.90)
    sonnet = _async_member("sonnet", price=0.003, competence=0.85)
    pool = AsyncFrontierPool([ds, sonnet], policy="best_value")

    reply = asyncio.run(pool.complete(CompletionRequest(prompt="hard reasoning task",
                                                        metadata={"difficulty": "hard"})))
    assert reply.raw["frontier_cloud"] == "deepseek"
    assert reply.tier == Tier.FRONTIER
    assert ds[1].calls == 1 and sonnet[1].calls == 0


def test_gateway_registry_builds_the_pool_from_config(monkeypatch):
    from dataclasses import replace

    from gateway.providers import registry
    from gateway.providers.frontier_pool import AsyncFrontierPool

    members = (
        CloudTier("deepseek", "mock", "deepseek-chat", 0.0007, 1.0, 0.90),
        CloudTier("gpt5", "mock", "gpt-5", 0.010, 1.0, 0.80),
    )
    monkeypatch.setattr(registry, "CONFIG", replace(registry.CONFIG, frontier_pool=members))

    frontier = registry.build_async_registry()[Tier.FRONTIER]
    assert isinstance(frontier, AsyncFrontierPool)
    assert frontier.model == "deepseek-chat"


# ---- reliability: a breaker per member, and failover on errors only ----

class _Failing:
    """A member that always raises `exc`."""

    def __init__(self, model, exc):
        self.model, self.tier, self.exc, self.calls = model, Tier.FRONTIER, exc, 0

    async def complete(self, request):
        self.calls += 1
        raise self.exc


class _Slow(_Failing):
    async def complete(self, request):
        import asyncio
        self.calls += 1
        await asyncio.sleep(1.0)


def _failing_member(name, price, competence, exc):
    ct = CloudTier(name=name, backend="mock", model=f"{name}-model",
                   price_per_1k=price, base_latency_ms=1.0, competence=competence)
    return ct, _Failing(ct.model, exc)


_HARD = CompletionRequest(prompt="hard reasoning task", metadata={"difficulty": "hard"})


def test_reliability_error_fails_over_to_the_next_member():
    import asyncio

    from gateway.providers.frontier_pool import AsyncFrontierPool

    down = _failing_member("deepseek", 0.0007, 0.90, ConnectionError("connection refused"))
    backup = _async_member("sonnet", price=0.003, competence=0.85)
    pool = AsyncFrontierPool([down, backup], policy="best_value")

    reply = asyncio.run(pool.complete(_HARD))
    assert reply.raw["frontier_cloud"] == "sonnet"
    assert reply.raw["frontier_failovers"] == 1
    assert down[1].calls == 1 and backup[1].calls == 1


def test_request_error_is_raised_without_trying_another_cloud():
    import asyncio

    import httpx
    import pytest

    from gateway.providers.frontier_pool import AsyncFrontierPool

    bad_request = httpx.HTTPStatusError(
        "bad request", request=httpx.Request("POST", "http://x"), response=httpx.Response(400))
    first = _failing_member("deepseek", 0.0007, 0.90, bad_request)
    backup = _async_member("sonnet", price=0.003, competence=0.85)
    pool = AsyncFrontierPool([first, backup], policy="best_value")

    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(pool.complete(_HARD))
    assert backup[1].calls == 0  # a 400 would fail on any cloud


def test_slow_member_times_out_and_fails_over(monkeypatch):
    import asyncio

    from gateway.providers.frontier_pool import AsyncFrontierPool
    from gateway.settings import settings

    monkeypatch.setattr(settings, "frontier_member_timeout_s", 0.05)
    ct = CloudTier("deepseek", "mock", "deepseek-model", 0.0007, 1.0, 0.90)
    slow = (ct, _Slow(ct.model, None))
    backup = _async_member("sonnet", price=0.003, competence=0.85)
    pool = AsyncFrontierPool([slow, backup], policy="best_value")

    reply = asyncio.run(pool.complete(_HARD))
    assert reply.raw["frontier_cloud"] == "sonnet" and reply.raw["frontier_failovers"] == 1


def test_open_breaker_skips_the_member_then_retries_after_cooldown(monkeypatch):
    import asyncio
    import time

    from gateway.providers.frontier_pool import AsyncFrontierPool
    from gateway.settings import settings
    from gateway.store import MemoryStore

    down = _failing_member("deepseek", 0.0007, 0.90, ConnectionError("connection refused"))
    backup = _async_member("sonnet", price=0.003, competence=0.85)
    pool = AsyncFrontierPool([down, backup], policy="best_value", store=MemoryStore())

    async def run(n):
        return [await pool.complete(_HARD) for _ in range(n)]

    # Each of these fails over; the last one opens the member's breaker.
    asyncio.run(run(settings.breaker_fail_threshold))
    assert down[1].calls == settings.breaker_fail_threshold

    # Breaker open: the dead member is not called at all, so no failover is paid.
    reply = asyncio.run(run(1))[0]
    assert down[1].calls == settings.breaker_fail_threshold
    assert reply.raw["frontier_cloud"] == "sonnet" and reply.raw["frontier_failovers"] == 0

    # After the cooldown it gets one trial again (half-open).
    later = time.time() + settings.breaker_cooldown_s + 1
    monkeypatch.setattr(time, "time", lambda: later)
    asyncio.run(run(1))
    assert down[1].calls == settings.breaker_fail_threshold + 1


def test_all_members_down_raises():
    import asyncio

    import pytest

    from gateway.providers.frontier_pool import AsyncFrontierPool

    a = _failing_member("a", 0.001, 0.9, ConnectionError("down"))
    b = _failing_member("b", 0.002, 0.9, TimeoutError("timed out"))
    pool = AsyncFrontierPool([a, b], policy="cheapest")
    with pytest.raises(RuntimeError, match="no healthy frontier member"):
        asyncio.run(pool.complete(_HARD))
    assert a[1].calls == 1 and b[1].calls == 1


def test_gateway_fails_over_end_to_end_over_http(monkeypatch):
    # The whole service path: HTTP -> auth -> router -> pool -> failover -> reply.
    from dataclasses import replace

    from fastapi.testclient import TestClient

    from gateway.app import app
    from gateway.providers import registry
    from gateway.settings import settings

    members = (
        CloudTier("deepseek", "mock", "deepseek-chat", 0.0007, 1.0, 0.95),
        CloudTier("sonnet", "mock", "claude-sonnet-5", 0.006, 1.0, 0.95),
    )
    monkeypatch.setattr(registry, "CONFIG", replace(registry.CONFIG, frontier_pool=members))
    monkeypatch.setattr(settings, "mock_fail_models", "deepseek-chat")

    with TestClient(app) as c:
        r = c.post("/v1/chat/completions", headers={"Authorization": "Bearer dev-key"},
                   json={"messages": [{"role": "user", "content":
                         "Design a distributed lock and reason about the trade-offs step by step."}]})
        assert r.status_code == 200
        gw = r.json()["x_gateway"]
        assert gw["tier"] == "frontier"
        assert gw["frontier_cloud"] == "sonnet" and gw["frontier_failovers"] == 1
        assert 'gw_frontier_member_failures_total{member="deepseek"}' in c.get("/metrics").text
