"""Async frontier pool. Same single-select rule as the router core's
FrontierPool (it ranks with the core's rank_members), with awaitable members.

Reliability lives here, because this is the service layer. Each member has its
own circuit breaker, a member whose breaker is open is skipped at selection,
and a member that fails on a reliability error is replaced by the next healthy
one. A reply the quality gate later rejects is NOT a reason to try another
cloud: that would be the walk that experiment 4 showed double-pays.
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import AsyncIterator

import httpx

from router.config import CloudTier
from router.providers.frontier_pool import check_pool, rank_members
from router.types import CompletionRequest, ProviderReply, Tier

from ..breaker import CircuitBreaker
from ..logging_setup import log
from ..metrics import FRONTIER_MEMBER_FAILURES
from ..settings import settings
from ..store import Store
from .base import AsyncProvider

logger = logging.getLogger("gateway.frontier_pool")

# The router wraps the whole tier in per_attempt_timeout_s. Finish a little
# inside it so a member timeout is recorded here instead of being cancelled.
_DEADLINE_MARGIN_S = 0.25


def is_failover_error(exc: BaseException) -> bool:
    """Reliability errors another cloud can absorb: timeouts, connection
    failures, 429 and 5xx. A 400 or a 401 is the request's or the config's
    fault, so it is raised as is instead of being hidden behind a second cloud."""
    if isinstance(exc, httpx.HTTPStatusError):
        code = exc.response.status_code
        return code == 429 or code >= 500
    return isinstance(exc, (asyncio.TimeoutError, httpx.TransportError, ConnectionError))


class AsyncFrontierPool:
    tier = Tier.FRONTIER

    def __init__(self, members: list[tuple[CloudTier, AsyncProvider]], policy: str = "best_value",
                 store: Store | None = None):
        check_pool(members, policy)
        self.members = members
        self.policy = policy
        self.ranked = rank_members(members, policy)
        self.model = self.ranked[0][0].model
        # One breaker per member, in the shared store so every worker agrees.
        # Without a store every member counts as healthy.
        self.breakers = (
            {cfg.name: CircuitBreaker(store, f"frontier:{cfg.name}") for cfg, _ in members}
            if store is not None else {}
        )

    async def _healthy(self) -> list[tuple[CloudTier, AsyncProvider]]:
        healthy = []
        for cfg, provider in self.ranked:
            breaker = self.breakers.get(cfg.name)
            if breaker is None or await breaker.allow():
                healthy.append((cfg, provider))
        return healthy

    async def complete(self, request: CompletionRequest) -> ProviderReply:
        deadline = time.monotonic() + settings.per_attempt_timeout_s - _DEADLINE_MARGIN_S
        candidates = (await self._healthy())[: settings.frontier_max_failovers + 1]
        last_error: BaseException | None = None

        for failovers, (cfg, provider) in enumerate(candidates):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            breaker = self.breakers.get(cfg.name)
            try:
                reply = await asyncio.wait_for(
                    provider.complete(request),
                    timeout=min(settings.frontier_member_timeout_s, remaining),
                )
            except Exception as e:  # noqa: BLE001
                if not is_failover_error(e):
                    raise
                if breaker is not None:
                    await breaker.on_failure()
                FRONTIER_MEMBER_FAILURES.labels(member=cfg.name).inc()
                log(logger, logging.WARNING, "frontier_member_failed", member=cfg.name,
                    error=str(e) or type(e).__name__)
                last_error = e
                continue  # reliability failover to the next healthy member

            if breaker is not None:
                await breaker.on_success()
            reply.tier = Tier.FRONTIER
            reply.raw = {**(reply.raw or {}), "frontier_cloud": cfg.name,
                         "frontier_select": self.policy, "frontier_failovers": failovers}
            return reply

        raise RuntimeError("no healthy frontier member") from last_error

    async def stream(self, request: CompletionRequest) -> AsyncIterator[str]:
        healthy = await self._healthy()
        if not healthy:
            raise RuntimeError("no healthy frontier member")
        async for chunk in healthy[0][1].stream(request):
            yield chunk
