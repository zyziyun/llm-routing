"""Async frontier pool. Same single-select rule as the router core's
FrontierPool (it calls the core's select_member), with awaitable members, so
the gateway service escalates to the frontier once and one cloud answers."""

from __future__ import annotations

from typing import AsyncIterator

from router.config import CloudTier
from router.providers.frontier_pool import check_pool, select_member
from router.types import CompletionRequest, ProviderReply, Tier

from .base import AsyncProvider


class AsyncFrontierPool:
    tier = Tier.FRONTIER

    def __init__(self, members: list[tuple[CloudTier, AsyncProvider]], policy: str = "best_value"):
        check_pool(members, policy)
        self.members = members
        self.policy = policy
        self.model = self._select()[0].model

    def _select(self) -> tuple[CloudTier, AsyncProvider]:
        return select_member(self.members, self.policy)

    async def complete(self, request: CompletionRequest) -> ProviderReply:
        cfg, provider = self._select()
        reply = await provider.complete(request)
        reply.tier = Tier.FRONTIER
        reply.raw = {**(reply.raw or {}), "frontier_cloud": cfg.name,
                     "frontier_select": self.policy}
        return reply

    async def stream(self, request: CompletionRequest) -> AsyncIterator[str]:
        _, provider = self._select()
        async for chunk in provider.stream(request):
            yield chunk
