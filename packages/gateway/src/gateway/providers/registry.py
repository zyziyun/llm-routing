from __future__ import annotations

from router.config import CONFIG, TierConfig
from router.types import Tier

from ..settings import settings
from ..store import Store
from .base import AsyncProvider
from .mock import AsyncMockProvider


def _build(tier: Tier, backend: str, cfg: TierConfig) -> AsyncProvider:
    if backend == "mock":
        return AsyncMockProvider(tier, cfg)
    if backend == "ollama":
        from .ollama import AsyncOllamaProvider

        return AsyncOllamaProvider(cfg)
    if backend == "openai":
        from .openai_like import AsyncOpenAIProvider

        return AsyncOpenAIProvider(tier, cfg)
    raise ValueError(f"unknown backend {backend!r}")


def _build_frontier(store: Store | None) -> AsyncProvider:
    """A pool when FRONTIER_POOL_JSON is set (select one best-value cloud), else
    the single frontier backend. Mirrors the router core's registry."""
    if CONFIG.frontier_pool:
        from .frontier_pool import AsyncFrontierPool

        members = [(ct, _build(Tier.FRONTIER, ct.backend, ct.as_tier_config()))
                   for ct in CONFIG.frontier_pool]
        return AsyncFrontierPool(members, policy=CONFIG.frontier_select, store=store)
    return _build(Tier.FRONTIER, settings.frontier_backend, CONFIG.frontier)


def build_async_registry(store: Store | None = None) -> dict[Tier, AsyncProvider]:
    """`store` backs the per-member breakers of a frontier pool."""
    return {
        Tier.EDGE: _build(Tier.EDGE, settings.edge_backend, CONFIG.edge),
        Tier.CHEAP: _build(Tier.CHEAP, settings.cheap_backend, CONFIG.cheap),
        Tier.FRONTIER: _build_frontier(store),
    }
