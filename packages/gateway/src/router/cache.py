"""Response cache. Checked BEFORE routing, because a cache hit skips the
model call entirely, which is the cheapest possible outcome.

Two modes:
  - exact: content hash of the prompt and the demanded schema.
  - embed: cosine similarity over an embedding function, so paraphrases
    hit too. Provide `embed`; without it, exact mode is used.
"""

from __future__ import annotations

import hashlib
import json
from typing import Callable

from .config import CONFIG
from .types import ProviderReply


def _schema_sig(json_schema: dict | None) -> str:
    return "" if json_schema is None else json.dumps(json_schema, sort_keys=True)


def cache_key(prompt: str, json_schema: dict | None = None) -> str:
    """Exact-match key for a request. A content hash, so it is the same in every
    process and worker; the built-in hash() is salted per process and is not.

    The schema is part of the key: an answer cached for a free-form request must
    not be served to one that demands JSON. Inner whitespace is kept, because in
    a code prompt it carries meaning."""
    raw = prompt.strip().lower() + "\x00" + _schema_sig(json_schema)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, embed: Callable[[str], list[float]] | None = None):
        self.embed = embed
        self._exact: dict[str, ProviderReply] = {}
        self._vectors: list[tuple[list[float], str, str]] = []

    @staticmethod
    def _key(prompt: str, json_schema: dict | None = None) -> str:
        return cache_key(prompt, json_schema)

    def get(self, prompt: str, json_schema: dict | None = None) -> ProviderReply | None:
        key = self._key(prompt, json_schema)
        if key in self._exact:
            return self._exact[key]
        if CONFIG.cache_mode == "embed" and self.embed is not None and self._vectors:
            q = self._norm(self.embed(prompt))
            sig = _schema_sig(json_schema)
            for vec, k, s in self._vectors:
                if s == sig and self._cos(q, vec) >= CONFIG.cache_sim_threshold:
                    return self._exact.get(k)
        return None

    def put(self, prompt: str, reply: ProviderReply, json_schema: dict | None = None) -> None:
        key = self._key(prompt, json_schema)
        self._exact[key] = reply
        if CONFIG.cache_mode == "embed" and self.embed is not None:
            self._vectors.append((self._norm(self.embed(prompt)), key, _schema_sig(json_schema)))

    @staticmethod
    def _norm(v: list[float]) -> list[float]:
        mag = sum(x * x for x in v) ** 0.5 or 1.0
        return [x / mag for x in v]

    @staticmethod
    def _cos(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))
