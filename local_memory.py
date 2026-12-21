"""Small, download-free inference providers for the explicit local development profile.

These providers match literal words, biomedical identifiers and Chinese character
ngrams. Hash collisions are possible. They do not understand biological meaning,
synonyms or paraphrases and must not be presented as BGE/semantic retrieval.
Use QdrantEpisodeIndex with LocalQdrantClient for embedded persistence;
the providers themselves hold no user data and never load model weights.
"""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from collections import Counter
from collections.abc import Sequence


def _terms(text: str) -> Counter[str]:
    if not isinstance(text, str):
        raise TypeError("Local lexical providers require strings")
    terms = re.findall(r"[a-z0-9]+(?:[_.-][a-z0-9]+)*|[\u3400-\u9fff]+", text.casefold())
    counts: Counter[str] = Counter()
    for term in terms:
        if "\u3400" <= term[0] <= "\u9fff":
            counts.update(term)
            counts.update(term[index:index + 2] for index in range(len(term) - 1))
        else:
            counts[term] += 1
            # Keep the complete identifier as well as its components: a query
            # for "threshold" can find the literal field "current_threshold".
            parts = re.split(r"[_.-]+", term)
            if len(parts) > 1:
                counts.update(parts)
    return counts


class DevelopmentHashEmbedding:
    """Deterministic normalized lexical vectors, exclusively for local testing.

    SHA-256 makes vectors stable across processes and restarts. The model ID
    includes this tokenizer/hash version and dimension so existing index profile
    checks prevent accidental reuse with another embedding configuration.
    """

    def __init__(self, *, dimension: int = 64):
        if type(dimension) is not int or not 16 <= dimension <= 4096:
            raise ValueError("Development embedding dimension must be an integer in 16..4096")
        self.dimension = dimension
        self.model_id = f"development-lexical-sha256-v1-d{dimension}"

    def _encode(self, text: str) -> list[float]:
        counts = _terms(text)
        # The Memory embedding contract requires nonzero vectors, even for
        # whitespace/punctuation-only input. This marker carries no semantics.
        if not counts:
            counts["__empty_lexical_input__"] = 1
        vector = [0.0] * self.dimension
        for term, count in counts.items():
            slot = int.from_bytes(hashlib.sha256(term.encode("utf-8")).digest()[:8], "big") % self.dimension
            vector[slot] += math.log1p(count)
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector]

    async def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        entries = tuple(texts)
        if not entries:
            return []
        return await asyncio.to_thread(lambda: [self._encode(text) for text in entries])

    async def embed_query(self, text: str) -> list[float]:
        return (await self.embed_documents([text]))[0]


class DevelopmentLexicalReranker:
    """Unhashed token-overlap cosine in [0, 1]; no model or scientific judgment."""

    @staticmethod
    def _score(query: str, texts: tuple[str, ...]) -> list[float]:
        query_terms = _terms(query)
        query_norm = math.sqrt(sum(value * value for value in query_terms.values()))
        scores = []
        for text in texts:
            terms = _terms(text)
            norm = math.sqrt(sum(value * value for value in terms.values()))
            overlap = sum(count * terms[term] for term, count in query_terms.items())
            similarity = overlap / (query_norm * norm) if query_norm and norm else 0.0
            scores.append(min(1.0, max(0.0, similarity)))
        return scores

    async def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return await asyncio.to_thread(self._score, query, tuple(texts))
