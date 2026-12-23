"""Hybrid retrieval: BM25 + character-trigram TF-IDF (+ optional embeddings), fused with RRF.

Dependency-free apart from numpy. The `embedder` hook takes any
`list[str] -> ndarray` function (e.g. a sentence-transformer or an embeddings API).
At production scale the same interface sits on OpenSearch or pgvector.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import Callable

import numpy as np

STOP = set("a an the to of for from in on is are was my me i you do does can what which how there "
           "any and or with by it this that be has have show please".split())


def words(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z0-9]+", text.lower()):
        if w in STOP:
            continue
        if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
            w = w[:-1]
        out.append(w)
    return out


def trigrams(text: str) -> list[str]:
    return [p[i:i + 3] for w in words(text) for p in [f" {w} "] for i in range(len(p) - 2)]


class SparseIndex:
    def __init__(self, docs: list[str], tokenize: Callable, mode: str):
        self.tokenize, self.mode, self.n = tokenize, mode, len(docs)
        counts = [Counter(tokenize(d)) for d in docs]
        lengths = [sum(c.values()) for c in counts]
        avg = sum(lengths) / max(self.n, 1)
        df = Counter(t for c in counts for t in c)
        self.idf = {t: math.log(1 + (self.n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.postings: dict[str, list] = defaultdict(list)
        for i, c in enumerate(counts):
            if mode == "bm25":
                weights = {t: self.idf[t] * f * 2.5 / (f + 1.5 * (0.25 + 0.75 * lengths[i] / avg))
                           for t, f in c.items()}
            else:  # cosine tf-idf
                weights = {t: (1 + math.log(f)) * self.idf[t] for t, f in c.items()}
                norm = math.sqrt(sum(w * w for w in weights.values())) or 1
                weights = {t: w / norm for t, w in weights.items()}
            for t, w in weights.items():
                self.postings[t].append((i, w))

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(self.n)
        for t, f in Counter(self.tokenize(query)).items():
            q = 1.0 if self.mode == "bm25" else (1 + math.log(f)) * self.idf.get(t, 0)
            for i, w in self.postings.get(t, ()):
                out[i] += q * w
        return out


class HybridIndex:
    def __init__(self, ids: list[str], docs: list[str], embedder: Callable | None = None,
                 methods: tuple = ("bm25", "trigram")):
        self.ids = ids
        self.rankers = []
        if "bm25" in methods:
            self.rankers.append(SparseIndex(docs, words, "bm25").scores)
        if "trigram" in methods:
            self.rankers.append(SparseIndex(docs, trigrams, "cosine").scores)
        if embedder:
            matrix = np.asarray(embedder(docs), dtype=float)
            matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)

            def dense(q: str):
                v = np.asarray(embedder([q]), dtype=float)[0]
                return matrix @ (v / np.linalg.norm(v))
            self.rankers.append(dense)

    def search(self, query: str, k: int = 8, allowed: set[str] | None = None) -> list[str]:
        fused: dict[int, float] = defaultdict(float)
        for ranker in self.rankers:
            scores = ranker(query)
            rank = 0
            for i in np.argsort(-scores, kind="stable"):
                if scores[i] <= 0 or rank >= 50:
                    break
                if allowed is not None and self.ids[i] not in allowed:
                    continue          # filter BEFORE top-k so permissions never shrink recall
                fused[i] += 1 / (60 + rank)
                rank += 1
        best = sorted(fused, key=lambda i: (-fused[i], i))[:k]
        return [self.ids[i] for i in best]


def tool_index(registry, enrich: dict | None = None, **kw) -> HybridIndex:
    enrich = {k: v for k, v in (enrich or {}).items() if not k.startswith("_")}
    ids, docs = [], []
    for name, tool in registry.tools.items():
        extra = " ".join(v for k, v in enrich.items() if k in name)
        ids.append(name)
        docs.append(f"{tool.card()} {extra} {extra}")
    return HybridIndex(ids, docs, **kw)
