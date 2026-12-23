"""Wires the parts together."""
from __future__ import annotations

import json
from pathlib import Path

from .backends import MockPayPal
from .composites import SPECS, CompositeBackend
from .gateway import Gateway
from .internal import KnowledgeBase
from .registry import Registry
from .retrieval import tool_index
from .state import Store

ROOT = Path(__file__).resolve().parent.parent
ENRICHMENT = json.loads((Path(__file__).parent / "enrichment.json").read_text(encoding="utf-8"))
REQUIRES = json.loads((Path(__file__).parent / "requires.json").read_text(encoding="utf-8"))


class App:
    def __init__(self, llm, backend=None, db=":memory:", allowed=None, today=None,
                 top_k=8, max_loaded=16, extra_tools=()):
        base = Registry.from_dir(ROOT / "data/paypal", "paypal")
        self.registry = Registry(list(base.tools.values()) + list(SPECS) + list(extra_tools))
        self.index = tool_index(self.registry, ENRICHMENT)
        self.store = Store(db)
        self.backend = backend or MockPayPal(today)
        self.gateway = Gateway(self.registry, CompositeBackend(self.backend, self.registry),
                               self.store, allowed)
        self.kb = KnowledgeBase(ROOT / "kb")
        self.llm, self.today = llm, today
        self.top_k, self.max_loaded = top_k, max_loaded

    def load(self, loaded: list[str], new: list[str]) -> list[str]:
        """Adds hits plus their prerequisites. LRU: newest go to the end; the oldest fall out."""
        ranked = []
        for n in new:           # retrieval finds "send"; the workflow also needs "create"
            ranked += [m for m in [n, *REQUIRES.get(n, [])] if m not in ranked and self.registry.get(m)]
        merged = [n for n in loaded if n not in ranked] + list(reversed(ranked))
        return merged[-self.max_loaded:]
