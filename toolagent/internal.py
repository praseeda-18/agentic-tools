"""Always-loaded tools: tool search, RAG, system search, and result paging."""
from __future__ import annotations

import json
from pathlib import Path

from .retrieval import HybridIndex


def _tool(name, description, props, required):
    return {"name": name, "description": description,
            "input_schema": {"type": "object", "properties": props, "required": required}}


S = {"type": "string"}
CORE_TOOLS = [
    _tool("search_tools", "Find API tools and load them so you can call them. Use a short "
          "description of the ACTION (e.g. 'list transactions report'), one action per search.",
          {"query": S, "domain": S}, ["query"]),
    _tool("knowledge_search", "Search product docs, guides and company policy (RAG). Use for "
          "how-to and policy questions, not for account data.", {"query": S}, ["query"]),
    _tool("system_search", "Ask about this assistant itself: available capabilities "
          "(scope=capabilities) or status of the user's past requests (scope=requests).",
          {"scope": {"type": "string", "enum": ["capabilities", "requests"]}, "query": S}, ["scope"]),
    _tool("read_result", "Read more of a truncated result.",
          {"ref": S, "key": S, "offset": {"type": "integer"}}, ["ref"]),
]
CORE_NAMES = {t["name"] for t in CORE_TOOLS}


class KnowledgeBase:
    def __init__(self, directory: str | Path):
        self.chunks = []
        for f in sorted(Path(directory).glob("*.md")):
            title, *sections = f.read_text(encoding="utf-8").split("\n## ")
            self.chunks += [{"source": f"{f.name}#{s.splitlines()[0]}", "text": s} for s in sections]
        self.index = HybridIndex([str(i) for i in range(len(self.chunks))],
                                 [c["text"] for c in self.chunks])

    def search(self, query: str, k: int = 3):
        return [self.chunks[int(i)] for i in self.index.search(query, k)]


def system_search(registry, index, store, gateway, user, scope, query=""):
    if scope == "requests":
        return {"recent_requests": store.recent(user)}
    visible = {n for n, t in registry.tools.items() if gateway.allowed(user, t)}
    if not query:
        domains: dict[str, int] = {}
        for n in visible:
            domains[registry.tools[n].domain] = domains.get(registry.tools[n].domain, 0) + 1
        return {"total_tools": len(visible), "tools_per_domain": dict(sorted(domains.items()))}
    hits = index.search(query, 25, visible)
    domain = registry.tools[hits[0]].domain if hits else None
    listed = [t for n, t in registry.tools.items() if t.domain == domain and n in visible]
    return {"best_domain": domain, "domain_tool_count": len(listed),
            "tools_in_domain": [f"{t.summary} ({t.risk})" for t in listed],
            "also_relevant": [registry.tools[n].summary for n in hits
                              if registry.tools[n].domain != domain][:5]}


def run_core(app, user: str, name: str, args: dict, loaded: list[str]):
    """Returns (result, updated list of loaded tools)."""
    if name == "search_tools":
        allowed = {n for n, t in app.registry.tools.items() if app.gateway.allowed(user, t)
                   and (not args.get("domain") or t.domain == args["domain"])}
        hits = app.index.search(args.get("query", ""), app.top_k, allowed)
        result = [{"name": n, "summary": app.registry.tools[n].summary,
                   "risk": app.registry.tools[n].risk} for n in hits]
        return {"loaded": result}, app.load(loaded, hits)
    if name == "knowledge_search":
        return {"passages": app.kb.search(args.get("query", ""))}, loaded
    if name == "system_search":
        return system_search(app.registry, app.index, app.store, app.gateway, user,
                             args.get("scope", "capabilities"), args.get("query", "")), loaded
    data = app.store.get_blob(user, args.get("ref", ""))
    if data is None:
        return {"error": "unknown ref"}, loaded
    part = data.get(args["key"], data) if args.get("key") and isinstance(data, dict) else data
    start = max(int(args.get("offset", 0)), 0)
    part = part[start:start + 10] if isinstance(part, list) else part
    return {"data": json.dumps(part)[:4000]}, loaded
