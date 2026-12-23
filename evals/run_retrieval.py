"""Retrieval recall as the catalog grows. No LLM, no API key.  python -m evals.run_retrieval"""
import json
import time
from pathlib import Path

from toolagent.app import ENRICHMENT, ROOT, SPECS
from toolagent.registry import Registry, load_openapi
from toolagent.retrieval import tool_index

cases = [json.loads(l) for l in (ROOT / "evals/queries.jsonl").read_text(encoding="utf-8").splitlines()]
scale = []
for service in ("stripe", "github"):
    f = ROOT / f"data/scale/{service}.json"
    if f.exists():
        scale += load_openapi(f, service)


def corpus(n_extra):
    paypal = list(Registry.from_dir(ROOT / "data/paypal", "paypal").tools.values()) + list(SPECS)
    step = scale[:: max(len(scale) // n_extra, 1)][:n_extra] if n_extra else []
    return Registry(paypal + step)


def gold_names(registry, case):
    """One group per gold label; a label matches tool names by suffix."""
    return [{n for n in registry.tools if n.startswith("paypal") and n.endswith(g)} for g in case["gold"]]


def evaluate(registry, scoped, **kw):
    index = tool_index(registry, **kw)
    paypal = {n for n in registry.tools if n.startswith("paypal")} if scoped else None
    hit = {1: 0, 5: 0, 10: 0}
    start = time.perf_counter()
    for case in cases:
        groups = gold_names(registry, case)
        assert all(groups), f"gold label matches nothing: {case}"
        found = index.search(case["q"], 10, paypal)
        acceptable = set().union(*groups)          # any listed tool is a valid first step
        for k in hit:
            hit[k] += bool(acceptable & set(found[:k]))
    ms = (time.perf_counter() - start) * 1000 / len(cases)
    return {k: round(100 * v / len(cases)) for k, v in hit.items()}, ms


if __name__ == "__main__":
    sizes = [0, 385, 885, len(scale)] if scale else [0]
    configs = [("bm25", dict(methods=("bm25",))), ("trigram", dict(methods=("trigram",))),
               ("hybrid", {}), ("hybrid+enrich", dict(enrich=ENRICHMENT))]
    print(f"{len(cases)} queries. hit@k = % of queries with an acceptable tool in the top k\n")
    print(f"{'tools':>6} {'retriever':<22} {'hit@1':>5} {'hit@5':>5} {'hit@10':>6} {'ms/query':>8}")
    for extra in sizes:
        reg = corpus(extra)
        for label, kw in configs:
            h, ms = evaluate(reg, False, **kw)
            print(f"{len(reg):>6} {label:<22} {h[1]:>5} {h[5]:>5} {h[10]:>6} {ms:>8.1f}")
        if extra:
            h, ms = evaluate(reg, True, enrich=ENRICHMENT)
            print(f"{len(reg):>6} {'+ service scoping':<22} {h[1]:>5} {h[5]:>5} {h[10]:>6} {ms:>8.1f}")
    full = corpus(0)
    everything = sum(len(json.dumps(t.llm_definition())) for t in full.tools.values()) // 4
    index = tool_index(full, ENRICHMENT)
    sizes_ = [sum(len(json.dumps(full.tools[n].llm_definition())) for n in index.search(c["q"], 8)) // 4
              for c in cases]
    print(f"\nTool-definition tokens (chars/4 estimate): all {len(full)} PayPal tools = {everything:,}; "
          f"top-8 per query = {sum(sizes_) // len(sizes_):,} on average")
