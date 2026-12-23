"""End-to-end tool choice with a real model (needs ANTHROPIC_API_KEY).  python -m evals.run_agent

Writes are rejected, so nothing changes. Scores whether an acceptable tool was attempted.
"""
import json
import uuid

from toolagent.app import ROOT, App
from toolagent.cli import chat
from toolagent.graph import build_graph, calls_in
from toolagent.llm import AnthropicLLM


def run(llm):
    app = App(llm)
    graph = build_graph(app)
    cases = [json.loads(l) for l in (ROOT / "evals/queries.jsonl").read_text().splitlines()]
    passed = 0
    for case in cases:
        config = {"configurable": {"thread_id": uuid.uuid4().hex}}
        _, messages = chat(graph, config, [], case["q"], "eval", lambda pending: False)
        used = [c["name"] for m in messages if m["role"] == "assistant" for c in calls_in(m)]
        ok = any(u.endswith(g) for u in used for g in case["gold"])
        passed += ok
        print("PASS" if ok else "FAIL", case["q"], "" if ok else used)
    print(f"{passed}/{len(cases)}")
    return passed


if __name__ == "__main__":
    run(AnthropicLLM())
