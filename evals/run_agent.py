"""End-to-end run with a real model (needs GEMINI_API_KEY or ANTHROPIC_API_KEY).

    python -m evals.run_agent

Writes are rejected, so nothing changes. Each request ends as one of:
  CALLED  an acceptable tool was attempted
  ASKED?  not called, but an acceptable tool was loaded and the reply asks something.
          Read the reply: asking is right only if a required detail really is missing.
  MISS    neither
Results are also written to evals/results.txt as the run goes.
"""
import json
import time
import uuid

from toolagent.app import ROOT, App
from toolagent.cli import chat
from toolagent.env import load_env
from toolagent.graph import build_graph, calls_in
from toolagent.llm import make_llm


def classify(case, used, loaded, reply):
    def acceptable(names):
        return any(n.endswith(g) for n in names for g in case["gold"])
    if acceptable(used):
        return "CALLED"
    return "ASKED?" if acceptable(loaded) and "?" in reply else "MISS"


def run(llm, out_path=ROOT / "evals/results.txt", pause=4):
    app = App(llm)
    graph = build_graph(app)
    lines = (ROOT / "evals/queries.jsonl").read_text(encoding="utf-8").splitlines()
    cases = [json.loads(line) for line in lines]
    counts = {"CALLED": 0, "ASKED?": 0, "MISS": 0}
    with open(out_path, "w", encoding="utf-8") as f:
        def report(text):
            print(text)
            f.write(text + "\n")
            f.flush()                       # keep partial results if the quota runs out

        report(f"model: {getattr(llm, 'model', type(llm).__name__)}")
        for case in cases:
            config = {"configurable": {"thread_id": uuid.uuid4().hex}}
            reply, messages = chat(graph, config, [], case["q"], "eval", lambda pending: False)
            used = [c["name"] for m in messages if m["role"] == "assistant" for c in calls_in(m)]
            loaded = graph.get_state(config).values.get("loaded", [])
            label = classify(case, used, loaded, reply)
            counts[label] += 1
            report(f"{label:7} {case['q']}")
            if label != "CALLED":
                report(f"        reply: {' '.join(reply.split())[:300]}")
            time.sleep(pause)               # stay under free-tier rate limits
        report(f"{counts} of {len(cases)}")
    return counts


if __name__ == "__main__":
    load_env()
    run(make_llm())
