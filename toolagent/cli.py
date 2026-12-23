"""python -m toolagent.cli [--offline] [--demo] [--sandbox]"""
from __future__ import annotations

import argparse
import json
import uuid

from langgraph.types import Command

from .app import App
from .backends import PayPalSandbox
from .env import load_env
from .graph import build_graph
from .llm import ScriptedLLM, make_llm

DEMO = ["Send an invoice for $50 to jane@example.com", "What was my total sales volume last month?",
        "Is there a dispute open from user_123?", "What tools are available for managing invoices?",
        "What is the status of my last request?", "What is our refund window policy?"]


def chat(graph, config, state, text, user, approve):
    """One user turn. `approve(pending) -> bool` is asked before any write."""
    state = {"messages": state + [{"role": "user", "content": text}], "user": user,
             "thread": config["configurable"]["thread_id"]}
    out = graph.invoke(state, config)
    while "__interrupt__" in out:
        out = graph.invoke(Command(resume=approve(out["__interrupt__"][0].value["approve"])), config)
    reply = " ".join(b.get("text", "") for b in out["messages"][-1]["content"])
    return reply, out["messages"]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--offline", action="store_true", help="scripted stand-in instead of an LLM")
    p.add_argument("--demo", action="store_true", help="run the sample requests, auto-approving")
    p.add_argument("--sandbox", action="store_true", help="call the PayPal sandbox")
    args = p.parse_args()
    load_env()
    app = App(ScriptedLLM() if args.offline else make_llm(),
              backend=PayPalSandbox() if args.sandbox else None, db="agent.db")
    graph = build_graph(app)
    config = {"configurable": {"thread_id": uuid.uuid4().hex}}
    if args.demo and args.sandbox:
        p.error("--demo auto-approves writes and only runs against the mock")

    def approve(pending):
        for a in pending:
            print(f"  [approval needed | {a['risk']}] {a['action']}: {json.dumps(a['args'])}")
        if args.demo:
            print("  (demo: approved)")
            return True
        return input("  approve? [y/N] ").strip().lower() == "y"

    history: list = []
    prompts = iter(DEMO) if args.demo else iter(lambda: input("\nyou> "), "exit")
    for text in prompts:
        if args.demo:
            print(f"\nyou> {text}")
        reply, history = chat(graph, config, history, text, "demo-user", approve)
        print(f"agent> {reply}")


if __name__ == "__main__":
    main()
