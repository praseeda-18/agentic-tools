"""Model adapters. ScriptedLLM is a stand-in for demos and tests: it is NOT a language model."""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import uuid


class AnthropicLLM:
    def __init__(self, model: str | None = None):
        import anthropic
        client = anthropic.Anthropic()
        if os.getenv("LANGSMITH_TRACING") == "true":
            from langsmith.wrappers import wrap_anthropic
            client = wrap_anthropic(client)
        self.client = client
        self.model = model or os.getenv("AGENT_MODEL", "claude-sonnet-5-6")

    def complete(self, system, messages, tools) -> list[dict]:
        kwargs = {"tools": tools} if tools else {}
        resp = self.client.messages.create(model=self.model, max_tokens=4096, system=system,
                                           messages=messages, **kwargs)
        return [b.model_dump(exclude_none=True) for b in resp.content]


def make_llm():
    """LLM_PROVIDER=gemini|anthropic, else whichever API key is present."""
    provider = os.getenv("LLM_PROVIDER") or ("gemini" if os.getenv("GEMINI_API_KEY") else "anthropic")
    if provider == "gemini":
        from .gemini import GeminiLLM
        return GeminiLLM()
    return AnthropicLLM()


def use(name, **args):
    return [{"type": "tool_use", "id": "toolu_" + uuid.uuid4().hex[:12], "name": name, "input": args}]


def say(text):
    return [{"type": "text", "text": text}]


class ScriptedLLM:
    """Handles the demo requests with fixed rules so the harness can run without an API key."""

    def __init__(self, today: dt.date | None = None):
        self.today = today or dt.date.today()

    def complete(self, system, messages, tools) -> list[dict]:
        start = max(i for i, m in enumerate(messages) if isinstance(m["content"], str))
        ask = messages[start]["content"]
        done = [json.loads(b["content"]) for m in messages[start + 1:] if m["role"] == "user"
                for b in m["content"]]
        low = ask.lower()
        if done and "error" in done[-1]:
            return say(f"Not completed: {done[-1]['error']}.")
        if "invoice" in low and "send" in low and "tools" not in low:
            email = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", ask)
            amount = re.search(r"\$\s?(\d+(?:\.\d\d)?)", ask)
            if not email or not amount:
                return say("I need the recipient's email and the amount.")
            if not done:
                return use("paypal__invoicing__invoices_create", body={
                    "detail": {"currency_code": "USD"},
                    "primary_recipients": [{"billing_info": {"email_address": email[0].rstrip('.')}}],
                    "items": [{"name": "Services", "quantity": "1",
                               "unit_amount": {"currency_code": "USD", "value": amount[1]}}]})
            if len(done) == 1:
                return use("paypal__invoicing__invoices_send", invoice_id=done[0]["id"], body={})
            return say(f"Invoice {done[-1]['id']} for ${amount[1]} was sent to {email[0]}.")
        if "sales" in low:
            if not done:
                end = self.today.replace(day=1) - dt.timedelta(days=1)
                return use("paypal__composite__sales_summary",
                           start_date=str(end.replace(day=1)), end_date=str(end))
            r = done[-1]
            return say(f"Gross sales {r['period'][0]} to {r['period'][1]}: "
                       f"{r['gross_by_currency']} from {r['payments']} payments.")
        if "dispute" in low and "policy" not in low and "tools" not in low:
            if not done:
                who = re.search(r"user_\w+", ask)
                return use("paypal__composite__find_disputes", customer=who[0] if who else "")
            found = done[-1]["disputes"]
            return say("; ".join(f"{d['dispute_id']}: {d['status']}, {d['dispute_amount']['value']} "
                                 f"{d['dispute_amount']['currency_code']}" for d in found)
                       or "No open dispute found.")
        if "tools" in low or "status" in low:
            if not done:
                scope = "requests" if "status" in low else "capabilities"
                return use("system_search", scope=scope, query="" if scope == "requests" else ask)
            r = done[-1]
            if "recent_requests" in r:
                last = r["recent_requests"][:1]
                return say(f"Last request: {last[0]['tool']} -> {last[0]['status']}" if last
                           else "No requests yet.")
            return say(f"{r['domain_tool_count']} tools in {r['best_domain']}: "
                       + "; ".join(r["tools_in_domain"]))
        if not done:
            return use("knowledge_search", query=ask)
        top = done[-1]["passages"]
        return say(f"From {top[0]['source']}: {top[0]['text']}" if top else "Nothing found.")
