"""Gemini adapter, using Google's OpenAI-compatible endpoint (standard library only).

The agent keeps history in one format (Anthropic-style blocks); this converts both ways.
Gemini 3 returns a `thought_signature` with each tool call and rejects the next request
unless it is sent back, so it is kept on the block as `extra_content`.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid

URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"


def clean_schema(schema: dict) -> dict:
    """Gemini accepts only a strict subset of JSON Schema."""
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), "string")
    kind = kind or ("object" if "properties" in schema else "array" if "items" in schema else "string")
    out = {"type": kind}
    if schema.get("description"):
        out["description"] = schema["description"]
    if kind == "string" and schema.get("enum"):
        out["enum"] = [str(v) for v in schema["enum"]]
    if kind == "array":
        out["items"] = clean_schema(schema.get("items") or {"type": "object"})
    if kind == "object" and schema.get("properties"):
        out["properties"] = {k: clean_schema(v) for k, v in schema["properties"].items()}
        required = [r for r in schema.get("required", []) if r in out["properties"]]
        if required:
            out["required"] = required
    return out


def to_openai(system: str, messages: list) -> list:
    out = [{"role": "system", "content": system}]
    for m in messages:
        if isinstance(m["content"], str):
            out.append({"role": m["role"], "content": m["content"]})
        elif m["role"] == "user":                      # tool results
            out += [{"role": "tool", "tool_call_id": b["tool_use_id"], "content": b["content"]}
                    for b in m["content"]]
        else:
            text = " ".join(b["text"] for b in m["content"] if b["type"] == "text")
            calls = []
            for b in m["content"]:
                if b["type"] != "tool_use":
                    continue
                call = {"id": b["id"], "type": "function",
                        "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                if b.get("extra_content"):
                    call["extra_content"] = b["extra_content"]
                calls.append(call)
            msg = {"role": "assistant", "content": text or None}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
    return out


def from_openai(message: dict) -> list:
    blocks = [{"type": "text", "text": message["content"]}] if message.get("content") else []
    for call in message.get("tool_calls") or []:
        try:
            args = json.loads(call["function"].get("arguments") or "{}")
        except json.JSONDecodeError:
            args = {}                                   # the gateway will report what is missing
        block = {"type": "tool_use", "id": call.get("id") or "call_" + uuid.uuid4().hex[:12],
                 "name": call["function"]["name"], "input": args}
        if call.get("extra_content"):
            block["extra_content"] = call["extra_content"]
        blocks.append(block)
    return blocks or [{"type": "text", "text": "(The model returned nothing. Please rephrase.)"}]


class GeminiLLM:
    def __init__(self, model: str | None = None, sleep=time.sleep):
        self.key = os.environ.get("GEMINI_API_KEY")
        if not self.key:
            raise SystemExit("GEMINI_API_KEY is not set. Add it to the .env file.")
        self.model = model or os.getenv("GEMINI_MODEL") or "gemini-3.8-flash"
        self.sleep = sleep

    def _post(self, payload: dict) -> dict:
        req = urllib.request.Request(URL, data=json.dumps(payload).encode(), method="POST", headers={
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        with urllib.request.urlopen(req, timeout=90) as resp:
            return json.loads(resp.read())

    def complete(self, system, messages, tools) -> list[dict]:
        payload = {"model": self.model, "messages": to_openai(system, messages)}
        if tools:
            payload["tools"] = [{"type": "function", "function": {
                "name": t["name"], "description": t["description"],
                "parameters": clean_schema(t["input_schema"])}} for t in tools]
        for wait in (5, 15, 30, 60, None):              # free tiers rate-limit often
            try:
                return from_openai(self._post(payload)["choices"][0]["message"])
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 503) or wait is None:
                    raise SystemExit(f"Gemini API error {e.code}: {e.read().decode()[:600]}") from e
                print(f"  (Gemini returned {e.code}; retrying in {wait}s)")
                self.sleep(wait)
            except (urllib.error.URLError, TimeoutError) as e:
                raise SystemExit(f"Could not reach Gemini. Check your internet connection. ({e})") from e
