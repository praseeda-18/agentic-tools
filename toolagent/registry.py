"""Tool registry: compiles OpenAPI specs / Postman collections into ToolSpecs.

Adding a service means adding a file, not writing agent code.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

HTTP_METHODS = ("get", "post", "put", "patch", "delete")
# POSTs that only read. Everything else that is not a GET is treated as a write.
READ_POSTS = ("search-invoices", "generate-next-invoice-number", "verify-webhook-signature",
              "find-eligible-methods")
# Writes that move money or cannot be undone (stricter approval wording).
HIGH_RISK = ("refund", "capture", "payout", "accept", "cancel", "delete", "void", "send",
             "authorize", "make-offer")


@dataclass
class ToolSpec:
    name: str                      # LLM-safe unique id: service__domain__operation
    service: str
    domain: str
    summary: str
    description: str
    method: str
    path: str
    input_schema: dict
    tags: list[str] = field(default_factory=list)
    idempotency_header: str | None = None   # only if the API declares one

    @property
    def risk(self) -> str:
        if self.method == "GET" or any(p in self.path for p in READ_POSTS):
            return "read"
        text = f"{self.name} {self.path}".lower().replace("_", "-")
        return "high" if any(w in text for w in HIGH_RISK) else "write"

    def llm_definition(self) -> dict:
        desc = f"[{self.service}/{self.domain}, {self.risk}] {self.summary}. {self.description}"
        return {"name": self.name, "description": desc[:600],
                "input_schema": compact_schema(self.input_schema)}

    def card(self) -> str:
        """Text that gets indexed for retrieval."""
        params = " ".join(self.input_schema.get("properties", {}))
        body = self.input_schema.get("properties", {}).get("body", {})
        params += " " + " ".join(body.get("properties", {}))
        words = f"{self.name} {self.path}".replace("_", " ").replace("/", " ").replace("-", " ")
        return f"{self.summary} {self.summary} {words} {self.domain} {self.description} {' '.join(self.tags)} {params}"


def slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", text).strip("_").lower()


def strip_html(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text or "")).strip()


def resolve(node, doc, seen=()):
    """Inline local $refs; cycles collapse to a plain object. readOnly fields are dropped."""
    if isinstance(node, list):
        return [resolve(n, doc, seen) for n in node]
    if not isinstance(node, dict):
        return node
    if "$ref" in node:
        ref = node["$ref"]
        if ref in seen or len(seen) > 8 or not ref.startswith("#/"):
            return {"type": "object"}
        target = doc
        for part in ref[2:].split("/"):
            target = target.get(part.replace("~1", "/").replace("~0", "~"), {})
        return resolve(target, doc, seen + (ref,))
    out = {k: resolve(v, doc, seen) for k, v in node.items() if k not in ("example", "examples")}
    props = out.get("properties")
    if isinstance(props, dict):
        read_only = {k for k, v in props.items() if isinstance(v, dict) and v.get("readOnly")}
        out["properties"] = {k: v for k, v in props.items() if k not in read_only}
        if isinstance(out.get("required"), list):
            out["required"] = [r for r in out["required"] if r not in read_only]
    return out


def compact_schema(schema: dict, depth: int = 0) -> dict:
    """Smaller copy shown to the model. The gateway still validates against the full schema."""
    out = {}
    if "type" in schema:
        out["type"] = schema["type"]
    if "enum" in schema:
        out["enum"] = schema["enum"][:30]
    if schema.get("description"):
        out["description"] = strip_html(schema["description"])[:120]
    for combiner in ("allOf", "anyOf", "oneOf"):     # flatten: merge object properties
        for part in schema.get(combiner, []):
            merged = compact_schema(part, depth)
            out.setdefault("type", merged.get("type", "object"))
            out.setdefault("properties", {}).update(merged.get("properties", {}))
    if "properties" in schema and depth < 3:
        out.setdefault("properties", {}).update(
            {k: compact_schema(v, depth + 1) for k, v in schema["properties"].items()})
        if schema.get("required"):
            out["required"] = schema["required"]
    if "items" in schema and depth < 3:
        out["items"] = compact_schema(schema["items"], depth + 1)
    if depth == 0:
        out.setdefault("type", "object")
    return out


def load_openapi(path: str | Path, service: str) -> list[ToolSpec]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    domain = re.sub(r"_v\d+$", "", Path(path).stem)
    tools = []
    for route, item in doc.get("paths", {}).items():
        for method, op in item.items():
            if method not in HTTP_METHODS:
                continue
            props, required, idem = {}, [], None
            for p in item.get("parameters", []) + op.get("parameters", []):
                p = resolve(p, doc)
                if p.get("in") == "header":
                    if p.get("name", "").lower() in ("paypal-request-id", "idempotency-key"):
                        idem = p["name"]
                    continue
                if p.get("in") not in ("path", "query"):
                    continue
                props[p["name"]] = {**p.get("schema", {"type": "string"}),
                                    "description": p.get("description", "")}
                if p.get("required") or p["in"] == "path":
                    required.append(p["name"])
            body = resolve(op.get("requestBody", {}), doc)
            content = body.get("content", {})
            media = content.get("application/json") or content.get("application/x-www-form-urlencoded")
            if media:
                props["body"] = media.get("schema", {"type": "object"})
                if body.get("required"):
                    required.append("body")
            op_id = op.get("operationId") or f"{method}_{route}"
            full = f"{service}__{slug(domain)}__{slug(op_id)}"
            name = full if len(full) <= 64 else f"{service}__{slug(op_id)}"[:64]
            tools.append(ToolSpec(
                name=name, service=service, domain=domain,
                summary=strip_html(op.get("summary") or op_id)[:150],
                description=strip_html(op.get("description", ""))[:500],
                method=method.upper(), path=route,
                input_schema={"type": "object", "properties": props, "required": required},
                tags=op.get("tags", []), idempotency_header=idem))
    return tools


def load_postman(path: str | Path, service: str) -> list[ToolSpec]:
    """Postman v2.1. Schemas are inferred from example bodies, so they are weaker than OpenAPI."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    tools: list[ToolSpec] = []

    def infer(value):
        if isinstance(value, dict):
            return {"type": "object", "properties": {k: infer(v) for k, v in value.items()}}
        if isinstance(value, list):
            return {"type": "array", "items": infer(value[0]) if value else {}}
        kinds = {bool: "boolean", int: "number", float: "number", str: "string"}
        return {"type": kinds[type(value)]} if type(value) in kinds else {}

    def walk(items, folder):
        for item in items:
            if "item" in item:
                walk(item["item"], item["name"])
                continue
            req = item["request"]
            url = req["url"] if isinstance(req["url"], str) else req["url"].get("raw", "")
            route = re.sub(r"^(\{\{[^}]+\}\}|https?://[^/]+)", "", url.split("?")[0])
            route = re.sub(r"(?<!\{):(\w+)|\{\{(\w+)\}\}", lambda m: "{%s}" % (m[1] or m[2]), route)
            props = {v: {"type": "string"} for v in re.findall(r"\{(\w+)\}", route)}
            required = list(props)
            if not isinstance(req["url"], str):
                for q in req["url"].get("query", []):
                    props[q["key"]] = {"type": "string", "description": q.get("description") or ""}
            try:
                props["body"] = infer(json.loads(req.get("body", {}).get("raw", "")))
            except (json.JSONDecodeError, TypeError):
                pass
            tools.append(ToolSpec(
                name=f"{service}__{slug(folder)}__{slug(item['name'])}"[:64],
                service=service, domain=slug(folder), summary=item["name"],
                description=strip_html(str(req.get("description") or ""))[:500],
                method=req["method"], path=route,
                input_schema={"type": "object", "properties": props, "required": required}))

    walk(doc["item"], service)
    return tools


class Registry:
    def __init__(self, tools: list[ToolSpec]):
        self.tools: dict[str, ToolSpec] = {}
        for t in tools:
            name, n = t.name, 2
            while name in self.tools:
                name, n = f"{t.name[:60]}_{n}", n + 1
            t.name = name
            self.tools[name] = t

    def __len__(self):
        return len(self.tools)

    def get(self, name: str) -> ToolSpec | None:
        return self.tools.get(name)

    @classmethod
    def from_dir(cls, directory: str | Path, service: str) -> "Registry":
        return cls([t for f in sorted(Path(directory).glob("*.json")) for t in load_openapi(f, service)])
