"""The only path to a real API. Deterministic policy lives here, not in the prompt."""
from __future__ import annotations

import difflib
import hashlib
import json
import time

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError

MAX_ITEMS, MAX_CHARS = 10, 4000


class APIError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _clean(schema):
    """Drop keywords that vary between spec dialects and would break local validation."""
    if isinstance(schema, list):
        return [_clean(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    return {k: _clean(v) for k, v in schema.items()
            if not (k in ("pattern", "format", "discriminator") and not isinstance(v, dict))}


def validate(schema: dict, args: dict) -> list[str]:
    try:
        errors = Draft202012Validator(_clean(schema)).iter_errors(args)
        out = [f"{'.'.join(map(str, e.absolute_path)) or '(root)'}: {e.message[:160]}" for e in errors]
    except SchemaError as e:
        return [f"tool schema is invalid, call blocked: {e.message[:120]}"]
    unknown = set(args) - set(schema.get("properties", {}))
    out += [f"unknown parameter '{u}'" for u in sorted(unknown)]
    return out[:5]


class Gateway:
    def __init__(self, registry, backend, store, allowed=None, retries: int = 2, sleep=time.sleep):
        self.registry, self.backend, self.store = registry, backend, store
        self.allowed = allowed or (lambda user, tool: True)    # per-user RBAC hook
        self.retries, self.sleep = retries, sleep

    def preflight(self, user: str, name: str, args: dict, loaded: list[str]) -> dict | None:
        """Checks that need no network. Returns an error for the model, or None."""
        tool = self.registry.get(name)
        if tool is None or name not in loaded:
            close = difflib.get_close_matches(name, self.registry.tools, n=3)
            return {"error": "unknown_or_unloaded_tool", "did_you_mean": close,
                    "hint": "Call search_tools first."}
        if not self.allowed(user, tool):
            return {"error": "forbidden", "hint": "This user may not call this tool. Do not retry."}
        problems = validate(tool.input_schema, args)
        if problems:
            return {"error": "invalid_arguments", "problems": problems,
                    "hint": "Fix these fields. Ask the user for values you do not have."}
        return None

    def execute(self, user: str, thread: str, call_id: str, name: str, args: dict) -> dict:
        tool = self.registry.get(name)
        write = tool.risk != "read"
        key = hashlib.sha256(f"{user}|{thread}|{call_id}|{name}".encode()).hexdigest()[:32]
        if write:
            earlier = self.store.claim(key)
            if earlier:
                status, result = earlier
                return result if status == "ok" else {"error": "outcome_unknown",
                                                      "hint": "Verify with a read before retrying."}
        headers = {tool.idempotency_header: key} if tool.idempotency_header else {}
        # Reads are safe to repeat. Writes only if the API itself de-duplicates them.
        attempts = 1 + (self.retries if not write or tool.idempotency_header else 0)
        for attempt in range(attempts):
            try:
                result = self.backend.call(tool, args, headers)
                break
            except (APIError, TimeoutError, ConnectionError) as e:
                status = getattr(e, "status", None)
                transient = status is None or status == 429 or status >= 500
                if transient and attempt + 1 < attempts:
                    self.sleep(0.5 * 2 ** attempt)
                    continue
                unknown = write and transient and status != 429
                if write:
                    self.store.settle(key, "unknown" if unknown else "failed")
                out = {"error": "outcome_unknown" if unknown else "api_error",
                       "status": status, "message": str(e)[:300]}
                if unknown:
                    out["hint"] = "The action may have happened. Verify with a read; do not repeat it."
                self.store.log(user, thread, name, args, out["error"], str(e))
                return out
            except Exception as e:          # bug or bad input: never crash the turn
                if write:
                    self.store.settle(key, "unknown")
                self.store.log(user, thread, name, args, "internal_error", str(e))
                return {"error": "outcome_unknown" if write else "internal_error",
                        "message": str(e)[:300]}
        result = self.shrink(user, result)
        if write:
            self.store.settle(key, "ok", result)
        self.store.log(user, thread, name, args, "ok")
        return result

    def shrink(self, user: str, result):
        """Keep big payloads out of the context window; the model can page through them."""
        if len(json.dumps(result)) <= MAX_CHARS:
            return result
        ref = self.store.put_blob(user, result)
        if isinstance(result, dict):
            preview = {k: v[:MAX_ITEMS] if isinstance(v, list) else v for k, v in result.items()}
            counts = {k: len(v) for k, v in result.items() if isinstance(v, list)}
        else:
            preview, counts = result[:MAX_ITEMS], {"items": len(result)}
        return {"truncated": True, "ref": ref, "total_counts": counts,
                "preview": json.dumps(preview)[:MAX_CHARS],
                "hint": "Use read_result for more. Never total a truncated list yourself."}
