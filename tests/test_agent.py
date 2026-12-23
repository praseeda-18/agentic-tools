import datetime as dt
from pathlib import Path

from toolagent.app import App
from toolagent.cli import chat
from toolagent.gateway import APIError
from toolagent.graph import build_graph
from toolagent.llm import ScriptedLLM, say, use
from toolagent.registry import load_postman

TODAY = dt.date(2026, 12, 23)
SEND = "paypal__invoicing__invoices_send"
CREATE = "paypal__invoicing__invoices_create"


def make(llm=None, **kw):
    return App(llm or ScriptedLLM(TODAY), today=TODAY, **kw)


def ask(app, text, approve=lambda p: True, thread="t1"):
    return chat(build_graph(app), {"configurable": {"thread_id": thread}}, [], text, "u1", approve)


def test_catalog_and_risk():
    app = make()
    assert len(app.registry) == 117
    assert app.registry.get(SEND).risk == "high"
    assert app.registry.get("paypal__invoicing__invoices_search_invoices").risk == "read"


def test_invoice_writes_once_after_approval():
    app, asked = make(), []
    reply, _ = ask(app, "Send an invoice for $50 to jane@example.com", lambda p: not asked.append(p))
    assert [c[0] for c in app.backend.calls] == [CREATE, SEND] and len(asked) == 2
    assert "was sent" in reply


def test_rejection_calls_nothing():
    app = make()
    ask(app, "Send an invoice for $50 to jane@example.com", lambda p: False)
    assert app.backend.calls == []


def test_sales_summary_reads_every_page():
    app = make()
    reply, _ = ask(app, "What was my total sales volume last month?")
    assert "4520.00" in reply and "130 payments" in reply and len(app.backend.calls) == 2


def test_dispute_lookup_by_customer():
    reply, _ = ask(make(), "Is there a dispute open from user_123?")
    assert "PP-D-1001" in reply


def test_guardrails():
    app = make(allowed=lambda user, tool: tool.risk == "read")
    check = app.gateway.preflight
    assert check("u1", "paypal__made_up", {}, [])["error"] == "unknown_or_unloaded_tool"
    assert check("u1", SEND, {"invoice_id": "x"}, [SEND])["error"] == "forbidden"
    detail = "paypal__invoicing__invoices_get"
    assert check("u1", detail, {"wrong": 1}, [detail])["error"] == "invalid_arguments"


class Flaky:
    def __init__(self):
        self.n = 0

    def call(self, tool, args, headers):
        self.n += 1
        raise APIError(503, "unavailable")


def test_retry_policy_depends_on_idempotency():
    cases = [("paypal__invoicing__invoices_list", {}, 3, "api_error"),
             (SEND, {"invoice_id": "x"}, 1, "outcome_unknown"),          # no request-id header
             ("paypal__payments_payment__captures_refund", {"capture_id": "c"}, 3, "outcome_unknown")]
    for name, args, attempts, error in cases:
        backend = Flaky()
        app = make(backend=backend)
        app.gateway.sleep = lambda s: None
        out = app.gateway.execute("u1", "t", "call1", name, args)
        assert (backend.n, out["error"]) == (attempts, error), name


def test_duplicate_write_is_not_repeated():
    app = make()
    body = {"body": {"detail": {"currency_code": "USD"}}}
    first = app.gateway.execute("u1", "t", "c1", CREATE, body)
    assert app.gateway.execute("u1", "t", "c1", CREATE, body) == first
    assert len(app.backend.calls) == 1


def test_large_results_leave_the_context():
    app = make()
    out = app.gateway.shrink("u1", {"items": [{"id": i, "note": "x" * 200} for i in range(100)]})
    assert out["total_counts"] == {"items": 100}
    assert app.store.get_blob("u1", out["ref"]) and app.store.get_blob("u2", out["ref"]) is None


class Loop:
    def complete(self, system, messages, tools):
        return use("system_search", scope="requests")


def test_step_limit():
    reply, messages = ask(make(Loop()), "hi")
    assert "too many steps" in reply and len(messages) < 25


class Discover:
    """Starts with a vague message, then has to search for the tool."""
    def __init__(self):
        self.seen = []

    def complete(self, system, messages, tools):
        self.seen.append({t["name"] for t in tools})
        return use("search_tools", query="list webhooks") if len(self.seen) == 1 else say("ok")


def test_search_tools_loads_schemas():
    llm = Discover()
    ask(make(llm), "hello")
    assert "paypal__notifications_webhooks__webhooks_list" in llm.seen[1] - llm.seen[0]


def test_postman_loader():
    tool = load_postman(Path(__file__).parent / "sample.postman_collection.json", "paypal")[0]
    assert tool.path == "/v2/invoicing/invoices/{invoice_id}/send" and tool.risk == "high"
    assert "subject" in tool.input_schema["properties"]["body"]["properties"]
