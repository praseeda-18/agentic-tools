"""MockPayPal (stateful fixtures, no credentials) and a thin PayPal sandbox HTTP backend."""
from __future__ import annotations

import base64
import datetime as dt
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request

from .gateway import APIError


class MockPayPal:
    def __init__(self, today: dt.date | None = None):
        self.today = today or dt.date.today()
        first = self.today.replace(day=1)
        last_month = first - dt.timedelta(days=1)
        stamp = last_month.strftime("%Y-%m")
        self.transactions = [
            {"transaction_info": {"transaction_id": f"TXN{i:04d}", "transaction_status": "S",
             "transaction_initiation_date": f"{stamp}-{1 + i % 27:02d}T10:00:00Z",
             "transaction_amount": {"currency_code": "USD", "value": f"{20 + i % 7 * 5}.00"}}}
            for i in range(130)]
        self.disputes = [
            {"dispute_id": "PP-D-1001", "status": "WAITING_FOR_SELLER_RESPONSE",
             "reason": "MERCHANDISE_OR_SERVICE_NOT_RECEIVED",
             "dispute_amount": {"currency_code": "USD", "value": "45.00"},
             "disputed_transactions": [{"custom": "user_123", "buyer": {"name": "Asha R"}}]},
            {"dispute_id": "PP-D-1002", "status": "RESOLVED", "reason": "UNAUTHORISED",
             "dispute_amount": {"currency_code": "USD", "value": "12.00"},
             "disputed_transactions": [{"custom": "user_999", "buyer": {"name": "Sam K"}}]}]
        self.invoices: dict[str, dict] = {}
        self.calls: list[tuple] = []

    def call(self, tool, args: dict, headers: dict):
        self.calls.append((tool.name, args, headers))
        route = (tool.method, tool.path)
        if route == ("GET", "/v1/reporting/transactions"):
            lo, hi = args["start_date"][:10], args["end_date"][:10]
            if (dt.date.fromisoformat(hi) - dt.date.fromisoformat(lo)).days > 31:
                raise APIError(400, "date range exceeds 31 days")
            rows = [t for t in self.transactions
                    if lo <= t["transaction_info"]["transaction_initiation_date"][:10] <= hi]
            size, page = int(args.get("page_size", 100)), int(args.get("page", 1))
            return {"transaction_details": rows[(page - 1) * size:page * size],
                    "total_items": len(rows), "total_pages": -(-len(rows) // size)}
        if route == ("GET", "/v1/customer/disputes"):
            keys = ("dispute_id", "status", "reason", "dispute_amount")   # summary: no buyer fields
            return {"items": [{k: d[k] for k in keys} for d in self.disputes]}
        if route == ("GET", "/v1/customer/disputes/{id}"):
            for d in self.disputes:
                if d["dispute_id"] == args["id"]:
                    return d
            raise APIError(404, "dispute not found")
        if route == ("POST", "/v2/invoicing/invoices"):
            inv_id = f"INV2-{len(self.invoices) + 1:04d}"
            self.invoices[inv_id] = {**args["body"], "id": inv_id, "status": "DRAFT"}
            return {"id": inv_id, "status": "DRAFT"}
        if route == ("POST", "/v2/invoicing/invoices/{invoice_id}/send"):
            inv = self.invoices.get(args["invoice_id"])
            if not inv:
                raise APIError(404, "invoice not found")
            inv["status"] = "SENT"
            return {"id": inv["id"], "status": "SENT"}
        return {"mock": True, "operation": tool.name, "note": "No fixture for this endpoint."}


class PayPalSandbox:
    """Needs PAYPAL_CLIENT_ID / PAYPAL_CLIENT_SECRET."""
    BASE = "https://api-m.sandbox.paypal.com"

    def __init__(self):
        self.token = None

    def _send(self, method, url, headers, data=None):
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read() or "{}")
        except urllib.error.HTTPError as e:
            raise APIError(e.code, e.read().decode()[:300]) from e
        except urllib.error.URLError as e:
            raise ConnectionError(str(e.reason)) from e

    def call(self, tool, args: dict, headers: dict):
        if not self.token:
            raw = f"{os.environ['PAYPAL_CLIENT_ID']}:{os.environ['PAYPAL_CLIENT_SECRET']}"
            auth = {"Authorization": "Basic " + base64.b64encode(raw.encode()).decode()}
            self.token = self._send("POST", self.BASE + "/v1/oauth2/token", auth,
                                    b"grant_type=client_credentials")["access_token"]
        path = re.sub(r"\{(\w+)\}", lambda m: urllib.parse.quote(str(args[m[1]]), safe=""), tool.path)
        query = {k: v for k, v in args.items() if k != "body" and "{%s}" % k not in tool.path}
        url = self.BASE + path + ("?" + urllib.parse.urlencode(query) if query else "")
        head = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json", **headers}
        body = json.dumps(args["body"]).encode() if "body" in args else None
        return self._send(tool.method, url, head, body)
