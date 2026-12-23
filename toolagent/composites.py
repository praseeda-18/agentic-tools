"""Composite tools: fixed multi-call sequences done in code instead of by the model.

Totals and pagination must be exact, so they never go through the LLM.
"""
from __future__ import annotations

import datetime as dt
from decimal import Decimal

from .registry import ToolSpec


def _spec(name, domain, summary, description, props, required):
    return ToolSpec(name=name, service="paypal", domain=domain, summary=summary,
                    description=description, method="GET", path=f"composite:{name}",
                    input_schema={"type": "object", "properties": props, "required": required})


SPECS = [
    _spec("paypal__composite__sales_summary", "reporting",
          "Total sales volume between two dates",
          "Sales, revenue, earnings for a period such as last month. Reads all pages and sums "
          "successful incoming payments per currency. Maximum 31 days.",
          {"start_date": {"type": "string", "description": "YYYY-MM-DD"},
           "end_date": {"type": "string", "description": "YYYY-MM-DD"}},
          ["start_date", "end_date"]),
    _spec("paypal__composite__find_disputes", "customer_disputes",
          "Find disputes for one of your customers",
          "Open dispute or chargeback from a particular user or buyer. Lists disputes, then reads "
          "each one, because the list API has no buyer filter.",
          {"customer": {"type": "string", "description": "your customer id or buyer name"},
           "open_only": {"type": "boolean"}}, ["customer"]),
]


class CompositeBackend:
    def __init__(self, inner, registry):
        self.inner, self.registry = inner, registry

    def _op(self, method, path, args):
        tool = next(t for t in self.registry.tools.values() if t.method == method and t.path == path)
        return self.inner.call(tool, args, {})

    def call(self, tool, args, headers):
        if tool.name == "paypal__composite__sales_summary":
            return self.sales_summary(**args)
        if tool.name == "paypal__composite__find_disputes":
            return self.find_disputes(**args)
        return self.inner.call(tool, args, headers)

    def sales_summary(self, start_date: str, end_date: str):
        for d in (start_date, end_date):
            dt.date.fromisoformat(d)
        totals, count, page = {}, 0, 1
        while True:
            data = self._op("GET", "/v1/reporting/transactions", {
                "start_date": start_date + "T00:00:00Z", "end_date": end_date + "T23:59:59Z",
                "page_size": 100, "page": page})
            for row in data.get("transaction_details", []):
                info = row["transaction_info"]
                amount = info["transaction_amount"]
                value = Decimal(amount["value"])
                if info.get("transaction_status") == "S" and value > 0:
                    totals[amount["currency_code"]] = totals.get(amount["currency_code"], 0) + value
                    count += 1
            if page >= data.get("total_pages", 1):
                break
            page += 1
        return {"period": [start_date, end_date], "payments": count, "pages_read": page,
                "gross_by_currency": {k: str(v) for k, v in totals.items()},
                "basis": "successful positive transactions, before fees and refunds"}

    def find_disputes(self, customer: str, open_only: bool = True):
        matches, token, scanned = [], None, 0
        for _ in range(10):                       # bounded scan
            data = self._op("GET", "/v1/customer/disputes",
                            {"next_page_token": token} if token else {})
            for item in data.get("items", []):
                if open_only and item.get("status") == "RESOLVED":
                    continue
                detail = self._op("GET", "/v1/customer/disputes/{id}", {"id": item["dispute_id"]})
                scanned += 1
                people = [v for t in detail.get("disputed_transactions", [])
                          for v in (t.get("custom"), t.get("buyer", {}).get("name"),
                                    t.get("invoice_number"))]
                if customer.lower() in [str(p).lower() for p in people if p]:
                    matches.append(detail)
            token = next((l["href"].split("next_page_token=")[-1] for l in data.get("links", [])
                          if l.get("rel") == "next"), None)
            if not token:
                break
        return {"customer": customer, "disputes": matches, "scanned": scanned,
                "complete": token is None}
