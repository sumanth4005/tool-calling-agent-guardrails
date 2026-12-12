"""Tools the agent can call, with argument schemas. Backend data is fictional."""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable

ORDERS = {
    "A1001": {"item": "wireless headphones", "price": 89.99, "status": "delivered", "tracking": "1Z999A1", "days_since_delivery": 12},
    "A1002": {"item": "office chair", "price": 249.00, "status": "shipped", "tracking": "1Z999B2", "days_since_delivery": None},
    "A1003": {"item": "USB-C cable", "price": 12.50, "status": "delivered", "tracking": "1Z999C3", "days_since_delivery": 45},
    "A1004": {"item": "standing desk", "price": 499.00, "status": "processing", "tracking": None, "days_since_delivery": None},
    "A1005": {"item": "keyboard", "price": 59.00, "status": "delivered", "tracking": "1Z999E5", "days_since_delivery": 3},
}
TRACKING = {"1Z999A1": "Delivered Dec 1", "1Z999B2": "In transit, arriving Dec 15", "1Z999C3": "Delivered Oct 29",
            "1Z999E5": "Delivered Dec 10"}


class ToolError(Exception):
    """Transient failure (timeout, 5xx). Safe to retry."""


@dataclass
class Tool:
    name: str
    description: str
    params: dict[str, type]
    fn: Callable[..., Any]
    side_effect: bool = False
    failure_rate: float = 0.0

    def call(self, rng: random.Random, **kwargs):
        if rng.random() < self.failure_rate:
            raise ToolError(f"{self.name} timed out")
        return self.fn(**kwargs)

    def schema(self) -> dict:
        """OpenAI/Anthropic-style JSON schema for function calling."""
        jt = {str: "string", float: "number", int: "integer", bool: "boolean"}
        return {"name": self.name, "description": self.description,
                "parameters": {"type": "object", "required": list(self.params),
                               "properties": {k: {"type": jt[v]} for k, v in self.params.items()}}}


def lookup_order(order_id: str):
    o = ORDERS.get(order_id.upper())
    if not o:
        return {"error": f"order {order_id} not found"}
    return {"order_id": order_id.upper(), **o}


def track_package(tracking_number: str):
    return {"tracking_number": tracking_number, "status": TRACKING.get(tracking_number, "unknown tracking number")}


def refund_quote(order_id: str):
    o = ORDERS.get(order_id.upper())
    if not o:
        return {"error": f"order {order_id} not found"}
    d = o["days_since_delivery"]
    if o["status"] != "delivered":
        return {"eligible": False, "reason": "order not delivered yet"}
    if d > 30:
        return {"eligible": False, "reason": "outside 30-day return window"}
    return {"eligible": True, "amount": o["price"]}


def create_ticket(summary: str, priority: str):
    return {"ticket_id": f"T-{abs(hash(summary)) % 10000:04d}", "priority": priority}


def build_tools(failure_rate: float = 0.0) -> dict[str, Tool]:
    return {t.name: t for t in [
        Tool("lookup_order", "Get an order's item, price and status", {"order_id": str}, lookup_order, failure_rate=failure_rate),
        Tool("track_package", "Get shipping status for a tracking number", {"tracking_number": str}, track_package, failure_rate=failure_rate),
        Tool("refund_quote", "Check refund eligibility and amount", {"order_id": str}, refund_quote, failure_rate=failure_rate),
        Tool("create_ticket", "Open a support ticket for a human agent", {"summary": str, "priority": str}, create_ticket,
             side_effect=True, failure_rate=failure_rate),
    ]}
