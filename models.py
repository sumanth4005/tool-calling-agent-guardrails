"""Model adapters.

`ScriptedPlanner` is a deterministic stand-in for an LLM with function calling: it reads the
task and the tool results so far and emits the next step as JSON. It lets the agent's
resilience logic be tested reproducibly without an API key.

`FaultyModel` wraps any model and injects the failure modes real LLMs show in production:
malformed JSON, hallucinated tool names, missing arguments and wrong argument types.

A real model only needs the same signature: `(task, history, tool_schemas) -> str`.
"""
from __future__ import annotations

import json
import random
import re


def _order_id(text: str):
    m = re.search(r"\b([Aa]\d{4})\b", text)
    return m.group(1).upper() if m else None


class ScriptedPlanner:
    name = "scripted-planner"

    def __call__(self, task: str, history: list[dict], tool_schemas: list[dict]) -> str:
        t = task.lower()
        oid = _order_id(task)
        done = {h["tool"]: h["result"] for h in history if "result" in h}

        if oid is None:
            if "create_ticket" not in done:
                return json.dumps({"tool": "create_ticket", "args": {"summary": task[:80], "priority": "normal"}})
            return json.dumps({"final": f"I couldn't find an order number, so I opened ticket "
                                        f"{done['create_ticket']['ticket_id']} for a support agent."})

        if "lookup_order" not in done:
            return json.dumps({"tool": "lookup_order", "args": {"order_id": oid}})
        order = done["lookup_order"]
        if "error" in order:
            return json.dumps({"final": f"I couldn't find order {oid}. Please check the number."})

        if any(w in t for w in ["where", "track", "arrive", "shipping"]):
            if order.get("tracking") is None:
                return json.dumps({"final": f"Order {oid} ({order['item']}) is still {order['status']} and hasn't shipped yet."})
            if "track_package" not in done:
                return json.dumps({"tool": "track_package", "args": {"tracking_number": order["tracking"]}})
            return json.dumps({"final": f"Order {oid} ({order['item']}): {done['track_package']['status']}."})

        if "refund" in t or "return" in t:
            if "refund_quote" not in done:
                return json.dumps({"tool": "refund_quote", "args": {"order_id": oid}})
            q = done["refund_quote"]
            if not q["eligible"]:
                return json.dumps({"final": f"Order {oid} isn't eligible for a refund: {q['reason']}."})
            return json.dumps({"final": f"Order {oid} is eligible for a refund of ${q['amount']:.2f}."})

        return json.dumps({"final": f"Order {oid} ({order['item']}, ${order['price']:.2f}) is {order['status']}."})


class FaultyModel:
    """Injects realistic LLM output failures with probability `p` per call."""

    def __init__(self, model, p: float, seed: int = 0):
        self.model, self.p, self.rng = model, p, random.Random(seed)
        self.name = f"{model.name}+faults({p})"

    def __call__(self, task, history, tool_schemas) -> str:
        out = self.model(task, history, tool_schemas)
        if self.rng.random() >= self.p:
            return out
        kind = self.rng.choice(["malformed", "bad_tool", "missing_arg", "wrong_type"])
        data = json.loads(out)
        if kind == "malformed":
            return out[:-2] + " (truncated"
        if "tool" not in data:
            return "Sure! Here is the answer: " + out[:-1]
        if kind == "bad_tool":
            data["tool"] = data["tool"].replace("_", "") + "_v2"
        elif kind == "missing_arg":
            data["args"] = {}
        else:
            k = next(iter(data["args"]))
            data["args"][k] = 12345
        return json.dumps(data)


AGENT_PROMPT = """You are a customer-support agent. Use the tools to answer the customer's request.
Respond with ONLY one JSON object, either a tool call:
  {{"tool": "<tool name>", "args": {{...}}}}
or, when you have enough information, the final answer:
  {{"final": "<short answer for the customer>"}}
If there is no order number, open a support ticket with create_ticket, then give the final answer.

Tools (JSON schema):
{tools}

Customer request: {task}

Steps so far (tool results and errors):
{history}
"""


class LLMPlanner:
    """Wraps a real model (`complete(prompt) -> str`, e.g. llm_providers.GeminiLLM) as a planner."""

    def __init__(self, complete):
        self.complete = complete
        self.name = getattr(complete, "name", "llm")

    def __call__(self, task, history, tool_schemas) -> str:
        return self.complete(AGENT_PROMPT.format(
            tools=json.dumps(tool_schemas, indent=1), task=task,
            history=json.dumps(history, indent=1) if history else "(none yet)"))
