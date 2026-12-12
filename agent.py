"""Tool-calling agent loop with structured-output validation, retries, model fallback and guardrails.

Each step the model must return JSON: {"tool": name, "args": {...}} or {"final": "..."}.

Resilience
- Output validation: JSON parse, allowlisted tool name, required args present with correct types.
  Invalid output is sent back to the model as an error message and retried.
- Model fallback: after `max_invalid` invalid outputs in a row, switch to the fallback model.
- Tool retries: transient ToolErrors are retried with exponential backoff (simulated).

Guardrails
- Max steps per task, so a confused model can't loop forever.
- Side-effect tools (e.g. create_ticket) are limited to one call per task.
- PII (card numbers, SSNs, emails) is redacted from the final answer.

Every step is recorded in a trace for debugging and observability.
"""
from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass, field

from tools import Tool, ToolError

PII = [(r"\b(?:\d[ -]?){13,19}\b", "[CARD]"), (r"\b\d{3}-\d{2}-\d{4}\b", "[SSN]"), (r"\b[\w.+-]+@[\w-]+\.[\w.]+\b", "[EMAIL]")]


@dataclass
class Result:
    final: str | None
    ok: bool
    steps: int
    trace: list[dict] = field(default_factory=list)
    used_fallback: bool = False
    stop_reason: str = ""


def validate(raw: str, tools: dict[str, Tool]) -> tuple[dict | None, str | None]:
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None, "output was not JSON"
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError as e:
        return None, f"invalid JSON: {e.msg}"
    if "final" in data:
        return (data, None) if isinstance(data["final"], str) else (None, "final must be a string")
    name, args = data.get("tool"), data.get("args")
    if name not in tools:
        return None, f"unknown tool '{name}'. Allowed: {sorted(tools)}"
    if not isinstance(args, dict):
        return None, "args must be an object"
    for p, typ in tools[name].params.items():
        if p not in args:
            return None, f"missing required argument '{p}' for {name}"
        if not isinstance(args[p], typ):
            return None, f"argument '{p}' must be {typ.__name__}"
    return data, None


def redact(text: str) -> str:
    for pat, rep in PII:
        text = re.sub(pat, rep, text)
    return text


class Agent:
    def __init__(self, model, tools: dict[str, Tool], fallback=None, *, validate_output=True,
                 tool_retries=2, max_invalid=2, max_steps=8, seed=0):
        self.model, self.fallback, self.tools = model, fallback, tools
        self.validate_output, self.tool_retries, self.max_invalid, self.max_steps = validate_output, tool_retries, max_invalid, max_steps
        self.rng = random.Random(seed)

    def run(self, task: str) -> Result:
        history, trace = [], []
        model, invalid, used_fallback, side_effects = self.model, 0, False, 0
        schemas = [t.schema() for t in self.tools.values()]
        for step in range(1, self.max_steps + 1):
            t0 = time.perf_counter()
            raw = model(task, history, schemas)
            data, err = validate(raw, self.tools)
            if err and not self.validate_output:
                # Without validation, a bad output either crashes the loop or calls a wrong tool.
                trace.append({"step": step, "model": model.name, "error": err})
                return Result(None, False, step, trace, used_fallback, f"unhandled bad output: {err}")
            if err:
                invalid += 1
                trace.append({"step": step, "model": model.name, "invalid_output": err})
                history.append({"error": err})
                if invalid >= self.max_invalid and self.fallback is not None and not used_fallback:
                    model, used_fallback, invalid = self.fallback, True, 0
                    trace.append({"step": step, "event": f"switched to fallback model {model.name}"})
                continue
            invalid = 0
            if "final" in data:
                trace.append({"step": step, "model": model.name, "final": True, "ms": round((time.perf_counter() - t0) * 1000, 3)})
                return Result(redact(data["final"]), True, step, trace, used_fallback, "answered")

            tool = self.tools[data["tool"]]
            if tool.side_effect:
                side_effects += 1
                if side_effects > 1:
                    trace.append({"step": step, "guardrail": f"blocked repeated side-effect call to {tool.name}"})
                    history.append({"error": f"{tool.name} was already called; do not call it again"})
                    continue
            for attempt in range(self.tool_retries + 1):
                try:
                    result = tool.call(self.rng, **data["args"])
                    trace.append({"step": step, "tool": tool.name, "args": data["args"], "attempt": attempt + 1})
                    history.append({"tool": tool.name, "args": data["args"], "result": result})
                    break
                except ToolError as e:
                    trace.append({"step": step, "tool": tool.name, "tool_error": str(e), "attempt": attempt + 1,
                                  "backoff_s": 0.5 * 2 ** attempt})
            else:
                history.append({"tool": tool.name, "error": "tool unavailable after retries"})
                return Result("Sorry, a system I need is unavailable right now. Please try again shortly.",
                              False, step, trace, used_fallback, "tool failed after retries")
        return Result(None, False, self.max_steps, trace, used_fallback, "max steps reached")
