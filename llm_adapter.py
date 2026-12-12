"""Real-model adapter: any OpenAI-compatible chat-completions API with function calling.

Works with OpenAI, Azure OpenAI, Groq, Together, or a local Ollama / vLLM server by setting
LLM_BASE_URL. The adapter turns the model's native tool call into the agent's step format
({"tool", "args"} or {"final"}), so validation, retries, fallback and guardrails in agent.py
apply unchanged.

    export LLM_API_KEY=...            # required for hosted APIs
    export LLM_MODEL=gpt-4o-mini      # any model that supports tools
    export LLM_BASE_URL=https://api.openai.com/v1   # default
    python run_live.py
"""
from __future__ import annotations

import json
import os
import urllib.request

SYSTEM = ("You are a customer-support agent. Use the tools to look up facts; never guess order details. "
          "Call one tool at a time. When you have the answer, reply to the customer in one or two sentences.")


def to_messages(task: str, history: list[dict]) -> list[dict]:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": task}]
    for i, h in enumerate(history):
        if "tool" in h and "result" in h:
            cid = f"call_{i}"
            msgs.append({"role": "assistant", "content": None, "tool_calls": [
                {"id": cid, "type": "function", "function": {"name": h["tool"], "arguments": json.dumps(h["args"])}}]})
            msgs.append({"role": "tool", "tool_call_id": cid, "content": json.dumps(h["result"])})
        elif "error" in h:
            msgs.append({"role": "user", "content": f"Your last step was invalid: {h['error']}. Try again."})
    return msgs


def parse_response(resp: dict) -> str:
    """Convert an OpenAI-style response into the agent's JSON step."""
    msg = resp["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    if calls:
        fn = calls[0]["function"]
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except json.JSONDecodeError:
            return fn.get("arguments") or ""  # let the agent's validator reject it and retry
        return json.dumps({"tool": fn["name"], "args": args})
    return json.dumps({"final": msg.get("content") or ""})


class OpenAICompatibleModel:
    def __init__(self, model: str | None = None, base_url: str | None = None, api_key: str | None = None,
                 timeout: float = 30.0, transport=None):
        self.model = model or os.getenv("LLM_MODEL", "gpt-4o-mini")
        self.base_url = (base_url or os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.api_key = api_key or os.getenv("LLM_API_KEY", "")
        self.timeout = timeout
        self.transport = transport or self._post
        self.name = self.model

    def _post(self, url: str, payload: dict, headers: dict) -> dict:
        req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def __call__(self, task: str, history: list[dict], tool_schemas: list[dict]) -> str:
        payload = {"model": self.model, "temperature": 0, "messages": to_messages(task, history),
                   "tools": [{"type": "function", "function": s} for s in tool_schemas]}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return parse_response(self.transport(f"{self.base_url}/chat/completions", payload, headers))
