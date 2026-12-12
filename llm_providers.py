"""Real LLM providers behind one tiny interface: `complete(prompt) -> str`.

- GeminiLLM:  Google Gemini REST API (set GEMINI_API_KEY; optional GEMINI_MODEL).
- OpenAICompatibleLLM: any OpenAI-compatible chat endpoint (OpenAI, Azure OpenAI, vLLM, Ollama...)
  (set OPENAI_API_KEY, optional OPENAI_BASE_URL).

Uses only the standard library so the repo keeps zero extra dependencies. Every call has a
timeout, a client-side rate limit (LLM_RPM, default 8 requests/minute for free tiers) and
retries with exponential backoff on rate limits (honouring Retry-After) and server errors.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

RETRY_STATUS = {429, 500, 502, 503, 504}


_last_call = [0.0]


def _throttle() -> None:
    """Stay under free-tier rate limits: at most LLM_RPM requests per minute (default 8; 0 = off)."""
    rpm = float(os.environ.get("LLM_RPM", "8"))
    if rpm <= 0:
        return
    wait = 60.0 / rpm - (time.time() - _last_call[0])
    if wait > 0:
        time.sleep(wait)
    _last_call[0] = time.time()


def _post(url: str, body: dict, headers: dict, timeout: float = 60, retries: int = 5,
          opener=urllib.request.urlopen) -> dict:
    data = json.dumps(body).encode()
    for attempt in range(retries + 1):
        _throttle()
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **headers})
        delay = min(60, 2 * 2 ** attempt)
        try:
            with opener(req, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_STATUS or attempt == retries:
                raise
            if e.code == 429:  # rate limited: honour Retry-After, otherwise back off longer
                ra = (e.headers or {}).get("Retry-After") if e.headers else None
                delay = float(ra) if ra and str(ra).isdigit() else min(60, 15 * 2 ** attempt)
                print(f"  rate limited, waiting {delay:.0f}s (attempt {attempt + 1}/{retries})")
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries:
                raise
        time.sleep(delay)
    raise RuntimeError("unreachable")


class GeminiLLM:
    def __init__(self, model: str | None = None, api_key: str | None = None, temperature: float = 0.0,
                 json_mode: bool = True, opener=urllib.request.urlopen):
        # Model names change over time: set GEMINI_MODEL to any model your key lists
        # (GET https://generativelanguage.googleapis.com/v1beta/models). Default: Google's latest Flash alias.
        model = model or os.environ.get("GEMINI_MODEL", "gemini-flash-latest")
        self.model, self.temperature, self.json_mode, self.opener = model, temperature, json_mode, opener
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError("Set GEMINI_API_KEY to use GeminiLLM")
        self.name = f"gemini:{model}"

    def __call__(self, prompt: str) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent"
        cfg = {"temperature": self.temperature}
        if self.json_mode:
            cfg["responseMimeType"] = "application/json"
        out = _post(url, {"contents": [{"role": "user", "parts": [{"text": prompt}]}], "generationConfig": cfg},
                    {"x-goog-api-key": self.api_key}, opener=self.opener)
        return out["candidates"][0]["content"]["parts"][0]["text"]


class OpenAICompatibleLLM:
    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None, base_url: str | None = None,
                 temperature: float = 0.0, json_mode: bool = True, opener=urllib.request.urlopen):
        self.model, self.temperature, self.json_mode, self.opener = model, temperature, json_mode, opener
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        if not self.api_key:
            raise RuntimeError("Set OPENAI_API_KEY to use OpenAICompatibleLLM")
        self.name = f"openai:{model}"

    def __call__(self, prompt: str) -> str:
        body = {"model": self.model, "temperature": self.temperature,
                "messages": [{"role": "user", "content": prompt}]}
        if self.json_mode:
            body["response_format"] = {"type": "json_object"}
        out = _post(f"{self.base_url}/chat/completions", body, {"Authorization": f"Bearer {self.api_key}"},
                    opener=self.opener)
        return out["choices"][0]["message"]["content"]


def from_env(provider: str):
    """'gemini' or 'openai' -> a configured provider."""
    return {"gemini": GeminiLLM, "openai": OpenAICompatibleLLM}[provider]()
