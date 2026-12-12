import io
import json
import os

os.environ["LLM_RPM"] = "0"  # no client-side throttling in tests
import unittest
import urllib.error

from llm_providers import GeminiLLM, OpenAICompatibleLLM, _post


class FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def opener_returning(payloads):
    calls = []

    def opener(req, timeout):
        calls.append(json.loads(req.data))
        p = payloads.pop(0)
        if isinstance(p, Exception):
            raise p
        return FakeResp(json.dumps(p).encode())
    opener.calls = calls
    return opener


class TestProviders(unittest.TestCase):
    def test_gemini_parses_text_and_requests_json(self):
        op = opener_returning([{"candidates": [{"content": {"parts": [{"text": '{"final": "ok"}'}]}}]}])
        out = GeminiLLM(api_key="k", opener=op)("hi")
        self.assertEqual(out, '{"final": "ok"}')
        self.assertEqual(op.calls[0]["generationConfig"]["responseMimeType"], "application/json")

    def test_openai_parses_message(self):
        op = opener_returning([{"choices": [{"message": {"content": "hello"}}]}])
        self.assertEqual(OpenAICompatibleLLM(api_key="k", opener=op)("hi"), "hello")

    def test_retries_on_rate_limit(self):
        err = urllib.error.HTTPError("u", 429, "rate limited", {}, None)
        op = opener_returning([err, {"ok": 1}])
        import llm_providers
        llm_providers.time.sleep = lambda s: None
        self.assertEqual(_post("https://example.com", {}, {}, opener=op), {"ok": 1})

    def test_missing_key_is_clear(self):
        import os
        os.environ.pop("GEMINI_API_KEY", None)
        with self.assertRaises(RuntimeError):
            GeminiLLM()


if __name__ == "__main__":
    unittest.main()
