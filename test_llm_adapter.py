import json
import unittest

from agent import Agent
from llm_adapter import OpenAICompatibleModel, parse_response, to_messages
from tools import build_tools


def tool_call(name, args):
    return {"choices": [{"message": {"content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]}}]}


def text(content):
    return {"choices": [{"message": {"content": content}}]}


class TestAdapter(unittest.TestCase):
    def test_parses_tool_call(self):
        self.assertEqual(json.loads(parse_response(tool_call("lookup_order", {"order_id": "A1001"}))),
                         {"tool": "lookup_order", "args": {"order_id": "A1001"}})

    def test_parses_final_text(self):
        self.assertEqual(json.loads(parse_response(text("It shipped."))), {"final": "It shipped."})

    def test_history_becomes_tool_messages(self):
        msgs = to_messages("t", [{"tool": "lookup_order", "args": {"order_id": "A1"}, "result": {"x": 1}}])
        self.assertEqual([m["role"] for m in msgs], ["system", "user", "assistant", "tool"])

    def test_agent_runs_end_to_end_with_mock_api(self):
        replies = iter([tool_call("lookup_order", {"order_id": "A1002"}),
                        tool_call("track_package", {"tracking_number": "1Z999B2"}),
                        text("Your office chair is in transit, arriving Dec 15.")])
        sent = []

        def transport(url, payload, headers):
            sent.append(payload)
            return next(replies)

        r = Agent(OpenAICompatibleModel(api_key="x", transport=transport), build_tools()).run("Where is A1002?")
        self.assertTrue(r.ok)
        self.assertIn("Dec 15", r.final)
        self.assertEqual(sent[0]["tools"][0]["type"], "function")


if __name__ == "__main__":
    unittest.main()
