import json
import unittest

from agent import Agent, redact, validate
from models import ScriptedPlanner
from tools import ToolError, build_tools

TOOLS = build_tools()


class Const:
    """A model that always returns the same output."""
    def __init__(self, out, name="const"):
        self.out, self.name = out, name

    def __call__(self, task, history, schemas):
        return self.out


class TestValidation(unittest.TestCase):
    def test_unknown_tool(self):
        _, err = validate('{"tool": "delete_db", "args": {}}', TOOLS)
        self.assertIn("unknown tool", err)

    def test_missing_arg(self):
        _, err = validate('{"tool": "lookup_order", "args": {}}', TOOLS)
        self.assertIn("missing", err)

    def test_wrong_type(self):
        _, err = validate('{"tool": "lookup_order", "args": {"order_id": 5}}', TOOLS)
        self.assertIn("must be str", err)

    def test_json_inside_text_is_extracted(self):
        data, err = validate('Sure: {"final": "done"}', TOOLS)
        self.assertIsNone(err)


class TestGuardrails(unittest.TestCase):
    def test_redacts_pii(self):
        self.assertEqual(redact("card 4111 1111 1111 1111, mail a@b.co"), "card [CARD], mail [EMAIL]")

    def test_max_steps_stops_loops(self):
        looping = Const(json.dumps({"tool": "lookup_order", "args": {"order_id": "A1001"}}))
        r = Agent(looping, TOOLS, max_steps=4).run("x")
        self.assertEqual(r.stop_reason, "max steps reached")

    def test_side_effect_tool_called_once(self):
        spam = Const(json.dumps({"tool": "create_ticket", "args": {"summary": "s", "priority": "low"}}))
        r = Agent(spam, TOOLS, max_steps=4).run("x")
        self.assertTrue(any("guardrail" in t for t in r.trace))

    def test_fallback_after_invalid_outputs(self):
        r = Agent(Const("not json", "broken"), TOOLS, fallback=ScriptedPlanner()).run("Where is my order A1002?")
        self.assertTrue(r.ok and r.used_fallback)

    def test_tool_failure_returns_safe_message(self):
        r = Agent(ScriptedPlanner(), build_tools(failure_rate=1.0), tool_retries=1).run("Where is A1002?")
        self.assertFalse(r.ok)
        self.assertIn("unavailable", r.final)


class TestFactGrading(unittest.TestCase):
    def test_paraphrases_accepted(self):
        from evaluate import fact_match
        self.assertTrue(fact_match("hasn't shipped", "Order A1004 has not shipped yet."))
        self.assertTrue(fact_match("Delivered Dec 10", "It was delivered on Dec 10."))
        self.assertFalse(fact_match("$59.00", "You can get $89.99 back."))
        self.assertTrue(fact_match("Dec 15", "estimated arrival date of December 15."))
        self.assertTrue(fact_match("hasn't shipped", "It is currently being processed."))


class TestLLMPlanner(unittest.TestCase):
    def test_prompt_contains_tools_and_history(self):
        from models import LLMPlanner
        seen = {}

        def fake(prompt):
            seen["p"] = prompt
            return '{"final": "done"}'
        r = Agent(LLMPlanner(fake), TOOLS).run("Where is A1002?")
        self.assertTrue(r.ok)
        self.assertIn("track_package", seen["p"])
        self.assertIn("Where is A1002?", seen["p"])


if __name__ == "__main__":
    unittest.main()
