# Tool-Calling Agent with Fallbacks and Guardrails

A customer-support agent loop built around **function calling with structured outputs**, plus an experiment that measures how much each reliability feature contributes when the model and the tools misbehave the way they do in production.

## What's in the agent (`agent.py`)

| Layer | What it does |
|---|---|
| Structured output | Each step must be JSON: `{"tool", "args"}` or `{"final"}`. Tools expose JSON schemas in the standard function-calling format (`Tool.schema()`) |
| Validation | JSON parse, allowlisted tool names, required arguments and argument types. Invalid output is fed back to the model as an error and retried |
| Model fallback | After 2 invalid outputs in a row, switch to a fallback model |
| Tool retries | Transient tool errors (timeouts) retried up to 2 times with exponential backoff |
| Guardrails | Max 8 steps per task; side-effect tools (opening a ticket) callable once per task; PII (cards, SSNs, emails) redacted from answers; safe message when a tool stays down |
| Tracing | Every step is logged (model, tool, args, attempt, errors, fallback events). See `results/example_trace.json` |

## Running it

```bash
pip install -r requirements.txt
python evaluate.py        # writes results/resilience.md and resilience.csv
python -m unittest -v     # 9 tests
```

`models.py` contains `ScriptedPlanner`, a deterministic stand-in for an LLM that plans the tool calls, and `FaultyModel`, which injects real-world LLM failure modes: malformed or truncated JSON, hallucinated tool names, missing arguments and wrong argument types. This makes the reliability logic testable and reproducible without an API key. A real model only needs the signature `(task, history, tool_schemas) -> str`.

## Results: task success rate (30 tasks × 10 seeds per cell, tools time out 15% of the time)

| Configuration | 0% bad outputs | 10% | 20% | 30% |
|---|---|---|---|---|
| Naive (no validation, retries or fallback) | 78.3% | 59.0% | 44.0% | 33.0% |
| + output validation | 78.3% | 78.3% | 78.0% | 77.7% |
| + tool retries | 100% | 100% | 99.7% | 99.3% |
| + fallback model | **100%** | **100%** | **100%** | **100%** |

- **Validation** stops bad model outputs from breaking the run: success stays flat as the bad-output rate rises.
- **Tool retries** remove the 15% timeout losses.
- **The fallback model** recovers the last few runs where the primary model kept failing.

**Honest scope:** the planner is scripted and the fallback is fault-free, so these numbers measure the reliability *logic*, not a real LLM's planning quality. The next step is to run the same 30 tasks with a real function-calling model, measure its natural invalid-output rate, and compare cost and latency with and without fallback.

## Files

`agent.py` (loop, validation, guardrails), `tools.py` (4 tools with fictional order data), `models.py` (planner and fault injection), `tasks.json` (30 tasks with expected facts), `evaluate.py`, `test_agent.py`.
