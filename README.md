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
python -m unittest -v     # 18 tests
```

**Run with a real model** (any OpenAI-compatible function-calling API, including local Ollama or vLLM):

```bash
export LLM_API_KEY=...  LLM_MODEL=gpt-4o-mini   # or LLM_BASE_URL=http://localhost:11434/v1
python run_live.py   # real model as primary, scripted planner as fallback
```

`llm_adapter.py` converts the model's native `tool_calls` into the agent's step format, so validation, retries, fallback and guardrails apply unchanged. Its tests run the full agent loop against a mocked API.

`models.py` contains `ScriptedPlanner`, a deterministic stand-in for an LLM that plans the tool calls, and `FaultyModel`, which injects real-world LLM failure modes: malformed or truncated JSON, hallucinated tool names, missing arguments and wrong argument types. This makes the reliability logic testable and reproducible without an API key. A real model only needs the signature `(task, history, tool_schemas) -> str`.

### Run it with a real model

`llm_providers.py` adds Google Gemini and any OpenAI-compatible endpoint (standard library only, timeouts, retries on 429/5xx), and `models.LLMPlanner` turns one into a planner using the same JSON tool protocol. The scripted planner stays as the fallback.

```bash
export GEMINI_API_KEY=...         # or OPENAI_API_KEY
python evaluate.py --llm gemini   # writes results/real_model_gemini.md: success, invalid outputs, fallback use
```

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

## Real model results: Gemini 3.5 Flash-Lite as the planner

Same 30 tasks, no injected faults, scripted planner kept as the fallback (`results/real_model_gemini.md`).

| Metric | Result |
|---|---|
| Task success (fact-based grading) | **28/30** |
| Task success (strict exact wording) | 13/30 |
| Invalid model outputs | **0** |
| Tasks that needed the fallback model | 0 |
| Avg steps per task | 2.4 |

**The two real failures were tool-selection errors:**
- "track A1001 please": the model treated the order ID as a tracking number, the lookup failed, and it opened a support ticket instead of calling `lookup_order` first.
- "Where is A1003?": it answered from the order record ("delivered 45 days ago") without calling `track_package`, so the delivery date was missing.

**Grading lesson:** my first grader matched exact phrases and scored the same run 13/30. A real model paraphrases ("has not shipped yet", "December 15"), so I switched to fact-based grading with documented equivalents and report both scores. Saved answers can be re-scored without new API calls: `python evaluate.py --regrade gemini`.

**Honest scope:** the planner in the experiment is scripted and the fallback is fault-free, so these numbers measure the reliability *logic*, not a real LLM's planning quality. `run_live.py` runs the same 30 tasks with a real function-calling model to measure its natural invalid-output rate.

## Files

`agent.py` (loop, validation, guardrails), `llm_adapter.py` (real-model adapter), `run_live.py`, `tools.py` (4 tools with fictional order data), `models.py` (planner and fault injection), `tasks.json` (30 tasks with expected facts), `evaluate.py`, `test_agent.py`.
