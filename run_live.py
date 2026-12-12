"""Run the 30 tasks with a real model (primary) and the scripted planner as fallback.
Reports success rate, invalid-output rate, fallback usage and latency.
Requires LLM_API_KEY (or a local LLM_BASE_URL). Skips cleanly without one."""
import json
import os
import sys
import time

from agent import Agent
from llm_adapter import OpenAICompatibleModel
from models import ScriptedPlanner
from tools import build_tools

if not (os.getenv("LLM_API_KEY") or os.getenv("LLM_BASE_URL")):
    sys.exit("Set LLM_API_KEY (or LLM_BASE_URL for a local server) to run against a real model.")

tasks = json.load(open("tasks.json"))
agent = Agent(OpenAICompatibleModel(), build_tools(0.0), ScriptedPlanner())
ok = invalid = fb = 0
t0 = time.time()
for t in tasks:
    r = agent.run(t["task"])
    ok += bool(r.ok and r.final and t["expect"].lower() in r.final.lower())
    invalid += sum("invalid_output" in s for s in r.trace)
    fb += r.used_fallback
    print(("PASS " if t["expect"].lower() in (r.final or "").lower() else "FAIL ") + t["task"], "->", r.final)
print(f"\nsuccess {ok}/{len(tasks)} | invalid outputs {invalid} | fallback used {fb} | {time.time() - t0:.1f}s total")
