"""Measures how much each resilience feature contributes when the model and tools misbehave.

30 customer-support tasks x 10 seeds per cell. The model emits a bad output (malformed
JSON, unknown tool, missing or mistyped argument) with probability p per call, and every
tool call times out with probability 0.15.

Configurations (cumulative):
  naive          no output validation, no tool retries, no fallback
  + validation   invalid outputs are fed back as errors and the model tries again
  + tool retries transient tool errors retried up to 2 times with backoff
  + fallback     after 2 invalid outputs in a row, switch to a fallback model (fault-free here)

A task succeeds when the final answer contains the expected fact.
Writes results/resilience.md and results/resilience.csv.
"""
from __future__ import annotations

import json
import os

import pandas as pd

from agent import Agent
from models import FaultyModel, ScriptedPlanner
from tools import build_tools

CONFIGS = {
    "naive": dict(validate_output=False, tool_retries=0, fallback=False),
    "+ validation": dict(validate_output=True, tool_retries=0, fallback=False),
    "+ tool retries": dict(validate_output=True, tool_retries=2, fallback=False),
    "+ fallback model": dict(validate_output=True, tool_retries=2, fallback=True),
}


def run_cell(tasks, p, cfg, seeds=10, tool_fail=0.15):
    ok = steps = fb = n = 0
    for seed in range(seeds):
        model = FaultyModel(ScriptedPlanner(), p, seed=seed)
        fallback = ScriptedPlanner() if cfg["fallback"] else None
        agent = Agent(model, build_tools(tool_fail), fallback, validate_output=cfg["validate_output"],
                      tool_retries=cfg["tool_retries"], seed=seed)
        for t in tasks:
            r = agent.run(t["task"])
            ok += bool(r.ok and r.final and t["expect"].lower() in r.final.lower())
            steps += r.steps
            fb += r.used_fallback
            n += 1
    return {"success": round(ok / n, 3), "avg_steps": round(steps / n, 2), "fallback_used": round(fb / n, 3)}


def main():
    tasks = json.load(open("tasks.json"))
    os.makedirs("results", exist_ok=True)
    rows = []
    for p in [0.0, 0.1, 0.2, 0.3]:
        for name, cfg in CONFIGS.items():
            rows.append({"bad_output_rate": p, "config": name, **run_cell(tasks, p, cfg)})
    df = pd.DataFrame(rows)
    df.to_csv("results/resilience.csv", index=False)
    pivot = df.pivot(index="config", columns="bad_output_rate", values="success").loc[list(CONFIGS)]
    with open("results/resilience.md", "w") as f:
        f.write("# Task success rate (30 tasks x 10 seeds per cell, tool timeout rate 0.15)\n\n")
        f.write("Columns: probability that a model output is invalid.\n\n")
        f.write(pivot.to_markdown() + "\n\n## All metrics\n\n" + df.to_markdown(index=False) + "\n")
    print(pivot.to_string())


if __name__ == "__main__":
    main()
