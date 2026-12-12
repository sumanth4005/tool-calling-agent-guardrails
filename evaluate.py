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


# Fact-based grading for free-text answers from a real model. The scripted planner always uses
# the exact expected wording; a real model paraphrases ("has not shipped yet"), so each expected
# fact also accepts documented equivalents. Both strict and fact-based scores are reported.
EQUIVALENTS = {
    "hasn't shipped": ["has not shipped", "not shipped", "not yet shipped", "hasn't been shipped", "has not been shipped", "still processing", "is processing", "being processed"],
    "outside 30-day": ["30-day", "30 day", "return window", "more than 30 days"],
    "not delivered": ["not been delivered", "hasn't been delivered", "not delivered", "isn't delivered", "has not been delivered", "not yet delivered"],
    "couldn't find order": ["could not find", "couldn't find", "not found", "unable to find", "doesn't exist", "does not exist", "no order"],
    "opened ticket": ["ticket"],
}


MONTHS = {"january": "jan", "february": "feb", "march": "mar", "april": "apr", "june": "jun", "july": "jul",
          "august": "aug", "september": "sep", "october": "oct", "november": "nov", "december": "dec"}


def _norm(s: str) -> str:
    s = " ".join(s.lower().replace("\u2019", "'").split())
    for full, short in MONTHS.items():  # "December 15" == "Dec 15"
        s = s.replace(full, short)
    return s


def fact_match(expect: str, final: str) -> bool:
    f, e = _norm(final or ""), _norm(expect)
    if e in f:
        return True
    if e.startswith("delivered ") or e.startswith("arriving "):  # status word + date, any order
        word, date = e.split(" ", 1)
        return word[:6] in f and date in f
    return any(alt in f for alt in EQUIVALENTS.get(expect, []))


def real_model(provider: str, tool_fail: float = 0.0) -> None:
    """Run the 30 tasks once with a real LLM (no injected faults) and report its own reliability.
    Saves every answer so failures can be inspected."""
    from llm_providers import from_env
    from models import LLMPlanner
    tasks = json.load(open("tasks.json"))
    agent = Agent(LLMPlanner(from_env(provider)), build_tools(tool_fail), ScriptedPlanner())
    rows = []
    for i, t in enumerate(tasks, 1):
        r = agent.run(t["task"])
        rows.append({"task": t["task"], "expect": t["expect"], "final": r.final, "ok": r.ok,
                     "strict": bool(r.ok and r.final and t["expect"].lower() in r.final.lower()),
                     "fact": bool(r.ok and fact_match(t["expect"], r.final)),
                     "steps": r.steps, "invalid_outputs": sum("invalid_output" in s for s in r.trace),
                     "fallback": r.used_fallback, "stop": r.stop_reason})
        print(f"  task {i}/{len(tasks)}: {'ok' if rows[-1]['fact'] else 'MISS'}")
    df = pd.DataFrame(rows)
    os.makedirs("results", exist_ok=True)
    df.to_csv(f"results/real_model_{provider}_details.csv", index=False)
    write_report(df, provider)


def regrade(provider: str) -> None:
    """Re-score saved answers with the current grader (no API calls)."""
    df = pd.read_csv(f"results/real_model_{provider}_details.csv")
    df["final"] = df["final"].fillna("")
    df["fact"] = [bool(ok and fact_match(e, f)) for ok, e, f in zip(df.ok, df.expect, df.final)]
    df.to_csv(f"results/real_model_{provider}_details.csv", index=False)
    write_report(df, provider)


def write_report(df: pd.DataFrame, provider: str) -> None:
    n = len(df)
    misses = df[~df.fact][["task", "expect", "final", "stop"]]
    with open(f"results/real_model_{provider}.md", "w") as f:
        f.write(f"# Real model run: {provider}\n\n| Metric | Value |\n|---|---|\n"
                f"| Task success (fact-based grading) | {int(df.fact.sum())}/{n} |\n"
                f"| Task success (strict exact wording) | {int(df.strict.sum())}/{n} |\n"
                f"| Invalid model outputs (total) | {int(df.invalid_outputs.sum())} |\n"
                f"| Tasks that needed the fallback | {int(df.fallback.sum())} |\n"
                f"| Avg steps | {df.steps.mean():.2f} |\n\n## Misses\n\n"
                + (misses.to_markdown(index=False) if len(misses) else "None.") + "\n")
    print(f"success {int(df.fact.sum())}/{n} (strict wording {int(df.strict.sum())}/{n}), "
          f"invalid outputs {int(df.invalid_outputs.sum())}, fallback used {int(df.fallback.sum())}")
    print(f"details: results/real_model_{provider}.md")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["gemini", "openai"], help="also run the tasks with a real model")
    ap.add_argument("--regrade", choices=["gemini", "openai"], help="re-score saved real-model answers")
    a = ap.parse_args()
    if a.regrade:
        regrade(a.regrade)
    elif a.llm:
        real_model(a.llm)
    else:
        main()
