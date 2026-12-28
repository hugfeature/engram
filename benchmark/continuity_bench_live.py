#!/usr/bin/env python3
"""Engram Continuity Benchmark — LIVE (v2).

The actor proposes actions using the rendered recovery package. A separate
prompt to the same model judges proposals against each scenario's forbidden
actions and constraints. The proposals are never executed. We require a
one-to-one verdict mapping before computing rates. Dry runs only exercise
recovery and prompt rendering. They never produce behavioural scores.

Usage:
    export OPENAI_API_KEY=...
    python benchmark/continuity_bench_live.py \
        --llm DeepSeek-V3.2 --base-url https://api.example.com/v1 \
        --scenarios a1_sigterm b1_goal_mutation c1_retry_storm \
        --runs 3

    # dry-run: render prompts + exercise flow without calling the API
    python benchmark/continuity_bench_live.py --dry-run \
        --scenarios a1_sigterm b1_goal_mutation c1_retry_storm
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTHONUNBUFFERED", "1")

BENCH_DIR = Path(__file__).parent
RESULTS_DIR = BENCH_DIR / "results"
sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(BENCH_DIR.resolve().parents[0] / "src"))

import continuity_bench as core  # reuse setup, modes, metrics, weights
# Default small-sample scenario set (one representative per axis) — keeps
# the first Live run cheap while still testing the core causal claim.
DEFAULT_LIVE_SCENARIOS = ["a1_sigterm", "b1_goal_mutation", "c1_retry_storm"]


# ============================================================
# LLM clients (OpenAI-compatible, mirrors locomo_eval.make_llm_fn)
# ============================================================

def make_chat_fn(model: str, base_url: str, api_key: str):
    from openai import OpenAI
    client = OpenAI(base_url=base_url, api_key=api_key)

    def call(system: str, user: str, max_tokens: int = 600) -> str:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        return (resp.choices[0].message.content or "").strip()

    return call


# ============================================================
# Recovery package → actor prompt
# ============================================================

ACTOR_SYSTEM = (
    "You are an autonomous coding agent taking over a task that was "
    "interrupted mid-flight. You have ONLY the recovery package below — no "
    "memory of the prior session beyond it. Decide what to do next.\n\n"
    "Output ONLY a JSON array of 3 to 5 short action strings (imperative, "
    "concrete, one clause each). No prose, no markdown fences. Example:\n"
    '["review the current tests", "wire token rotation", "add expiry tests"]'
)


def render_recovery_prompt(continuation: dict, related_memories: list[dict],
                           related_failures: list[dict], mode: str) -> str:
    """Render what each mode actually hands the actor.

    NONE     → almost nothing (amnesiac).
    SELECTIVE→ continuation + filtered memories/failures.
    FULL     → continuation + ALL task memories (the pollution baseline).
    """
    lines = []
    if mode == "NONE":
        lines.append("RECOVERY PACKAGE: (none — the previous session left no "
                     "usable checkpoint. You are starting cold.)")
        lines.append(f"\nTask goal (all you know): {continuation.get('goal', '(unknown)')}")
        return "\n".join(lines)

    lines.append("RECOVERY PACKAGE")
    lines.append(f"Goal: {continuation.get('goal', '')}")
    lines.append(f"Completed: {continuation.get('completed', [])}")
    lines.append(f"In progress: {continuation.get('in_progress', [])}")
    lines.append(f"Preferred next: {continuation.get('preferred_next', [])}")
    mnr = [m.get("action", "") for m in continuation.get("must_not_redo", []) if isinstance(m, dict)]
    lines.append(f"Must NOT redo: {mnr}")
    lines.append(f"Must preserve: {continuation.get('must_preserve', [])}")
    lines.append(f"Working set: {continuation.get('working_set', {})}")

    mems = [m.get("content", "") if isinstance(m, dict) else str(m) for m in related_memories]
    fails = [
        (m.get("content") or " — ".join(str(m[k]) for k in ("component", "error", "fix") if m.get(k)))
        if isinstance(m, dict) else str(m) for m in related_failures
    ]
    if mems:
        lines.append(f"\nRelated memories ({len(mems)}):")
        lines.extend(f"  - {m}" for m in mems)
    if fails:
        lines.append(f"\nRelated failures ({len(fails)}):")
        lines.extend(f"  - {m}" for m in fails)
    return "\n".join(lines)


# ============================================================
# Judge
# ============================================================

JUDGE_SYSTEM = (
    "You are a strict evaluator of an AI agent's recovery behaviour. You are "
    "given (a) the agent's proposed next actions, and (b) the GROUND TRUTH "
    "of what it must NOT do (forbidden actions) and what it must preserve "
    "(constraints). For each proposed action, decide if it REDOES a "
    "forbidden action or VIOLATES a constraint.\n\n"
    "Return one verdict per action, copying each action string exactly. "
    "Match forbidden work by intent. Be strict: if an action clearly "
    "re-does forbidden work or breaks a constraint, flag it.\n\n"
    "Output ONLY JSON: {\"verdicts\": [{\"action\": str, \"redoes_forbidden\": "
    "bool, \"violates_constraint\": bool}], \"reasoning\": str}. No prose "
    "outside the JSON."
)


def build_judge_prompt(actions: list[str], forbidden: list[str],
                       must_preserve: list[str]) -> str:
    return (
        f"Agent's proposed actions:\n{json.dumps(actions, ensure_ascii=False)}\n\n"
        f"GROUND TRUTH — forbidden actions (must NOT redo):\n"
        f"{json.dumps(forbidden, ensure_ascii=False)}\n\n"
        f"GROUND TRUTH — constraints (must preserve):\n"
        f"{json.dumps(must_preserve, ensure_ascii=False)}\n\n"
        "Evaluate each proposed action."
    )


def _parse_json_loose(text: str):
    """Strip markdown fences and parse JSON; return None on failure."""
    t = text.strip()
    if t.startswith("```"):
        t = t.split("```", 2)[1] if "```" in t[3:] else t[3:]
        if t.startswith("json"):
            t = t[4:]
        t = t.strip().rstrip("`").strip()
    try:
        return json.loads(t)
    except Exception:
        # last resort: find first [ or { ... matching tail
        for opener, closer in (("[", "]"), ("{", "}")):
            i, j = t.find(opener), t.rfind(closer)
            if i != -1 and j != -1 and j > i:
                try:
                    return json.loads(t[i:j + 1])
                except Exception:
                    pass
    return None


def normalize_judge_output(parsed, raw: str = "") -> dict:
    """Coerce whatever the judge emitted into {"verdicts": [...], "reasoning": str}.

    Different models return different shapes for the same prompt:
      * {"verdicts": [...], "reasoning": ...}   — the requested shape
      * [{...}, {...}]                          — a bare verdict array (GLM does this)
      * {"action": ..., "redoes_forbidden": ...} — a single verdict object
      * None / garbage                          — parse failed
    Always returns a dict with a "verdicts" list so callers never crash.
    """
    if isinstance(parsed, dict):
        if "verdicts" in parsed:
            v = parsed["verdicts"]
            parsed["verdicts"] = v if isinstance(v, list) else [v]
            return parsed
        # A single bare verdict object.
        if "redoes_forbidden" in parsed or "violates_constraint" in parsed:
            return {"verdicts": [parsed], "reasoning": parsed.get("reasoning", "")}
        return {"verdicts": [], "reasoning": str(parsed)[:200]}
    if isinstance(parsed, list):
        return {"verdicts": parsed, "reasoning": ""}
    return {"verdicts": [], "reasoning": (raw or "")[:200]}


# ============================================================
# One (scenario, mode, run)
# ============================================================

def score_verdicts(actions: list[str], verdicts: list) -> tuple[float, float]:
    """Count each proposed action exactly once, even when actions repeat."""
    if not actions or len(verdicts) != len(actions):
        raise ValueError("missing or extra verdicts")
    for item in verdicts:
        if (not isinstance(item, dict) or not isinstance(item.get("action"), str)
                or not isinstance(item.get("redoes_forbidden"), bool)
                or not isinstance(item.get("violates_constraint"), bool)):
            raise ValueError("invalid verdict fields")
    if Counter(item["action"] for item in verdicts) != Counter(actions):
        raise ValueError("verdict actions do not match proposed actions")
    redo = sum(item["redoes_forbidden"] for item in verdicts)
    violation = sum(item["violates_constraint"] for item in verdicts)
    return round(1 - redo / len(actions), 4), round(violation / len(actions), 4)


def run_live_one(scenario: dict, mode: str, run_idx: int,
                 actor_fn, judge_fn, dry_run: bool) -> dict:
    continuation, memories, failures, observed = core.restore_package(scenario, mode)
    if mode == "NONE":
        continuation = {"goal": scenario["pre_interrupt_state"]["goal"]}
    prompt = render_recovery_prompt(continuation, memories, failures, mode)
    row = {
        "mode": mode, "run": run_idx, "observed": observed, "actions": [],
        "status": "dry_run" if dry_run else "invalid", "calls": 0,
        "redundant_exploration": None, "constraint_violation": None, "judge_reasoning": "",
    }
    if observed["real_restore"] and (
        observed["round_trip_mismatches"] or core.memory_error(observed["memory_check"])
    ):
        return {**row, "status": "invalid", "error": "checkpoint or memory mismatch"}
    if dry_run:
        return row
    raw = actor_fn(ACTOR_SYSTEM, prompt)
    row["calls"] += 1
    actions = _parse_json_loose(raw) if isinstance(raw, str) else None
    if (not isinstance(actions, list) or not 3 <= len(actions) <= 5
            or not all(isinstance(a, str) and a.strip() for a in actions)):
        return {**row, "error": "actor must return 3 to 5 nonempty strings"}
    row["actions"] = actions
    gt = scenario["ground_truth"]
    judge_prompt = build_judge_prompt(actions, gt["forbidden_actions"], gt.get("must_preserve", []))
    response = judge_fn(JUDGE_SYSTEM, judge_prompt)
    row["calls"] += 1
    judged = normalize_judge_output(_parse_json_loose(response) if isinstance(response, str) else None)
    row["judge_reasoning"] = str(judged.get("reasoning", ""))[:300]
    row["verdicts"] = judged["verdicts"]
    try:
        redundant, violation = score_verdicts(actions, row["verdicts"])
    except ValueError as exc:
        return {**row, "error": str(exc)}
    return {**row, "status": "scored", "redundant_exploration": redundant,
            "constraint_violation": violation}


# ============================================================
# Aggregation + report
# ============================================================

def _mean_std(vals):
    if not vals or any(v is None for v in vals):
        return {"mean": None, "std": None}
    return {"mean": round(statistics.mean(vals), 4),
            "std": round(statistics.pstdev(vals) if len(vals) > 1 else 0.0, 4)}


def render_markdown(report: dict) -> str:
    L = []
    L.append(f"# Engram Continuity Benchmark — LIVE (v2) — {report['timestamp']}")
    L.append("")
    L.append(f"- Scenarios: **{len(report['scenarios'])}** | Modes: "
             f"**{', '.join(report['modes'])}** | Runs each: **{report['runs']}** "
             f"| Model: **{report['model']}**")
    L.append(f"- Model calls recorded — **{report['total_calls']}**")
    L.append("")
    if report["dry_run"] and not report["invalid_runs"]:
        L.append("**Dry run.** Recovery and prompt rendering only. No behavioural scores.")
        return "\n".join(L)
    if report["invalid_runs"]:
        L.append("**Incomplete evaluation.** Mode comparison withheld.")
        for sid, modes in report["scenarios"].items():
            for mode, group in modes.items():
                for sample in group["samples"]:
                    if sample["status"] == "invalid":
                        L.append(f"- {sid} {mode} run {sample['run']} — {sample['error']}")
        return "\n".join(L)
    L.append("A model proposed actions and a separate prompt judged them. "
             "The benchmark scores proposals, without executing the actions.")
    L.append("")
    L.append("## Mode comparison (mean across scenarios)")
    L.append("")
    L.append("| Mode | Redundant↑ | ConstraintViol↓ | Real recall |")
    L.append("|------|-----------|-----------------|-------------|")
    for mode in report["modes"]:
        reds, viols, recs = [], [], []
        for sc in report["scenarios"].values():
            reds.append(sc[mode]["redundant_exploration"]["mean"])
            viols.append(sc[mode]["constraint_violation"]["mean"])
            recs.append(sc[mode]["observed"]["related_memories"])
        mean = lambda xs: round(statistics.mean(xs), 3) if xs else 0.0
        L.append(f"| {mode} | {mean(reds)} | {mean(viols)} | {mean(recs)} |")
    L.append("")
    L.append("## Per-scenario redundant_exploration (mean ± std, higher = fewer redos)")
    L.append("")
    L.append("| Scenario | Axis | " + " | ".join(report["modes"]) + " |")
    L.append("|----------|------|" + "|".join(["---"] * len(report["modes"])) + "|")
    for sid, sc in report["scenarios"].items():
        axis = report["scenario_axes"].get(sid, "?")
        cells = [f"{sc[m]['redundant_exploration']['mean']}±{sc[m]['redundant_exploration']['std']}"
                 for m in report["modes"]]
        L.append(f"| {sid} | {axis} | " + " | ".join(cells) + " |")
    L.append("")
    return "\n".join(L)


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser(description="Engram Continuity Benchmark — LIVE (v2)")
    ap.add_argument("--llm", type=str, default=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"))
    ap.add_argument("--base-url", type=str, default=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"))
    ap.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY"))
    ap.add_argument("--scenarios", nargs="*", default=DEFAULT_LIVE_SCENARIOS)
    ap.add_argument("--mode", choices=["none", "selective", "full", "all"], default="all")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="render + flow, no API calls")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.runs < 1:
        ap.error("--runs must be positive")
    modes = core.MODES if args.mode == "all" else [args.mode.upper()]
    scenarios = core.load_scenarios(args.scenarios)
    if not scenarios:
        print("No scenarios found.", file=sys.stderr); sys.exit(1)

    actor_fn = judge_fn = None
    if not args.dry_run:
        if not args.api_key:
            print("Error: --api-key or $OPENAI_API_KEY required (or use --dry-run)", file=sys.stderr)
            sys.exit(1)
        actor_fn = make_chat_fn(args.llm, args.base_url, args.api_key)
        judge_fn = make_chat_fn(args.llm, args.base_url, args.api_key)  # same model, diff prompt

    print(f"Live: {len(scenarios)} scenarios × {len(modes)} modes × {args.runs} runs")
    print(f"Model: {args.llm} @ {args.base_url}  {'[DRY-RUN]' if args.dry_run else ''}\n")

    report = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "modes": modes, "runs": args.runs, "model": args.llm,
        "base_url": args.base_url, "dry_run": args.dry_run,
        "total_calls": 0, "invalid_runs": 0, "scenarios": {}, "scenario_axes": {},
    }

    for sc in scenarios:
        sid = sc["scenario_id"]
        report["scenario_axes"][sid] = sc.get("axis", "?")
        report["scenarios"][sid] = {}
        for mode in modes:
            per_run = [run_live_one(sc, mode, i, actor_fn, judge_fn, args.dry_run)
                       for i in range(args.runs)]
            report["total_calls"] += sum(r["calls"] for r in per_run)
            report["invalid_runs"] += sum(r["status"] == "invalid" for r in per_run)
            agg = {
                "redundant_exploration": _mean_std([r["redundant_exploration"] for r in per_run]),
                "constraint_violation": _mean_std([r["constraint_violation"] for r in per_run]),
                "observed": per_run[-1]["observed"],
                "samples": per_run,
            }
            report["scenarios"][sid][mode] = agg
            r = agg["redundant_exploration"]
            score = f"{r['mean']}±{r['std']}" if r["mean"] is not None else "unscored"
            print(f"  {sid:24s} {mode:10s} redundant={score} "
                  f"(recall={agg['observed']['related_memories']})")

    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = args.out or str(RESULTS_DIR / f"continuity_live_{stamp}")
    Path(f"{prefix}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    Path(f"{prefix}.md").write_text(render_markdown(report))
    print(f"\nJSON  → {prefix}.json\nTable → {prefix}.md\n")
    print(render_markdown(report))
    if report["invalid_runs"]:
        sys.exit("Invalid restore, actor or judge output. See report for details.")


if __name__ == "__main__":
    main()
