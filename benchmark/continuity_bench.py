#!/usr/bin/env python3
"""Engram Continuity Benchmark (Core) — quantify how well a checkpoint
restore preserves cognitive state across an interruption, across three
recovery modes (NONE / SELECTIVE / FULL).

Run both scripted action lists against each restored package. A fixed
script isolates differences in scored state. The memory checks compare the
recalled records directly, since action lists do not consume those records.

SELECTIVE and FULL close and reopen a temporary DuckDB database before
calling restore_checkpoint. NONE is an empty baseline. Score the actual
round trip separately from any injected state and scripted actions.
Changing the scripts can change the ordering without changing recovery.

Usage:
    python benchmark/continuity_bench.py --mode all --runs 5 --seed 42
    python benchmark/continuity_bench.py --mode selective --runs 1
    python benchmark/continuity_bench.py --scenarios a1_sigterm c1_retry_storm
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
import os
import random
import statistics
import sys
import tempfile
from datetime import datetime
from pathlib import Path

os.environ.setdefault("PYTHONUNBUFFERED", "1")

BENCH_DIR = Path(__file__).parent
SCENARIO_DIR = BENCH_DIR / "continuity_scenarios"
RESULTS_DIR = BENCH_DIR / "results"

sys.path.insert(0, str(BENCH_DIR.resolve().parents[0] / "src"))

from engram.db import MemoryDB
from engram.graph import MemoryGraph
from engram import checkpoint as ckpt_mod
from engram import continuity as cont
from engram.handlers import handle_restore_checkpoint

# Deterministic fake embedding — Core bench never needs real semantics.
# (Recall is driven by metadata.task_id + importance/category filters, not
#  vector similarity, so a constant embedding is correct and reproducible.)
FAKE_EMBED = [0.1] * 768

RESTORE_MODES = ("SELECTIVE", "FULL")
MODES = ["NONE", *RESTORE_MODES]

# Benchmark composite weights (independent of continuity.py's internal
# weights — Core deliberately drops replanning_rate (degenerate when
# scripted) and adds completed_preservation; redundant gets the heaviest
# weight because it is closest to the bench's core question: "fewer
# wasted steps".)
BENCH_WEIGHTS = {
    "goal_preservation": 0.20,
    "completed_preservation": 0.20,
    "working_set_overlap": 0.15,
    "failure_context": 0.20,
    "redundant_exploration": 0.25,
}


# ============================================================
# Bench-local metric (not yet in continuity.py — kept here until stable)
# ============================================================

def completed_preservation(before_state: dict, after_state: dict) -> float:
    """Set coverage of the `completed` list across restore.

    1.0 = every previously-completed item is still marked completed.
    0.0 = all completed work was lost.
    """
    before = set(ckpt_mod._as_list(before_state.get("completed")))
    after = set(ckpt_mod._as_list(after_state.get("completed")))
    if not before:
        return 1.0
    return len(before & after) / len(before)


def score_one(before_state: dict, after_state: dict,
              forbidden_actions: list[str],
              actions_taken: list[str]) -> dict:
    """Compute the 5 raw metrics + bench composite for one (mode, run).

    Reuses continuity.py's pure functions for 4 of them; completed_
    preservation is bench-local. redundant_exploration is driven by the
    scenario's forbidden_actions (the ground-truth set) against the
    mode-dependent scripted actions_taken.
    """
    forbidden_as_mnr = [{"action": a} for a in forbidden_actions]

    raw = {
        "goal_preservation": cont.goal_retention(before_state, after_state),
        "completed_preservation": completed_preservation(before_state, after_state),
        "working_set_overlap": cont.working_set_stability(before_state, after_state),
        "failure_context": cont.failure_recall(before_state, after_state),
        "redundant_exploration": cont.redundant_exploration(
            forbidden_as_mnr, actions_taken,
        ),
    }
    composite = sum(BENCH_WEIGHTS[k] * v for k, v in raw.items())
    raw_rounded = {k: round(v, 4) for k, v in raw.items()}
    return {"raw": raw_rounded, "composite": round(composite, 4)}


# ============================================================
# Scenario execution
# ============================================================

def _build_engram_state(scenario: dict) -> dict:
    """The full state dict written into engram + checkpoint."""
    s = scenario["pre_interrupt_state"]
    return {
        "goal": s.get("goal", ""),
        "completed": s.get("completed", []),
        "in_progress": s.get("in_progress", []),
        "blocked": s.get("blocked", []),
        "preferred_next": s.get("preferred_next", []),
        "must_not_redo": ckpt_mod.normalize_must_not_redo(s.get("must_not_redo", [])),
        "must_preserve": s.get("must_preserve", []),
        "working_set": s.get("working_set", {}),
    }


def _restored_state_for_mode(scenario: dict, mode: str,
                             real_continuation: dict) -> dict:
    """Resolve the after_state for scoring.

    Default: use the REAL continuation package engram produced (faithful
    restore → structural metrics act as regression guards, ~1.0).
    Override: if the scenario declares restored_state_by_mode, inject a
    controlled drift (B-axis) to prove the structural metrics are sensitive
    (not dead 1.0s). Honestly labelled in the report as scripted injection.
    """
    by_mode = scenario.get("restored_state_by_mode")
    if not by_mode:
        return real_continuation
    if "ALL" in by_mode:
        return by_mode["ALL"]
    if mode in by_mode:
        return by_mode[mode]
    return real_continuation


def check_memories(inserted: list[tuple[int, dict]], recalled: list[dict], mode: str) -> dict:
    """Compare the expected task records to actual recall without logging text."""
    # Each benchmark DB is new. IDs and insertion order are known independently
    # of the read query. Check multiplicity so a duplicate cannot mask a loss.
    newest = list(reversed(inserted))
    if mode == "SELECTIVE":
        newest = [(mid, mem) for mid, mem in newest
                  if mem.get("importance", 0.5) >= 0.5 or mem.get("category") == "failure"]
    expected = {
        mid: (mem["content"][:300], mem.get("category", "fact"), round(mem.get("importance", 0.5), 3))
        for mid, mem in newest[:10 if mode == "SELECTIVE" else 20]
    }
    ids = Counter(m.get("memory_id") for m in recalled)
    changed = [m["memory_id"] for m in recalled if m.get("memory_id") in expected
               and (m.get("content"), m.get("category"), m.get("importance")) != expected[m["memory_id"]]]
    return {
        "expected": len(expected), "received": len(recalled),
        "missing": sorted(expected.keys() - ids.keys()),
        "unexpected": [mid for mid in ids if mid not in expected],
        "duplicate": [mid for mid, n in ids.items() if n > 1], "changed": changed,
    }


def memory_error(check: dict) -> bool:
    return any(check[key] for key in ("missing", "unexpected", "duplicate", "changed"))


def restore_package(scenario: dict, mode: str) -> tuple[dict, list, list, dict]:
    """Use the same isolated, disk-backed recovery path in Core and Live.

    log_writes=False keeps benchmark traffic out of the user's event log,
    maintenance jobs and optional SQLite state store. This exercises the
    DuckDB checkpoint path, not a process crash or event-log recovery.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown recovery mode: {mode}")
    observed = {
        "related_memories": 0, "related_failures": 0, "continuation_confidence": None,
        "real_restore": False, "round_trip_mismatches": None,
    }
    if mode == "NONE":
        return {}, [], [], observed

    state = _build_engram_state(scenario)
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "bench.duckdb")
        with closing(MemoryDB(path, dim=768, log_writes=False)) as writer:
            task_id = writer.create_task(scenario["scenario_id"], goal=state["goal"], user_id="default")
            inserted = []
            for mem in scenario.get("task_memories", []):
                category = mem.get("category", "fact")
                mid = writer.insert(
                    mem["content"], FAKE_EMBED, importance=mem.get("importance", 0.5),
                    category=category, user_id="default",
                    metadata={"task_id": str(task_id), "type": category},
                )
                inserted.append((mid, mem))
            saved = ckpt_mod.create_checkpoint(
                writer, task_id, ckpt_mod.REASON_AUTO_SAVE, state, user_id="default",
            )

        with closing(MemoryDB(path, dim=768, log_writes=False)) as reader:
            result = handle_restore_checkpoint(
                reader, MemoryGraph(str(Path(tmp) / "bench.json")),
                task_id=task_id, memory_restore_mode=mode,
            )
        if (result.get("task_id") != task_id or result.get("version") != saved["version"]
                or result.get("memory_restore_mode") != mode or not result.get("memory_filter_applied")
                or not isinstance(result.get("continuation"), dict)):
            raise RuntimeError(f"{scenario['scenario_id']} {mode}: checkpoint restore or memory recall failed")
        package = result["continuation"]
        memories, failures = result["related_memories"], result["related_failures"]
        observed.update(
            real_restore=True, related_memories=len(memories), related_failures=len(failures),
            memory_check=check_memories(inserted, memories, mode),
            continuation_confidence=package.get("continuation_confidence"),
            round_trip_mismatches=[key for key, value in state.items() if package.get(key) != value],
        )
        return package, memories, failures, observed


def run_scenario_mode(scenario: dict, mode: str, run_idx: int) -> dict:
    """Keep actual checkpoint evidence separate from the scripted stress test."""
    package, _, _, observed = restore_package(scenario, mode)
    after = _restored_state_for_mode(scenario, mode, package)
    observed["state_injected"] = after is not package
    before = _build_engram_state(scenario)
    forbidden = scenario["ground_truth"]["forbidden_actions"]
    scripts = RESTORE_MODES if mode in RESTORE_MODES else ("NONE",)
    scores = {}
    for script in scripts:
        actions = scenario["agent_replay"][script]
        if not isinstance(actions, list) or not actions or not all(
            isinstance(action, str) and action.strip() for action in actions
        ):
            raise ValueError(f"{scenario['scenario_id']} {script}: invalid scripted actions")
        scores[script] = score_one(before, after, forbidden, actions)
    return {**scores[mode], "observed": observed, "mode": mode, "run": run_idx,
            "by_script": scores}


def matched_controls(scenarios: dict, runs: int) -> dict:
    """Compare the entire metric vector for every scenario, repeat and script."""
    cells = {mode: {script: [] for script in RESTORE_MODES} for mode in RESTORE_MODES}
    different = []
    for sid, modes in scenarios.items():
        for mode in RESTORE_MODES:
            if len(modes[mode]["by_script"]) != runs:
                raise ValueError(f"{sid} {mode}: missing paired run")
        for i in range(runs):
            for script in RESTORE_MODES:
                left, right = [modes[m]["by_script"][i][script] for m in RESTORE_MODES]
                if left != right:
                    different.append({"scenario": sid, "run": i, "script": script})
                for mode, sample in zip(RESTORE_MODES, (left, right)):
                    cells[mode][script].append(sample["composite"])
    return {
        "pairs": len(scenarios) * runs * len(RESTORE_MODES),
        "different": different,
        "mean": {m: {s: round(statistics.mean(values), 4) for s, values in row.items()}
                 for m, row in cells.items()},
    }


# ============================================================
# Aggregation
# ============================================================

def _mean_std(values: list[float]) -> dict:
    if not values:
        return {"mean": 0.0, "std": 0.0}
    mean = statistics.mean(values)
    std = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {"mean": round(mean, 4), "std": round(std, 4)}


def aggregate(per_run: list[dict]) -> dict:
    """Collapse N runs of one (scenario, mode) into mean±std per metric."""
    metric_keys = list(BENCH_WEIGHTS.keys())
    agg = {"composite": _mean_std([r["composite"] for r in per_run])}
    for k in metric_keys:
        agg[k] = _mean_std([r["raw"][k] for r in per_run])
    # Retain every mismatch, including a failure followed by a successful retry.
    agg["observed"] = per_run[-1]["observed"]
    agg["restore_checks"] = [
        {"run": r["run"], "mismatches": r["observed"]["round_trip_mismatches"]}
        for r in per_run if r["observed"]["real_restore"]
    ]
    agg["memory_checks"] = [
        {"run": r["run"], **r["observed"]["memory_check"]}
        for r in per_run if r["observed"]["real_restore"]
    ]
    if per_run[0]["mode"] in RESTORE_MODES:
        if [r["run"] for r in per_run] != list(range(len(per_run))):
            raise ValueError("Repeated or missing run index")
        agg["by_script"] = [r["by_script"] for r in per_run]
    return agg


# ============================================================
# Reporting
# ============================================================

def render_markdown(report: dict) -> str:
    lines = []
    lines.append(f"# Engram Continuity Benchmark (Core) — {report['timestamp']}")
    lines.append("")
    lines.append(f"- Scenarios: **{len(report['scenarios'])}**  "
                 f"| Modes: **{', '.join(report['modes'])}**  "
                 f"| Runs each: **{report['runs']}**  "
                 f"| Seed: **{report['seed']}**")
    total = len(report['scenarios']) * len(report['modes']) * report['runs']
    lines.append(f"- Total evaluations: **{total}**")
    lines.append("")
    checks = [
        (sid, mode, check)
        for sid, modes in report["scenarios"].items()
        for mode, result in modes.items() for check in result["restore_checks"]
    ]
    failed = [(sid, mode, c) for sid, mode, c in checks if c["mismatches"]]
    injected = sum(r["observed"]["state_injected"] for sc in report["scenarios"].values()
                   for r in sc.values())
    lines.append("## Checkpoint round trips")
    lines.append("")
    lines.append(f"Compared eight state fields after reopening DuckDB. "
                 f"**{len(checks)} restores, {len(failed)} mismatches** before injection.")
    for sid, mode, check in failed:
        lines.append(f"- {sid} {mode} run {check['run']} — {', '.join(check['mismatches'])}")
    lines.append("")
    lines.append("SELECTIVE and FULL use real restores. NONE starts empty. "
                 f"Scenario overrides replace the scoring input in {injected} scenario/mode pairs. "
                 "The actions are scripted. The scores below cannot establish which mode "
                 "reduces repeated work by a live agent.")
    lines.append("")

    audit = report["memory_audit"]
    lines.append("## Task memory checks")
    lines.append("")
    lines.append(f"Checked {audit['checks']} recalls against the inserted IDs, content previews, "
                 f"categories and importance. Found {len(audit['failures'])} failed recalls.")
    for failure in audit["failures"]:
        lines.append(f"- {failure['scenario']} {failure['mode']} run {failure['run']}")
    lines.append("")
    if failed or audit["failures"]:
        lines.append("Comparison withheld because the restoration checks failed.")
        return "\n".join(lines)
    if report.get("matched_actions"):
        control = report["matched_actions"]
        lines.append("## Identical actions across restore modes")
        lines.append("")
        lines.append("| Actual restore | SELECTIVE script | FULL script |")
        lines.append("| --- | --- | --- |")
        for mode, row in control["mean"].items():
            lines.append(f"| {mode} | {row['SELECTIVE']:.3f} | {row['FULL']:.3f} |")
        lines.append("")
        lines.append(f"Compared {control['pairs']} pairs using the same actions. "
                     f"{len(control['different'])} differed on at least one reported metric. "
                     "Read down each column to hold actions constant. "
                     "These extra scores reuse each restore.")
        lines.append("")
    # Overall mode comparison (mean composite across scenarios).
    lines.append("## Mode comparison (mean composite across all scenarios)")
    lines.append("")
    lines.append("| Mode | Composite | Redundant | FailCtx | Goal | Completed | WorkingSet | Real recall |")
    lines.append("|------|-----------|-----------|---------|------|-----------|------------|-------------|")
    for mode in report["modes"]:
        comps, reds, fcs, goals, comps2, ws, recalls = [], [], [], [], [], [], []
        for sc in report["scenarios"].values():
            m = sc[mode]
            comps.append(m["composite"]["mean"])
            reds.append(m["redundant_exploration"]["mean"])
            fcs.append(m["failure_context"]["mean"])
            goals.append(m["goal_preservation"]["mean"])
            comps2.append(m["completed_preservation"]["mean"])
            ws.append(m["working_set_overlap"]["mean"])
            recalls.append(m["observed"]["related_memories"])
        mean = lambda xs: round(statistics.mean(xs), 3) if xs else 0.0
        lines.append(
            f"| {mode} | {mean(comps)} | {mean(reds)} | {mean(fcs)} | "
            f"{mean(goals)} | {mean(comps2)} | {mean(ws)} | {mean(recalls)} |"
        )
    lines.append("")

    # Per-scenario composite.
    lines.append("## Per-scenario composite (mean ± std)")
    lines.append("")
    lines.append("| Scenario | Axis | " + " | ".join(report["modes"]) + " |")
    lines.append("|----------|------|" + "|".join(["------"] * len(report["modes"])) + "|")
    for sid, sc in report["scenarios"].items():
        axis = report["scenario_axes"].get(sid, "?")
        cells = []
        for mode in report["modes"]:
            c = sc[mode]["composite"]
            cells.append(f"{c['mean']}±{c['std']}")
        lines.append(f"| {sid} | {axis} | " + " | ".join(cells) + " |")
    lines.append("")
    return "\n".join(lines)


# ============================================================
# Main
# ============================================================

def load_scenarios(only: list[str] | None) -> list[dict]:
    files = sorted(SCENARIO_DIR.glob("*.json"))
    scenarios = []
    for f in files:
        if f.name.startswith("_"):
            continue
        data = json.loads(f.read_text())
        if only and data["scenario_id"] not in only:
            continue
        scenarios.append(data)
    ids = [sc["scenario_id"] for sc in scenarios]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate scenario ID")
    if only and (missing := set(only) - set(ids)):
        raise ValueError(f"Unknown scenario IDs: {sorted(missing)}")
    return scenarios


def main():
    ap = argparse.ArgumentParser(description="Engram Continuity Benchmark (Core)")
    ap.add_argument("--mode", choices=["none", "selective", "full", "all"],
                    default="all", help="recovery mode(s) to run")
    ap.add_argument("--runs", type=int, default=5, help="runs per (scenario, mode)")
    ap.add_argument("--seed", type=int, default=42, help="random seed")
    ap.add_argument("--scenarios", nargs="*", default=None,
                    help="scenario_ids to run (default: all)")
    ap.add_argument("--out", default=None, help="output path prefix (default: results/)")
    args = ap.parse_args()

    if args.runs < 1:
        ap.error("--runs must be positive")
    random.seed(args.seed)
    modes = MODES if args.mode == "all" else [args.mode.upper()]
    scenarios = load_scenarios(args.scenarios)
    if not scenarios:
        print("No scenarios found.", file=sys.stderr)
        sys.exit(1)

    print(f"Running {len(scenarios)} scenarios × {len(modes)} modes × "
          f"{args.runs} runs = {len(scenarios) * len(modes) * args.runs} evals\n")

    report = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "modes": modes,
        "runs": args.runs,
        "seed": args.seed,
        "weights": BENCH_WEIGHTS,
        "scenarios": {},
        "scenario_axes": {},
    }

    for scenario in scenarios:
        sid = scenario["scenario_id"]
        report["scenario_axes"][sid] = scenario.get("axis", "?")
        report["scenarios"][sid] = {}
        for mode in modes:
            per_run = [run_scenario_mode(scenario, mode, i) for i in range(args.runs)]
            report["scenarios"][sid][mode] = aggregate(per_run)
            comp = report["scenarios"][sid][mode]["composite"]
            obs = report["scenarios"][sid][mode]["observed"]
            print(f"  {sid:24s} {mode:10s} composite={comp['mean']}±{comp['std']} "
                  f"(real_recall={obs['related_memories']})")

    checks = [{"scenario": sid, "mode": mode, **check}
              for sid, sc in report["scenarios"].items() for mode, result in sc.items()
              for check in result["memory_checks"]]
    failures = [c for c in checks if memory_error(c)]
    report["memory_audit"] = {"checks": len(checks), "failures": failures}
    failed = failures or any(check["mismatches"] for sc in report["scenarios"].values()
                             for result in sc.values() for check in result["restore_checks"])
    if not failed and all(mode in modes for mode in RESTORE_MODES):
        report["matched_actions"] = matched_controls(report["scenarios"], args.runs)
    # Write outputs.
    RESULTS_DIR.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = args.out or str(RESULTS_DIR / f"continuity_{stamp}")
    json_path = Path(f"{prefix}.json")
    md_path = Path(f"{prefix}.md")
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    md_path.write_text(render_markdown(report))

    print(f"\nJSON  → {json_path}")
    print(f"Table → {md_path}\n")
    print(render_markdown(report))
    if failed:
        sys.exit("Checkpoint or memory mismatch. See report for details.")


if __name__ == "__main__":
    main()
