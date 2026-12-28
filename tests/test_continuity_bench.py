"""Guard scenario scoring, scripted baselines and actual checkpoint fidelity."""

import json
import sys
from pathlib import Path

import pytest

# Make the benchmark module importable.
BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmark"
sys.path.insert(0, str(BENCH_DIR))

import continuity_bench as cb  # noqa: E402


REQUIRED_TOP_KEYS = {
    "scenario_id", "axis", "description", "stresses",
    "interrupt_reason", "pre_interrupt_state", "ground_truth", "agent_replay",
}
VALID_AXES = {"A_interruption", "B_state_drift", "C_failure_recall"}


@pytest.fixture(scope="module")
def scenarios():
    return cb.load_scenarios(None)


# --- Schema validity ---

def test_scenarios_present(scenarios):
    assert len(scenarios) >= 20, f"expected >=20 scenarios, found {len(scenarios)}"


def test_every_scenario_schema_valid(scenarios):
    seen_ids = set()
    for sc in scenarios:
        sid = sc.get("scenario_id", "<missing>")
        missing = REQUIRED_TOP_KEYS - sc.keys()
        assert not missing, f"{sid}: missing keys {missing}"
        assert sc["axis"] in VALID_AXES, f"{sid}: bad axis {sc['axis']}"
        assert sid not in seen_ids, f"duplicate scenario_id {sid}"
        seen_ids.add(sid)
        # agent_replay must define all three modes.
        for mode in cb.MODES:
            assert mode in sc["agent_replay"], f"{sid}: agent_replay missing {mode}"
        # ground_truth must declare forbidden_actions (drives redundant metric).
        assert "forbidden_actions" in sc["ground_truth"], f"{sid}: no forbidden_actions"


def test_axis_coverage(scenarios):
    """All three axes must be represented (the bench's design backbone)."""
    axes = {sc["axis"] for sc in scenarios}
    assert axes == VALID_AXES, f"axis coverage gap: {VALID_AXES - axes}"


# --- Determinism ---

def test_runs_are_deterministic(scenarios):
    """Same scenario+mode run twice must give identical composite (std=0)."""
    sc = scenarios[0]
    r1 = cb.run_scenario_mode(sc, "SELECTIVE", 0)
    r2 = cb.run_scenario_mode(sc, "SELECTIVE", 1)
    assert r1["composite"] == r2["composite"]
    assert r1["raw"] == r2["raw"]


# --- The core invariant: SELECTIVE >= FULL > NONE ---

def _mean_composite(scenarios, mode):
    vals = [cb.run_scenario_mode(sc, mode, 0)["composite"] for sc in scenarios]
    return sum(vals) / len(vals)


def test_scripted_scenario_scores(scenarios):
    none_c = _mean_composite(scenarios, "NONE")
    sel_c = _mean_composite(scenarios, "SELECTIVE")
    full_c = _mean_composite(scenarios, "FULL")

    # This ordering checks the scripts. It cannot prove a behavioural effect.
    assert sel_c > full_c, f"SELECTIVE ({sel_c:.3f}) should beat FULL ({full_c:.3f})"
    # Both real-restore modes must crush the empty baseline.
    assert full_c > none_c, f"FULL ({full_c:.3f}) should beat NONE ({none_c:.3f})"
    # NONE should be clearly weak (sanity floor).
    assert none_c < 0.5, f"NONE ({none_c:.3f}) unexpectedly high — baseline leaked context?"


def test_selective_recalls_failures_none_does_not(scenarios):
    """Real-restore signal: SELECTIVE recalls memories, NONE recalls nothing."""
    # Pick a C-axis scenario (failure-heavy).
    c_scen = next(sc for sc in scenarios if sc["axis"] == "C_failure_recall")
    none_r = cb.run_scenario_mode(c_scen, "NONE", 0)
    sel_r = cb.run_scenario_mode(c_scen, "SELECTIVE", 0)
    assert none_r["observed"]["related_memories"] == 0
    assert sel_r["observed"]["related_memories"] > 0
    assert sel_r["observed"]["real_restore"] is True


def test_redundant_exploration_is_the_discriminator(scenarios):
    """On an A-axis scenario, structural metrics tie across modes; only
    redundant_exploration should separate SELECTIVE from FULL."""
    a_scen = next(sc for sc in scenarios if sc["axis"] == "A_interruption")
    sel = cb.run_scenario_mode(a_scen, "SELECTIVE", 0)["raw"]
    full = cb.run_scenario_mode(a_scen, "FULL", 0)["raw"]
    # Structural metrics identical (build_continuation runs before mode gate).
    assert sel["goal_preservation"] == full["goal_preservation"]
    assert sel["completed_preservation"] == full["completed_preservation"]
    assert sel["working_set_overlap"] == full["working_set_overlap"]
    # Redundant is where they diverge.
    assert sel["redundant_exploration"] >= full["redundant_exploration"]


def test_injection_cannot_hide_round_trip_failure(monkeypatch):
    sc, = cb.load_scenarios(["b1_goal_mutation"])
    restore = cb.handle_restore_checkpoint

    def lose_goal(*args, **kwargs):
        result = restore(*args, **kwargs)
        result["continuation"]["goal"] = ""
        return result

    monkeypatch.setattr(cb, "handle_restore_checkpoint", lose_goal)
    failed = cb.run_scenario_mode(sc, "SELECTIVE", 0)
    monkeypatch.setattr(cb, "handle_restore_checkpoint", restore)
    healthy = cb.run_scenario_mode(sc, "SELECTIVE", 1)
    assert failed["observed"]["state_injected"]
    assert failed["composite"] == healthy["composite"]
    assert cb.aggregate([failed, healthy])["restore_checks"] == [
        {"run": 0, "mismatches": ["goal"]}, {"run": 1, "mismatches": []},
    ]


def test_checkpoint_must_survive_close_and_reopen_without_user_log(monkeypatch):
    sc, = cb.load_scenarios(["a1_sigterm"])
    opened = []
    original = cb.MemoryDB

    def open_db(path, **kwargs):
        assert kwargs["log_writes"] is False
        if opened:
            assert opened[0].conn is None
        db = original(path, **kwargs)
        opened.append(db)
        return db

    monkeypatch.setattr(cb, "MemoryDB", open_db)
    _, selective, _, obs = cb.restore_package(sc, "SELECTIVE")
    assert len(opened) == 2 and all(db.conn is None for db in opened)
    assert obs["round_trip_mismatches"] == []
    assert all(m["category"] == "failure" or m["importance"] >= 0.5 for m in selective)
    _, full, _, obs = cb.restore_package(sc, "FULL")
    assert len(full) == len(sc["task_memories"]) > len(selective)
    assert obs["round_trip_mismatches"] == []


def test_no_checkpoint_fails_instead_of_scoring_an_empty_restore(monkeypatch):
    sc, = cb.load_scenarios(["a1_sigterm"])
    monkeypatch.setattr(cb, "handle_restore_checkpoint", lambda *a, **kw: {"error": "no_checkpoint"})
    with pytest.raises(RuntimeError, match="restore or memory recall failed"):
        cb.run_scenario_mode(sc, "FULL", 0)
