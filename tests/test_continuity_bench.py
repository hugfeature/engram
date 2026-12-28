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


def test_same_action_scores_across_all_builtin_scenarios(scenarios):
    """Changing the script must not be mistaken for a change in recovery."""
    by_id = {}
    for sc in scenarios:
        by_id[sc["scenario_id"]] = {}
        for mode in cb.RESTORE_MODES:
            run = cb.run_scenario_mode(sc, mode, 0)
            assert not cb.memory_error(run["observed"]["memory_check"])
            assert run["observed"]["round_trip_mismatches"] == []
            assert run["composite"] == run["by_script"][mode]["composite"]
            by_id[sc["scenario_id"]][mode] = cb.aggregate([run])
    control = cb.matched_controls(by_id, 1)
    assert control["pairs"] == 2 * len(scenarios)
    assert control["different"] == []
    assert control["mean"]["SELECTIVE"] == control["mean"]["FULL"]
    assert control["mean"]["FULL"]["SELECTIVE"] != control["mean"]["FULL"]["FULL"]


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


def test_matched_controls_detect_differences_hidden_by_equal_means():
    def group(first, second):
        return {"by_script": [
            {k: {"composite": score, "raw": {"goal": score}} for k in cb.RESTORE_MODES}
            for score in (first, second)
        ]}
    data = {"example": {"SELECTIVE": group(0, 1), "FULL": group(1, 0)}}
    control = cb.matched_controls(data, 2)
    assert control["mean"]["SELECTIVE"] == control["mean"]["FULL"]
    assert len(control["different"]) == 4
    with pytest.raises(ValueError, match="missing paired run"):
        cb.matched_controls(data, 3)


def test_memory_audit_handles_forced_failures_caps_and_same_count_substitutions():
    inputs = [(i, {"content": str(i), "importance": 0.8}) for i in range(24)]
    inputs[22] = (22, {"content": "failure", "importance": 0.1, "category": "failure"})
    inputs[23] = (23, {"content": "noise", "importance": 0.1})

    def recall(ids):
        return [{"memory_id": i, "content": inputs[i][1]["content"],
                 "importance": inputs[i][1]["importance"],
                 "category": inputs[i][1].get("category", "fact")} for i in ids]

    assert not cb.memory_error(cb.check_memories(inputs, recall(range(4, 24)), "FULL"))
    assert not cb.memory_error(cb.check_memories(inputs, recall(range(13, 23)), "SELECTIVE"))
    records = recall(range(14, 24))
    records[1]["content"] = "changed"
    records[2] = records[0].copy()
    result = cb.check_memories(inputs, records, "SELECTIVE")
    assert result["expected"] == result["received"] == 10
    assert result["unexpected"] == [23]
    assert result["missing"] == [13, 16]
    assert result["duplicate"] == [14]
    assert result["changed"] == [15]
    assert cb.memory_error(result)


def test_core_persists_early_recall_failure_and_withholds_comparison(monkeypatch, tmp_path):
    restore = cb.handle_restore_checkpoint
    calls = []

    def substitute(*args, **kwargs):
        result = restore(*args, **kwargs)
        if not calls:
            result["related_memories"][0]["memory_id"] = -100
        calls.append(True)
        return result

    monkeypatch.setattr(cb, "handle_restore_checkpoint", substitute)
    prefix = tmp_path / "audit"
    monkeypatch.setattr(sys, "argv", ["core", "--scenarios", "a1_sigterm", "--mode", "selective",
                                     "--runs", "2", "--out", str(prefix)])
    with pytest.raises(SystemExit, match="memory mismatch"):
        cb.main()
    report = json.loads(prefix.with_suffix(".json").read_text())
    failure, = report["memory_audit"]["failures"]
    assert failure["run"] == 0 and failure["unexpected"] == [-100]
    assert "matched_actions" not in report
    assert "Comparison withheld" in prefix.with_suffix(".md").read_text()


def test_requested_scenarios_must_all_exist():
    with pytest.raises(ValueError, match="typo"):
        cb.load_scenarios(["a1_sigterm", "typo"])


def test_empty_script_cannot_get_a_perfect_score(scenarios):
    bad = dict(scenarios[0], agent_replay={"NONE": []})
    with pytest.raises(ValueError, match="invalid scripted actions"):
        cb.run_scenario_mode(bad, "NONE", 0)
