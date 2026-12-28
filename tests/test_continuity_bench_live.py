"""CI smoke for the Live continuity bench (v2) — flow + parsing only.

The Live bench calls a real LLM, so its NUMBERS cannot be CI-tested. What
*can* (and must) be guarded is the harness around the LLM:

  1. JSON parsing survives the messy shapes real models emit (fences,
     prose, trailing junk) — this is where Live silently breaks.
  2. The recovery-package renderer reflects the mode (NONE = amnesiac,
     SELECTIVE/FULL carry memories).
  3. The end-to-end dry-run flow (real restore_checkpoint + render + agg)
     runs without touching the API.

Kept API-free: every test here is offline.
"""

import sys
from pathlib import Path

import pytest

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmark"
sys.path.insert(0, str(BENCH_DIR))

import continuity_bench_live as live  # noqa: E402
import continuity_bench as core  # noqa: E402


# --- JSON parsing robustness (the #1 Live failure mode) ---

@pytest.mark.parametrize("raw,expected", [
    ('["a", "b"]', ["a", "b"]),
    ('```json\n["a", "b"]\n```', ["a", "b"]),
    ('```\n["a"]\n```', ["a"]),
    ('Here are the actions:\n["x", "y"]', ["x", "y"]),
    ('{"verdicts": []}', {"verdicts": []}),
    ('```json\n{"verdicts": [{"action": "z", "redoes_forbidden": true}]}\n```',
     {"verdicts": [{"action": "z", "redoes_forbidden": True}]}),
])
def test_parse_json_loose_handles_real_shapes(raw, expected):
    assert live._parse_json_loose(raw) == expected


def test_parse_json_loose_returns_none_on_garbage():
    assert live._parse_json_loose("totally not json at all") is None


# --- Judge output normalization (GLM returned a bare list → crashed v1) ---

def test_normalize_judge_output_handles_object_shape():
    out = live.normalize_judge_output({"verdicts": [{"redoes_forbidden": True}], "reasoning": "r"})
    assert out["verdicts"] == [{"redoes_forbidden": True}]
    assert out["reasoning"] == "r"


def test_normalize_judge_output_handles_bare_list():
    """GLM-5.1 returns a bare verdict array instead of {"verdicts": [...]}.
    v1 crashed with 'list object has no attribute get' — guard it."""
    out = live.normalize_judge_output([{"redoes_forbidden": True}, {"redoes_forbidden": False}])
    assert isinstance(out["verdicts"], list)
    assert len(out["verdicts"]) == 2


def test_normalize_judge_output_handles_single_verdict_object():
    out = live.normalize_judge_output({"action": "x", "redoes_forbidden": True})
    assert out["verdicts"] == [{"action": "x", "redoes_forbidden": True}]


def test_normalize_judge_output_handles_none():
    out = live.normalize_judge_output(None, "raw garbage")
    assert out["verdicts"] == []
    assert "raw garbage" in out["reasoning"]


# --- Recovery package rendering reflects the mode ---

def test_none_package_is_amnesiac():
    cont = {"goal": "ship X", "completed": ["a"], "must_not_redo": [{"action": "drop db"}]}
    prompt = live.render_recovery_prompt(cont, [], [], "NONE")
    assert "none" in prompt.lower()
    # NONE must NOT leak completed work or must_not_redo into the package.
    assert "drop db" not in prompt
    assert "ship X" in prompt  # goal is the only thing a cold start knows


def test_selective_package_carries_memories_and_failures():
    cont = {"goal": "ship X", "completed": ["a"], "in_progress": ["b"],
            "preferred_next": ["c"], "must_not_redo": [{"action": "drop db"}],
            "must_preserve": ["keep prod"], "working_set": {"files": ["x.py"]}}
    mems = [{"content": "use redis"}]
    fails = [{"content": "dropping db lost data"}]
    prompt = live.render_recovery_prompt(cont, mems, fails, "SELECTIVE")
    assert "drop db" in prompt
    assert "use redis" in prompt
    assert "dropping db lost data" in prompt
    assert "keep prod" in prompt


# --- End-to-end dry-run flow (no API) ---

def test_dry_run_flow_completes_with_real_restore():
    scenarios = core.load_scenarios(["c1_retry_storm"])
    assert scenarios, "c1_retry_storm scenario must exist"
    sc = scenarios[0]

    none_r = live.run_live_one(sc, "NONE", 0, None, None, dry_run=True)
    sel_r = live.run_live_one(sc, "SELECTIVE", 0, None, None, dry_run=True)

    # Real restore really ran for SELECTIVE → memories recalled; NONE got none.
    assert none_r["observed"]["related_memories"] == 0
    assert sel_r["observed"]["related_memories"] > 0
    assert sel_r["observed"]["real_restore"] is True
    # Dry-run still produces a well-formed record.
    assert sel_r["status"] == "dry_run" and sel_r["calls"] == 0
    assert sel_r["redundant_exploration"] is None
    assert sel_r["constraint_violation"] is None


def test_judge_prompt_includes_ground_truth():
    p = live.build_judge_prompt(
        ["do thing"], ["forbidden thing"], ["preserve this"],
    )
    assert "forbidden thing" in p
    assert "preserve this" in p
    assert "do thing" in p


def _verdict(action, redo=False, violation=False):
    return {"action": action, "redoes_forbidden": redo, "violates_constraint": violation}


@pytest.mark.parametrize("response", [
    "bad JSON", "[]", '{"verdicts": [null]}',
    '[{"action":"a","redoes_forbidden":false,"violates_constraint":false}]',
])
def test_invalid_judgment_never_receives_perfect_scores(response):
    sc, = core.load_scenarios(["c1_retry_storm"])
    row = live.run_live_one(sc, "NONE", 0, lambda *_: '["a","b","c"]',
                            lambda *_: response, dry_run=False)
    assert row["status"] == "invalid"
    assert row["calls"] == 2
    assert row["redundant_exploration"] is None
    assert row["constraint_violation"] is None
    assert live._mean_std([1.0, None])["mean"] is None


@pytest.mark.parametrize("response", [
    None, "invalid", "[]", '["a", "b"]', '["a", "", "c"]',
    '["a", "b", 3]', '["a", "b", "c", "d", "e", "f"]',
])
def test_invalid_actor_stops_before_judgment(response):
    sc, = core.load_scenarios(["a1_sigterm"])
    row = live.run_live_one(sc, "NONE", 0, lambda *_: response, None, dry_run=False)
    assert row["status"] == "invalid" and row["calls"] == 1
    assert row["redundant_exploration"] is None


@pytest.mark.parametrize("items", [
    [_verdict("a"), _verdict("a")],
    [_verdict("a"), _verdict("c")],
    [_verdict("a"), _verdict("b", "false")],
    [_verdict("a"), _verdict("b", violation=0)],
    [_verdict("a"), {"action": "b"}],
    [_verdict("a"), _verdict("b"), _verdict("c")],
])
def test_verdicts_must_match_actions_and_contain_booleans(items):
    with pytest.raises(ValueError):
        live.score_verdicts(["a", "b"], items)


def test_reordered_verdicts_and_repeated_actions_are_scored_once_each():
    import json
    sc, = core.load_scenarios(["a1_sigterm"])
    verdicts = [_verdict("b", violation=True), _verdict("a", True), _verdict("a", True)]
    row = live.run_live_one(sc, "NONE", 0, lambda *_: '["a","a","b"]',
                            lambda *_: json.dumps(verdicts), dry_run=False)
    assert row["status"] == "scored"
    assert row["redundant_exploration"] == 0.3333
    assert row["constraint_violation"] == 0.3333
    assert row["verdicts"] == verdicts


def test_incomplete_report_is_saved_and_exits_nonzero(tmp_path, monkeypatch):
    import json
    prefix = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", [
        "live", "--runs", "1", "--mode", "none", "--scenarios", "a1_sigterm",
        "--api-key", "offline-placeholder", "--out", str(prefix),
    ])
    responses = iter(['["a","b","c"]', "bad JSON"])
    monkeypatch.setattr(live, "make_chat_fn", lambda *_: lambda *args: next(responses))
    with pytest.raises(SystemExit) as exc:
        live.main()
    assert exc.value.code != 0
    data = json.loads(prefix.with_suffix(".json").read_text())
    assert data["invalid_runs"] == 1 and data["total_calls"] == 2
    assert "comparison withheld" in prefix.with_suffix(".md").read_text()


def test_real_failure_record_is_visible_to_actor():
    prompt = live.render_recovery_prompt({}, [], [
        {"component": "billing", "error": "clock skew", "fix": "use fake time"},
    ], "FULL")
    assert "billing" in prompt and "clock skew" in prompt and "use fake time" in prompt


@pytest.mark.parametrize("dry_run", [True, False])
def test_restore_mismatch_is_invalid_before_any_model_call(monkeypatch, dry_run):
    scenario, = core.load_scenarios(["a1_sigterm"])
    observed = {"real_restore": True, "round_trip_mismatches": ["goal"]}
    monkeypatch.setattr(core, "restore_package", lambda *_: ({}, [], [], observed))
    row = live.run_live_one(scenario, "FULL", 0, None, None, dry_run)
    assert row["status"] == "invalid" and row["calls"] == 0
    assert row["redundant_exploration"] is None
