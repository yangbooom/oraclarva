import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from gradient_gap import contrast, summary
from keystone_gradient_audit import build_report, head_angle_deg
from keystone_gradient_pilot import KEYSTONE_SKIDS, MAX_WORKERS, OUT_ROOT, PARITY_TOL_UM
from keystone_gradient_score import score_all, summarize_turn_opportunity, turn_metrics


def _synthetic_trace(angle_deg: float = 0.0, cast_at: int | None = None, bend_at: int = 0) -> np.ndarray:
    trace = np.zeros((20000, 46), dtype=np.float64)
    # Place node 3 at (0, 0) and node 0 at (-cos(a), sin(a)) * 1e-4 m
    rad = np.radians(angle_deg)
    trace[:bend_at, 0] = -1e-4
    trace[bend_at:, 0] = -np.cos(rad) * 1e-4
    trace[bend_at:, 1] = np.sin(rad) * 1e-4
    if cast_at is not None:
        trace[cast_at, 45] = 1.0
    return trace


def test_offline_cross_audit_invariants():
    rep = build_report()
    for cond in ("paired", "gap"):
        assert len(rep["uniform_5s_keystone"][cond]) == 6
        assert len(rep["gradient_20s"][cond]) == 6
        assert sum(r["n_trials"] for r in rep["gradient_20s"][cond]) == 192
    assert rep["order_timing"]["total_rows"] == 96
    silent = rep["silent_14_cases"]
    assert silent["total_cases"] == 14
    assert silent["by_seed"] == {3: 6, 5: 8}
    assert silent["no_axial_spike_diff_cases"] == 7
    assert silent["neuron43_only_cases"] == 7
    assert silent["total_non_common_spikes"] == 20
    assert silent["arrivals_within_50ms"] == 0
    assert silent["arrivals_148_to_4102ms"] == 19
    assert silent["censored_before_end_268ms"] == 1
    assert silent["circuit_invariants"]["exc_to_a56"] == [(0, 18, 0), (9, 17, 570), (10, 18, 600)]


def test_turn_metrics_and_denominator_kept():
    assert np.isclose(head_angle_deg(_synthetic_trace(35.0))[0], 35.0)
    assert np.isclose(head_angle_deg(_synthetic_trace(-35.0))[0], -35.0)

    # Reward (m=0), A+ (b=0), probe A (a=0), +gy (+5000): expected Y is +1
    tm_pos = turn_metrics(_synthetic_trace(35.0, cast_at=6000, bend_at=6000), gy=5000, m=0, a=0, b=0)
    assert tm_pos["bend30_20s"] and not tm_pos["bend30_5s"]
    assert tm_pos["cast_20s"] and not tm_pos["cast_5s"]
    assert tm_pos["turn_sign"] == 1 and tm_pos["vs_valence"] == "aligned"

    # Punishment (m=1), A+ (b=0), probe A (a=0), +gy (+5000): expected Y is -1
    tm_pun = turn_metrics(_synthetic_trace(35.0), gy=5000, m=1, a=0, b=0)
    assert tm_pun["vs_valence"] == "opposed"

    # Non-turning trial stays in denominator
    tm_none = turn_metrics(_synthetic_trace(10.0), gy=5000, m=0, a=0, b=0)
    assert not tm_none["bend30_20s"] and tm_none["turn_sign"] == 0 and tm_none["vs_valence"] == "no_turn"

    turns = np.empty((2, 2, 6, 2, 2, 2, 2), dtype=object)
    turns[:] = tm_none
    turns[0, 0, 0, 0, 0, 0, 0] = tm_pos
    turns[0, 0, 0, 0, 0, 0, 1] = tm_pos
    summary_turns = summarize_turn_opportunity({"paired": turns})
    seed0 = summary_turns["paired"]["intact"][0]
    assert seed0["n_trials"] == 32
    assert seed0["vs_valence"] == {"aligned": 2, "opposed": 0, "no_turn": 30}
    assert seed0["valence_aligned_rate_all"] == pytest.approx(2 / 32)
    assert seed0["valence_aligned_rate_turning"] == pytest.approx(1.0)
    assert seed0["mirror_pairs"]["same_anatomical_side"] == 1
    assert seed0["mirror_pairs"]["neither"] == 15


def test_reciprocal_contrast_and_worker_cap():
    assert MAX_WORKERS == 4
    assert KEYSTONE_SKIDS == (5030808, 10831005)
    # Verify 4-contrast reciprocal Y displacement + punishment inversion + paired-gap adjustment
    paired = np.zeros((2, 6, 2, 2, 2, 2))
    gap = np.zeros((2, 6, 2, 2, 2, 2))
    for s in range(5):
        paired[0, s, :, 0, 0, 1] = 10.0
        paired[0, s, :, 1, 1, 1] = 10.0
        paired[1, s, :, 0, 0, 0] = 10.0
        paired[1, s, :, 1, 1, 0] = 10.0
    cp = contrast(paired)
    cg = contrast(gap)
    assert summary(cp)["supported"] is True
    assert summary(cp - cg)["joint"] == 5


def test_pilot_artifacts_and_intact_replay_parity():
    parity_path = OUT_ROOT / "intact_parity.json"
    score_path = OUT_ROOT / "score.json"
    assert parity_path.exists(), "Run tools/keystone_gradient_pilot.py first"
    assert score_path.exists(), "Run tools/keystone_gradient_score.py first"

    parity = json.loads(parity_path.read_text())
    assert parity["checked"] >= 12
    assert parity["max_center_diff_um"] <= PARITY_TOL_UM
    assert parity["max_pose_diff_um"] <= PARITY_TOL_UM

    for regime in ("paired", "gap"):
        files = list((OUT_ROOT / regime).glob("*.npz"))
        assert len(files) == 192

    report = score_all(out_root=OUT_ROOT, check_parity=True)
    saved = json.loads(score_path.read_text())
    assert report["falsification"] == saved["falsification"]
    assert report["displacement"]["center"]["paired"]["intact"]["joint"] == 0
