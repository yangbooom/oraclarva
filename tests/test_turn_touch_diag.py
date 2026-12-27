"""Fast non-simulation regression checks on chemotaxis turn-transfer and touch_v5 diagnostics."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

DIAG_DIR = ROOT / "data/local/research98/turn_touch_diag"


def test_turn_touch_diag_artifacts_present_and_consistent():
    summary_path = DIAG_DIR / "summary.json"
    if not summary_path.exists():
        pytest.skip("turn_touch_diag summary.json not generated yet")

    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    # 1. Archived turn-transfer & chemotaxis L1 findings
    arch = summary["archived_turn_transfer"]
    assert arch["crawl_25_windows"]["n"] == 25
    assert arch["crawl_25_windows"]["rear_30deg_in_10s"] == 0
    assert arch["crawl_48_sweeps"]["n_complete"] == 43
    assert arch["crawl_48_sweeps"]["front_return_dominant"] == 37
    assert arch["hold_transfer_cut98"]["positive_seeds"] == 3

    chemo = arch["chemo_l1_summary"]
    assert chemo["seeds_0_3_l1_lt45"] == 4
    assert chemo["seeds_0_3_l1_total"] == 12
    assert chemo["by_bearing"]["180"]["seeds_0_5"]["late_lt_45_count"] == 1
    assert chemo["gate_off_max_sweeps"] == 0
    assert chemo["gate_off_max_abs_net_heading"] == 0.0

    # 2. touch_v5 replay seeds 0..5 parity and failure signatures
    touch_seeds = summary["touch_v5_replay"]["seeds"]
    assert [r["seed"] for r in touch_seeds] == [0, 1, 2, 3, 4, 5]
    by_seed = {r["seed"]: r for r in touch_seeds}

    # Seed 0: backup passes (-42.82), completes wave [25.650, 30.797], yet moves -147.47 / -12.63 um
    s0 = by_seed[0]
    assert abs(s0["backup_um"] - (-42.8245)) < 0.01
    assert abs(s0["resume_um"] - (-147.4686)) < 0.01
    assert abs(s0["recovery_projection_um"] - (-12.6297)) < 0.01
    assert len(s0["cycles_22_37"]) == 1
    assert len(s0["casts_22_37"]) == 4

    # Seeds 1 and 5: backup fails (> -20 um)
    assert by_seed[1]["backup_um"] > 100.0
    assert by_seed[5]["backup_um"] > 0.0
    # Seeds 2, 3, 4: both backup (< -20) and resume (> +20) succeed
    for s in (2, 3, 4):
        assert by_seed[s]["backup_um"] < -20.0
        assert by_seed[s]["resume_um"] > 20.0

    # 3. Targeted chemotaxis replay confirms unwind dominance, steering=0, and tonic over-suppression
    cases = summary["chemo_replay"]["cases"]
    assert len(cases) == 4
    for c in cases:
        assert c["replay_casts"] == c["ref_casts"]
        assert c["replay_waves"] == c["ref_waves"]
        assert c["unwind_dominant_count"] == c["n_complete_sweeps_40deg"]
        assert c["net_gate_drive_positive_frac"] < 0.05
        assert c["net_gate_drive_mean"] < 0.0

    # 4. Compact 10ms npz archives exist
    assert (DIAG_DIR / "touch_10ms.npz").exists()
    assert (DIAG_DIR / "chemo_10ms.npz").exists()
    with np.load(DIAG_DIR / "touch_10ms.npz") as z:
        assert z["seed0_xy_10ms"].shape == (4000, 13, 2)
    with np.load(DIAG_DIR / "chemo_10ms.npz") as z:
        assert z["s0_b180_xy_10ms"].shape == (12000, 13, 2)
