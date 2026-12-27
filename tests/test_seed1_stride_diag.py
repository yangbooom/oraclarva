"""Fast non-simulation regression checks on Step 98 Seed 1 stride & contact-slip diagnostics."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from diagnose_seed1_stride import _bend_deg, _straightened_centroid  # noqa: E402

DIAG_DIR = ROOT / "data/local/research98/seed1_diag"


def test_straightened_centroid_preserves_rear_and_removes_bend():
    # Straight body along -x (nodes 0..12 at x=0..12)
    straight = np.column_stack([np.arange(13, dtype=float), np.zeros(13)])
    assert abs(_bend_deg(straight)) < 1e-9
    np.testing.assert_allclose(_straightened_centroid(straight), straight.mean(0), atol=1e-9)

    # Bent anterior (nodes 0..5 rotated 90 deg toward +y)
    bent = straight.copy()
    for i in range(6):
        bent[i] = [6.0, 6.0 - i]
    assert abs(_bend_deg(bent) - (-90.0)) < 1e-9 or abs(abs(_bend_deg(bent)) - 90.0) < 1e-9
    np.testing.assert_allclose(_straightened_centroid(bent), straight.mean(0), atol=1e-9)


def test_seed1_stride_and_contact_slip_artifacts():
    contact_path = DIAG_DIR / "contact_slip_summary.json"
    stride_path = DIAG_DIR / "seed1_stride_summary.json"
    if not contact_path.exists() or not stride_path.exists():
        pytest.skip("Seed 1 diagnostic artifacts not generated yet")

    contact = json.loads(contact_path.read_text(encoding="utf-8"))
    stride = json.loads(stride_path.read_text(encoding="utf-8"))

    # Exact parity across all 6 seeds (0..5)
    assert [s["seed"] for s in contact["seeds"]] == [0, 1, 2, 3, 4, 5]
    assert all(s["exact_parity"] for s in contact["seeds"])

    # Seed 1 headline deficits
    assert abs(stride["seed1_official_stride_um"] - 92.13050131854268) < 1e-6
    assert abs(stride["seed1_official_a2_pct"] - 40.7107470227322) < 1e-6
    assert stride["seed1_pre_omission_count"] == 3
    assert stride["seed1_pre_omission_lt140"] == 3
    assert stride["seed1_normal_count"] == 6
    assert stride["seed1_normal_lt140"] == 5
    assert stride["normal_97_cycles_count"] == 97

    # Cast-cycle propulsion loss (~ -49.11 um) and retreat (~ -46.47 um)
    cdiff = stride["cast_vs_straight_contact_diff"]
    assert -51.0 < cdiff["net_advance_diff_um"] < -47.0
    assert -48.0 < cdiff["retreat_diff_um"] < -44.0

    # Seed 1 spends ~41% of 120s in post-cast 2s slip windows, and head forward slip drops sharply
    s1_meta = stride["per_seed_summary"]["1"]
    assert s1_meta["cast_spikes"] == 63
    assert s1_meta["post_cast_2s_ms"] > 45000
    assert s1_meta["post_cast_head_slip_fwd_um_s"] < 0.5 * s1_meta["quiet_head_slip_fwd_um_s"]

    # Nodes 2..5 show depressed swing factor and elevated lateral stick saturation in Seed 1
    for node_cmp in stride["node_comparison_seed1_vs_others"][2:6]:
        assert node_cmp["seed1"]["swing_mean"] < node_cmp["others_mean"]["swing_mean"]
        assert node_cmp["seed1"]["stick_sat_lat_frac"] > node_cmp["others_mean"]["stick_sat_lat_frac"]

    # Compact 10ms npz exists for all 6 seeds
    for seed in range(6):
        npz_path = DIAG_DIR / f"seed{seed}_contact_10ms.npz"
        assert npz_path.exists()
        with np.load(npz_path) as z:
            assert z["normal_nN"].shape == (12000, 13)
            assert z["hold_trace"].shape == (12000, 18)
