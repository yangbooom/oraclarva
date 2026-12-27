#!/usr/bin/env python3
"""Separate geometric bend projection, physical pad-floor contact slip, and A2 deficit in Step 98 Seed 1 crawl.

Reads ``crawl_v98/seed0..5.npz``, ``crawl_v98.json``, and the contact-slip
diagnostic artifact ``data/local/research98/seed1_diag/contact_slip_summary.json``
(running ``diagnose_contact_slip.py`` only if missing), and saves the full
three-factor breakdown to ``data/local/research98/seed1_diag/seed1_stride_summary.json``.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from cast_retreat_phase import split as split_anterior  # noqa: E402
from run_brain_crawl import SEGS, interval_audit  # noqa: E402

ARCHIVE = ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98"
OUT_DIR = ROOT / "data/local/research98/seed1_diag"


def _bend_deg(pose_xy: np.ndarray) -> float:
    h = pose_xy[0] - pose_xy[3]
    r = pose_xy[6] - pose_xy[12]
    return float((np.degrees(np.arctan2(h[1], h[0]) - np.arctan2(r[1], r[0])) + 180.0) % 360.0 - 180.0)


def _straightened_centroid(pose_xy: np.ndarray) -> np.ndarray:
    """Keep nodes 6..12 and extend nodes 5..0 straight along the rear (12->6) axis."""
    r = pose_xy[6] - pose_xy[12]
    u = r / np.linalg.norm(r)
    seg_lens = np.linalg.norm(np.diff(pose_xy, axis=0), axis=1)
    q = pose_xy.copy()
    for j in range(5, -1, -1):
        q[j] = q[j + 1] + seg_lens[j] * u
    return q.mean(0)


def _interp_pose(nodes_10ms: np.ndarray, ms: int) -> np.ndarray:
    k, j = divmod(ms, 10)
    if j == 0 or k + 1 >= len(nodes_10ms):
        return nodes_10ms[min(k, len(nodes_10ms) - 1)]
    return nodes_10ms[k] + (nodes_10ms[k + 1] - nodes_10ms[k]) * (j / 10.0)


def analyze_geometry_and_a2(seed: int) -> list[dict]:
    with np.load(ARCHIVE / f"seed{seed}.npz") as z:
        spikes = {n: z[f"spikes_{n}"] for n in SEGS}
        casts = z["casts"]
        nodes = z["nodes_um"].astype(float)
        lengths = z["lengths_um"].astype(float)
    cycles, _ = interval_audit(spikes)
    rows = []
    for idx, (a, b) in enumerate(cycles):
        times = [a] + [int(spikes[n][(spikes[n] > a) & (spikes[n] < b)].item()) for n in SEGS[2:]] + [b]
        dt = np.diff(times).tolist()
        is_normal = all(300 <= x <= 900 for x in dt[:4])
        p0 = _interp_pose(nodes, a)
        p1 = _interp_pose(nodes, b)
        stride_um = float(np.linalg.norm(p1.mean(0) - p0.mean(0)))
        straight_stride_um = float(np.linalg.norm(_straightened_centroid(p1) - _straightened_centroid(p0)))
        rear_disp_um = float(np.linalg.norm(p1[6:].mean(0) - p0[6:].mean(0)))

        # 10 ms step projection and anterior retreat decomposition
        t_grid = np.r_[a, np.arange((a // 10 + 1) * 10, b, 10), b]
        f = (t_grid % 10 / 10.0).reshape(-1, 1, 1)
        p_grid = nodes[t_grid // 10] * (1.0 - f) + nodes[np.minimum(t_grid // 10 + 1, len(nodes) - 1)] * f
        f_len = (t_grid % 10 / 10.0).reshape(-1, 1)
        l_grid = lengths[t_grid // 10] * (1.0 - f_len) + lengths[np.minimum(t_grid // 10 + 1, len(lengths) - 1)] * f_len
        _, q_step, parts = split_anterior(p_grid, l_grid)
        retreat_mask = q_step < 0.0
        retreat_parts = parts[retreat_mask].sum(0) if retreat_mask.any() else np.zeros(4)

        a2_slice = lengths[(a + 9) // 10 : (b + 9) // 10, 5]
        rows.append({
            "cycle_index": idx,
            "start_ms": int(a),
            "end_ms": int(b),
            "dt_ms": dt,
            "normal_intervals": is_normal,
            "pre_first_omission": bool(b < 34611),
            "cast_count": int(((casts >= a) & (casts < b)).sum()),
            "stride_um": stride_um,
            "straight_stride_um": straight_stride_um,
            "bend_projection_loss_um": straight_stride_um - stride_um,
            "rear_disp_um": rear_disp_um,
            "net_advance_um": float(q_step.sum()),
            "advance_pos_um": float(q_step.clip(min=0.0).sum()),
            "retreat_neg_um": float(q_step.clip(max=0.0).sum()),
            "retreat_anchor_um": float(retreat_parts[0]),
            "retreat_shortening_um": float(retreat_parts[1]),
            "retreat_shape_um": float(retreat_parts[2]),
            "retreat_rear_um": float(retreat_parts[3]),
            "bend_start_deg": _bend_deg(p0),
            "bend_end_deg": _bend_deg(p1),
            "a2_lmax_um": float(a2_slice.max()),
            "a2_lmin_um": float(a2_slice.min()),
            "a2_contraction_pct": float(100.0 * (1.0 - a2_slice.min() / a2_slice.max())),
        })
    return rows


def build_summary(contact_data: dict) -> dict:
    report = json.loads(ARCHIVE.with_suffix(".json").read_text())
    geom_by_seed = {s: analyze_geometry_and_a2(s) for s in range(6)}

    # Seed 1 detailed breakdown
    s1_geom = geom_by_seed[1]
    s1_contact = contact_data["seeds"][1]["cycles"]
    assert len(s1_geom) == len(s1_contact)
    s1_merged = []
    for g, c in zip(s1_geom, s1_contact, strict=True):
        s1_merged.append({
            **g,
            "head_slip_fwd_um_s": c["groups"]["head_0_3"]["loaded_slip_fwd_um_s"],
            "head_swing_mean": c["groups"]["head_0_3"]["mean_swing_factor"],
            "mid_swing_mean": c["groups"]["mid_4_8"]["mean_swing_factor"],
            "mid_stick_sat_lat_frac": c["groups"]["mid_4_8"]["stick_sat_lat_frac"],
            "a2_post_spike_max_relax_s_1": c["a2_post_spike_max_relax_s_1"],
            "a2_hold_asym_nA": c["a2_hold_asym_mean"] * 1e9,
        })

    pre_omission = [c for c in s1_merged if c["pre_first_omission"]]
    normal_cycles = [c for c in s1_merged if c["normal_intervals"]]
    phase_slip_cycles = [c for c in s1_merged if c["dt_ms"][2] > 900]

    # Compare Seed 1 node-level contact metrics vs mean of Seeds 0, 2, 3, 4, 5
    s1_nodes = contact_data["seeds"][1]["node_summary"]
    other_nodes = [contact_data["seeds"][i]["node_summary"] for i in (0, 2, 3, 4, 5)]
    node_comparison = []
    for i in range(13):
        oth = {k: float(np.mean([x[i][k] for x in other_nodes])) for k in s1_nodes[i] if k != "node"}
        node_comparison.append({
            "node": i,
            "seed1": s1_nodes[i],
            "others_mean": oth,
        })

    # Cast vs straight normal cycles across all 6 seeds (97 cycles)
    all_normal_cast, all_normal_straight = [], []
    for s in range(6):
        for g in geom_by_seed[s]:
            if not g["normal_intervals"]:
                continue
            (all_normal_cast if g["cast_count"] > 0 else all_normal_straight).append(g)

    per_seed_summary = {}
    for s in range(6):
        sr = report["runs"][s]
        ws = contact_data["seeds"][s]["window_slip"]
        per_seed_summary[str(s)] = {
            "official_stride_um": sr["all_cycles"]["stride_um"],
            "official_a2_pct": sr["all_cycles"]["contraction_percent"]["A2"],
            "cast_spikes": sr["cast_spikes"],
            "post_cast_2s_ms": ws["post_cast_2s"]["head_0_3"]["ms"],
            "post_cast_head_slip_fwd_um_s": ws["post_cast_2s"]["head_0_3"]["loaded_slip_fwd_um_s"],
            "quiet_head_slip_fwd_um_s": ws["quiet"]["head_0_3"]["loaded_slip_fwd_um_s"],
            "n_normal_cycles": sum(1 for g in geom_by_seed[s] if g["normal_intervals"]),
            "n_normal_lt140": sum(1 for g in geom_by_seed[s] if g["normal_intervals"] and g["stride_um"] < 140.0),
        }

    return {
        "seed1_official_stride_um": report["runs"][1]["all_cycles"]["stride_um"],
        "seed1_official_a2_pct": report["runs"][1]["all_cycles"]["contraction_percent"]["A2"],
        "seed1_pre_omission_count": len(pre_omission),
        "seed1_pre_omission_lt140": sum(1 for c in pre_omission if c["stride_um"] < 140.0),
        "seed1_normal_count": len(normal_cycles),
        "seed1_normal_lt140": sum(1 for c in normal_cycles if c["stride_um"] < 140.0),
        "seed1_phase_slip_count": len(phase_slip_cycles),
        "seed1_cycles": s1_merged,
        "node_comparison_seed1_vs_others": node_comparison,
        "per_seed_summary": per_seed_summary,
        "normal_97_cycles_count": len(all_normal_cast) + len(all_normal_straight),
        "cast_vs_straight_contact_diff": contact_data["cast_vs_straight_mean"],
        "cast_vs_straight_geom_retreat_mean": {
            "n_cast": len(all_normal_cast),
            "n_straight": len(all_normal_straight),
            "cast_retreat_shape_um_mean": float(np.mean([c["retreat_shape_um"] for c in all_normal_cast])),
            "cast_retreat_anchor_um_mean": float(np.mean([c["retreat_anchor_um"] for c in all_normal_cast])),
            "cast_retreat_shortening_um_mean": float(np.mean([c["retreat_shortening_um"] for c in all_normal_cast])),
            "cast_retreat_rear_um_mean": float(np.mean([c["retreat_rear_um"] for c in all_normal_cast])),
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--contact-json", type=Path, default=OUT_DIR / "contact_slip_summary.json")
    args = parser.parse_args(argv)

    if not args.contact_json.exists():
        import diagnose_contact_slip  # noqa: PLC0415

        diagnose_contact_slip.main(["--seeds", "0", "1", "2", "3", "4", "5", "--workers", "2"])

    contact_data = json.loads(args.contact_json.read_text())
    summary = build_summary(contact_data)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "seed1_stride_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "saved": str(out_path),
        "seed1_official_stride_um": summary["seed1_official_stride_um"],
        "seed1_pre_omission_lt140": f"{summary['seed1_pre_omission_lt140']}/{summary['seed1_pre_omission_count']}",
        "seed1_normal_lt140": f"{summary['seed1_normal_lt140']}/{summary['seed1_normal_count']}",
        "cast_vs_straight_contact_diff": summary["cast_vs_straight_contact_diff"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
    raise SystemExit(main())
