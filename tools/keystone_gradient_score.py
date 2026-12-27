"""Score and cross-audit the 20 s Keystone (5030808, 10831005) gradient ablation pilot.

Offline-only (0 simulations): reads archived 384 intact trajectories (motion/, motion_gap/)
and 384 cut trajectories (keystone_gradient/{paired,gap}/) using the pre-registered formulas.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from balanced_valence import DEST
from gradient_gap import contrast, summary
from indexed_kinematics import components
from keystone_gradient_audit import head_angle_deg

OUT_ROOT = DEST / "keystone_gradient"
KEYSTONE_SKIDS = np.array([5030808, 10831005], dtype=np.int64)
PARITY_TOL_UM = 1e-8


def turn_metrics(trace: np.ndarray, gy: int, m: int, a: int, b: int) -> dict:
    cast = trace[:, 45] > 0
    angle = head_angle_deg(trace)
    hit = np.flatnonzero(np.abs(angle) >= 30)
    if hit.size:
        t0 = int(hit[0])
        ts = int(np.sign(angle[t0]))
        grad_sign = int(np.sign(gy))
        exp_y = (1 if a == b else -1) * (-1 if m else 1) * grad_sign
        vs_gy = "same_as_gy" if ts == grad_sign else "opp_gy"
        vs_val = "aligned" if ts == exp_y else "opposed"
    else:
        t0 = -1
        ts = 0
        vs_gy = "no_turn"
        vs_val = "no_turn"
    return dict(
        cast_5s=bool(cast[:5000].any()),
        cast_20s=bool(cast.any()),
        bend30_5s=bool(0 <= t0 < 5000),
        bend30_20s=bool(t0 >= 0),
        t0=t0,
        turn_sign=ts,
        vs_gy=vs_gy,
        vs_valence=vs_val,
    )


def load_panels(out_root: Path = OUT_ROOT, check_parity: bool = True) -> dict:
    parity_report = None
    parity_path = out_root / "intact_parity.json"
    if check_parity:
        if not parity_path.exists():
            raise FileNotFoundError(f"Missing intact parity verification: {parity_path}")
        parity_report = json.loads(parity_path.read_text())
        if (
            parity_report["max_center_diff_um"] > PARITY_TOL_UM
            or parity_report["max_pose_diff_um"] > PARITY_TOL_UM
            or parity_report["checked"] < 12
        ):
            raise ValueError(f"Intact parity verification failed: {parity_report}")

    shape = (2, 2, 6, 2, 2, 2, 2)  # arm (intact, cut), m, s, i, b, a, j
    data = {}
    for r_idx, regime in enumerate(("paired", "gap")):
        intact_dir = DEST / ("motion_gap" if regime == "gap" else "motion")
        cut_dir = out_root / regime
        center = np.full(shape, np.nan)
        posterior = np.full(shape, np.nan)
        forward = np.full(shape, np.nan)
        backward = np.full(shape, np.nan)
        lateral = np.full(shape, np.nan)
        turns = np.empty(shape, dtype=object)

        for m, s, i, b, a, j in np.ndindex(2, 6, 2, 2, 2, 2):
            gy = (-5000, 5000)[j]
            fname = f"{m}-{s}-{i}-{b}-{a}-{j}.npz"
            with np.load(intact_dir / fname) as zi, np.load(cut_dir / fname) as zc:
                assert int(zi["gy"]) == gy and int(zc["gy"]) == gy
                assert str(zc["intact_graph"]) == str(zi["graph"])
                assert str(zc["channels"]) == str(zi["channels"])
                assert str(zc["graph"]) != str(zc["intact_graph"])
                assert np.array_equal(zc["cut_skids"], KEYSTONE_SKIDS)
                for arm_idx, z in ((0, zi), (1, zc)):
                    tr = z["trace"]
                    assert tr.shape == (20000, 46) and np.isfinite(tr).all()
                    comp = components(tr)
                    y_post = float((tr[-1, 19:39:3] * 1e6).mean())
                    center[arm_idx, m, s, i, b, a, j] = comp["center"]
                    posterior[arm_idx, m, s, i, b, a, j] = y_post
                    forward[arm_idx, m, s, i, b, a, j] = comp["forward"]
                    backward[arm_idx, m, s, i, b, a, j] = comp["backward"]
                    lateral[arm_idx, m, s, i, b, a, j] = comp["lateral"]
                    turns[arm_idx, m, s, i, b, a, j] = turn_metrics(tr, gy, m, a, b)

        data[regime] = dict(
            center=center,
            posterior=posterior,
            forward=forward,
            backward=backward,
            lateral=lateral,
            turns=turns,
        )

    # Cross-check intact contrasts against archived comparison.json
    comp_path = DEST / "motion_gap" / "comparison.json"
    if comp_path.exists():
        comp = json.loads(comp_path.read_text())
        for metric in ("center", "posterior"):
            np.testing.assert_allclose(
                contrast(data["paired"][metric][0]),
                comp[metric]["paired"]["seed"],
                atol=PARITY_TOL_UM,
                rtol=0,
            )
            np.testing.assert_allclose(
                contrast(data["gap"][metric][0]),
                comp[metric]["gap"]["seed"],
                atol=PARITY_TOL_UM,
                rtol=0,
            )

    return dict(parity=parity_report, data=data)


def summarize_turn_opportunity(turns_by_regime: dict) -> dict:
    out = {}
    for regime, turns in turns_by_regime.items():
        regime_out = {}
        for arm_idx, arm_name in enumerate(("intact", "cut")):
            per_seed = []
            for s in range(6):
                cast_5s = cast_20s = bend_5s = bend_20s = 0
                turn_signs = Counter()
                vs_gy = Counter()
                vs_val = Counter()
                mirror = Counter()
                for m, i, b, a in np.ndindex(2, 2, 2, 2):
                    pair_signs = []
                    for j in range(2):
                        tm = turns[arm_idx, m, s, i, b, a, j]
                        cast_5s += int(tm["cast_5s"])
                        cast_20s += int(tm["cast_20s"])
                        bend_5s += int(tm["bend30_5s"])
                        bend_20s += int(tm["bend30_20s"])
                        turn_signs[tm["turn_sign"]] += 1
                        vs_gy[tm["vs_gy"]] += 1
                        vs_val[tm["vs_valence"]] += 1
                        pair_signs.append(tm["turn_sign"])
                    if pair_signs[0] == 0 and pair_signs[1] == 0:
                        mirror["neither"] += 1
                    elif pair_signs[0] == 0 or pair_signs[1] == 0:
                        mirror["one_only"] += 1
                    elif pair_signs[0] == pair_signs[1]:
                        mirror["same_anatomical_side"] += 1
                    else:
                        mirror["flipped_with_gradient"] += 1
                n_turn = vs_val["aligned"] + vs_val["opposed"]
                per_seed.append(
                    dict(
                        seed=s,
                        n_trials=32,
                        cast_5s=cast_5s,
                        cast_20s=cast_20s,
                        bend30_5s=bend_5s,
                        bend30_20s=bend_20s,
                        turn_signs={"+1": turn_signs[1], "-1": turn_signs[-1], "0": turn_signs[0]},
                        mirror_pairs={
                            k: mirror[k]
                            for k in ("same_anatomical_side", "flipped_with_gradient", "one_only", "neither")
                        },
                        vs_gy={k: vs_gy[k] for k in ("same_as_gy", "opp_gy", "no_turn")},
                        vs_valence={k: vs_val[k] for k in ("aligned", "opposed", "no_turn")},
                        valence_aligned_rate_all=vs_val["aligned"] / 32.0,
                        valence_aligned_rate_turning=(vs_val["aligned"] / n_turn) if n_turn else None,
                    )
                )
            regime_out[arm_name] = per_seed

        # Transition counts (intact -> cut) per seed
        transitions = []
        for s in range(6):
            bend_lost = bend_gained = cast_lost = cast_gained = 0
            aligned_lost = opposed_lost = 0
            for m, i, b, a, j in np.ndindex(2, 2, 2, 2, 2):
                ti = turns[0, m, s, i, b, a, j]
                tc = turns[1, m, s, i, b, a, j]
                bend_lost += int(ti["bend30_20s"] and not tc["bend30_20s"])
                bend_gained += int(not ti["bend30_20s"] and tc["bend30_20s"])
                cast_lost += int(ti["cast_20s"] and not tc["cast_20s"])
                cast_gained += int(not ti["cast_20s"] and tc["cast_20s"])
                if ti["bend30_20s"] and not tc["bend30_20s"]:
                    if ti["vs_valence"] == "aligned":
                        aligned_lost += 1
                    elif ti["vs_valence"] == "opposed":
                        opposed_lost += 1
            transitions.append(
                dict(
                    seed=s,
                    bend_lost=bend_lost,
                    bend_gained=bend_gained,
                    cast_lost=cast_lost,
                    cast_gained=cast_gained,
                    bend_lost_aligned=aligned_lost,
                    bend_lost_opposed=opposed_lost,
                )
            )
        regime_out["transitions"] = transitions
        out[regime] = regime_out
    return out


def score_all(out_root: Path = OUT_ROOT, check_parity: bool = True) -> dict:
    loaded = load_panels(out_root=out_root, check_parity=check_parity)
    data = loaded["data"]

    displacement = {}
    for metric in ("center", "posterior", "forward", "backward", "lateral"):
        p_intact = contrast(data["paired"][metric][0])
        p_cut = contrast(data["paired"][metric][1])
        g_intact = contrast(data["gap"][metric][0])
        g_cut = contrast(data["gap"][metric][1])
        adj_intact = p_intact - g_intact
        adj_cut = p_cut - g_cut
        displacement[metric] = dict(
            paired=dict(
                intact=summary(p_intact),
                cut=summary(p_cut),
                cut_minus_intact=summary(p_cut - p_intact),
            ),
            gap=dict(
                intact=summary(g_intact),
                cut=summary(g_cut),
                cut_minus_intact=summary(g_cut - g_intact),
            ),
            adjusted=dict(
                intact=summary(adj_intact),
                cut=summary(adj_cut),
                cut_minus_intact=summary(adj_cut - adj_intact),
            ),
        )

    turn_opp = summarize_turn_opportunity({r: data[r]["turns"] for r in ("paired", "gap")})

    def turn_totals(regime: str, arm: str) -> dict:
        rows = turn_opp[regime][arm]
        aligned = sum(r["vs_valence"]["aligned"] for r in rows)
        opposed = sum(r["vs_valence"]["opposed"] for r in rows)
        turning = aligned + opposed
        flipped = sum(r["mirror_pairs"]["flipped_with_gradient"] for r in rows)
        same_side = sum(r["mirror_pairs"]["same_anatomical_side"] for r in rows)
        return dict(
            cast_20s=sum(r["cast_20s"] for r in rows),
            bend30_20s=sum(r["bend30_20s"] for r in rows),
            aligned=aligned,
            opposed=opposed,
            turning=turning,
            aligned_rate_all=aligned / 192.0,
            aligned_rate_turning=(aligned / turning) if turning else None,
            mirror_same_side=same_side,
            mirror_flipped=flipped,
            mirror_flip_rate=flipped / 96.0,
        )

    falsification = dict(
        intact_parity_ok=bool(
            loaded["parity"] is not None and loaded["parity"]["max_center_diff_um"] <= PARITY_TOL_UM
        ),
        intact_paired_supported=displacement["center"]["paired"]["intact"]["supported"],
        intact_adjusted_supported=displacement["center"]["adjusted"]["intact"]["supported"],
        cut_paired_supported=displacement["center"]["paired"]["cut"]["supported"],
        cut_adjusted_supported=displacement["center"]["adjusted"]["cut"]["supported"],
        cut_posterior_paired_supported=displacement["posterior"]["paired"]["cut"]["supported"],
        cut_posterior_adjusted_supported=displacement["posterior"]["adjusted"]["cut"]["supported"],
        turn_totals=dict(
            paired_intact=turn_totals("paired", "intact"),
            paired_cut=turn_totals("paired", "cut"),
            gap_intact=turn_totals("gap", "intact"),
            gap_cut=turn_totals("gap", "cut"),
        ),
    )

    return dict(
        intact_parity=loaded["parity"],
        displacement=displacement,
        turn_opportunity=turn_opp,
        falsification=falsification,
    )


def print_summary(report: dict) -> None:
    print("=== Primary 4-Contrast Center Y & Posterior Progress (um) ===")
    for metric in ("center", "posterior"):
        print(f"\n[{metric}]")
        for regime in ("paired", "gap", "adjusted"):
            for arm in ("intact", "cut", "cut_minus_intact"):
                s = report["displacement"][metric][regime][arm]
                means = [round(v, 3) for row in s["mean"] for v in row]
                pos = [v for row in s["positive"] for v in row]
                print(f"  {regime:8s} | {arm:16s} | joint={s['joint']}/6 | pos={pos} | means={means} | supported={s['supported']}")

    print("\n=== First-Turn & Cast Opportunity (per seed, /32 trials, /16 mirror pairs) ===")
    for regime in ("paired", "gap"):
        print(f"\n[{regime}]")
        print("seed | cast20(I->C) | bend20(I->C) | intact_turn(+/-/0) | cut_turn(+/-/0) | cut_mirror(same/flip/one/0) | aligned/opp(I -> C)")
        for si, sc in zip(report["turn_opportunity"][regime]["intact"], report["turn_opportunity"][regime]["cut"]):
            ti = si["turn_signs"]
            tc = sc["turn_signs"]
            mc = sc["mirror_pairs"]
            print(
                f"  {si['seed']}  |   {si['cast_20s']:2d} -> {sc['cast_20s']:2d}   |   {si['bend30_20s']:2d} -> {sc['bend30_20s']:2d}   |"
                f"    {ti['+1']:2d}/{ti['-1']:2d}/{ti['0']:2d}     |   {tc['+1']:2d}/{tc['-1']:2d}/{tc['0']:2d}   |"
                f"    {mc['same_anatomical_side']:2d}/{mc['flipped_with_gradient']:2d}/{mc['one_only']:2d}/{mc['neither']:2d}    |"
                f"   {si['vs_valence']['aligned']:2d}/{si['vs_valence']['opposed']:2d} -> {sc['vs_valence']['aligned']:2d}/{sc['vs_valence']['opposed']:2d}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-parity-check", action="store_true", help="Skip requiring intact_parity.json (unit tests)")
    args = parser.parse_args()
    report = score_all(check_parity=not args.no_parity_check)
    (OUT_ROOT / "score.json").write_text(json.dumps(report, indent=2))
    print_summary(report)


if __name__ == "__main__":
    main()
