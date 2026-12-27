"""Offline cross-audit of 384 gradient trajectories against 192 5 s Keystone records (0 simulations)."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
import numpy as np

from balanced_dynamic import DEST
from gradient_order import classify

ROOT = Path(__file__).resolve().parents[1]
RESEARCH98 = ROOT / "data/local/research98"
ARMS = ("reward_A", "reward_B", "punish_A", "punish_B")


def head_angle_deg(trace: np.ndarray) -> np.ndarray:
    """Head angle in degrees using node 0 relative to node 3, matching keystone_baseline.py."""
    delta = trace[:, :2] - trace[:, 9:11]
    return np.degrees(np.arctan2(delta[:, 1], -delta[:, 0]))


def audit_uniform_keystone() -> dict:
    out = {}
    for cond, prefix in (("paired", "dynamic"), ("gap", "dynamic_gap")):
        with np.load(DEST / f"{prefix}_keystone.npz") as z:
            k_keys, k_counts = z["keys"], z["counts"]
        with np.load(DEST / f"{prefix}_keystone_cut.npz") as z:
            c_keys, c_counts = z["keys"], z["counts"]
        with np.load(DEST / f"{prefix}_keystone_body.npz") as z:
            b_keys, b_angles, b_times = z["keys"], z["angles"], z["times"]
        per_seed = []
        for s in range(6):
            km = k_keys[:, 0] == s
            cm = c_keys[:, 0] == s
            b0 = (b_keys[:, 0] == s) & (b_keys[:, 5] == 0)
            b1 = (b_keys[:, 0] == s) & (b_keys[:, 5] == 1)
            t0 = b_times[b0]
            t1 = b_times[b1]
            s0 = [int(np.sign(b_angles[idx, t])) for idx, t in zip(np.flatnonzero(b0), t0) if t >= 0]
            s1 = [int(np.sign(b_angles[idx, t])) for idx, t in zip(np.flatnonzero(b1), t1) if t >= 0]
            per_seed.append(
                dict(
                    seed=s,
                    n_networks=int(km.sum()),
                    keystone_spikes_lr=k_counts[km].sum(0).tolist(),
                    cast_detect_intact=int(c_counts[cm, 0].sum()),
                    cast_detect_cut=int(c_counts[cm, 1].sum()),
                    bend30_intact=int((t0 >= 0).sum()),
                    bend30_cut=int((t1 >= 0).sum()),
                    intact_turn_signs=dict(Counter(s0)),
                    cut_turn_signs=dict(Counter(s1)),
                    intact_median_ms=float(np.median(t0[t0 >= 0])) if (t0 >= 0).any() else None,
                    cut_median_ms=float(np.median(t1[t1 >= 0])) if (t1 >= 0).any() else None,
                )
            )
        out[cond] = per_seed
    return out


def audit_gradient_trajectories() -> dict:
    out = {}
    for cond, folder in (("paired", DEST / "motion"), ("gap", DEST / "motion_gap")):
        per_seed = []
        for s in range(6):
            cast_5s = cast_20s = bend_5s = bend_20s = 0
            turn_signs = Counter()
            vs_grad = Counter()
            vs_valence = Counter()
            mirror_pairs = Counter()
            for m, i, b, a in np.ndindex(2, 2, 2, 2):
                pair_signs = []
                for j in range(2):
                    with np.load(folder / f"{m}-{s}-{i}-{b}-{a}-{j}.npz") as z:
                        trace = z["trace"]
                        gy = int(z["gy"])
                    assert trace.shape == (20000, 46)
                    assert gy == (-5000, 5000)[j]
                    cast = trace[:, 45] > 0
                    cast_5s += int(cast[:5000].any())
                    cast_20s += int(cast.any())
                    angle = head_angle_deg(trace)
                    hit = np.flatnonzero(np.abs(angle) >= 30)
                    if hit.size:
                        t0 = int(hit[0])
                        bend_20s += 1
                        if t0 < 5000:
                            bend_5s += 1
                        ts = int(np.sign(angle[t0]))
                        grad_sign = int(np.sign(gy))
                        exp_y = (1 if a == b else -1) * (-1 if m else 1) * grad_sign
                        vs_grad["same_as_gy" if ts == grad_sign else "opp_gy"] += 1
                        vs_valence["learned_aligned" if ts == exp_y else "learned_opposed"] += 1
                    else:
                        ts = 0
                        vs_grad["no_turn"] += 1
                        vs_valence["no_turn"] += 1
                    turn_signs[ts] += 1
                    pair_signs.append(ts)
                if pair_signs[0] == 0 and pair_signs[1] == 0:
                    mirror_pairs["neither"] += 1
                elif pair_signs[0] == 0 or pair_signs[1] == 0:
                    mirror_pairs["one_only"] += 1
                elif pair_signs[0] == pair_signs[1]:
                    mirror_pairs["same_anatomical_side"] += 1
                else:
                    mirror_pairs["flipped_with_gradient"] += 1
            per_seed.append(
                dict(
                    seed=s,
                    n_trials=32,
                    cast_5s=cast_5s,
                    cast_20s=cast_20s,
                    bend30_5s=bend_5s,
                    bend30_20s=bend_20s,
                    turn_signs={"+1": turn_signs[1], "-1": turn_signs[-1], "0": turn_signs[0]},
                    mirror_pairs=dict(mirror_pairs),
                    first_turn_vs_gy=dict(vs_grad),
                    first_turn_vs_learned_valence=dict(vs_valence),
                )
            )
        out[cond] = per_seed
    return out


def audit_order_timing() -> dict:
    rows = json.loads((DEST / "motion_gap" / "order.json").read_text())
    per_seed = []
    for s in range(6):
        s_rows = [r for r in rows if r["key"][1] == s]
        n_cls = Counter(c for r in s_rows for c in classify(r["neural"]))
        m_cls = Counter(c for r in s_rows for c in classify(r["muscle"]))
        p_cls = Counter(c for r in s_rows for c in classify(r["pose"]))
        mirror_m = [min(r["muscle"][:2]) for r in s_rows if min(r["muscle"][:2]) < 20000]
        gap_m = [t for r in s_rows for t in r["muscle"][2:] if t < 20000]
        per_seed.append(
            dict(
                seed=s,
                n_pairs=len(s_rows),
                neural_vs_mirror={k: n_cls[k] for k in ("before", "same", "after", "none")},
                muscle_vs_mirror={k: m_cls[k] for k in ("before", "same", "after", "none")},
                pose_vs_mirror={k: p_cls[k] for k in ("before", "same", "after", "none")},
                median_mirror_muscle_ms=float(np.median(mirror_m)) if mirror_m else None,
                median_gap_muscle_ms=float(np.median(gap_m)) if gap_m else None,
            )
        )
    return dict(per_seed=per_seed, total_rows=len(rows))


def audit_silent_cases() -> dict:
    silent = json.loads((DEST / "motion_gap" / "silent.json").read_text())
    indices = []
    for name in ("dynamic", "dynamic_gap_own"):
        with np.load(DEST / f"{name}.npz") as z:
            indices.append({tuple(map(int, r[:-1])): r[-1] for r in z["index"]})

    # Verify Step 98 axial & cast circuit structural invariants across seeds 3 and 5 (and all 0..5).
    circuit_checks = {}
    for s in range(6):
        base = RESEARCH98 / f"seed{s}"
        axial_lines = (base / "axial").read_text().splitlines()
        tau_inh_s = next(float(l.split()[2]) for l in axial_lines if l.startswith("config tau_inh_s "))
        exc_to_a56 = sorted(
            (int(e[1]), int(e[2]), int(e[5]))
            for e in (l.split() for l in axial_lines if l.startswith("synapse "))
            if e[2] in ("17", "18") and e[4] == "excitatory"
        )
        out_43 = sorted(
            (int(e[2]), e[4], float(e[3]), int(e[5]))
            for e in (l.split() for l in axial_lines if l.startswith("synapse "))
            if e[1] == "43"
        )
        assert exc_to_a56 == [(0, 18, 0), (9, 17, 570), (10, 18, 600)]
        assert out_43 == [(17, "inhibitory", 4e-9, 0), (18, "inhibitory", 4e-9, 0)]
        cast_lines = (base / "cast").read_text().splitlines()
        steering_input = float(cast_lines[4].split()[4])
        direct_input = float(cast_lines[3].split()[0])
        assert steering_input == 0.0 and direct_input == 0.0
        circuit_checks[s] = dict(tau_inh_ms=tau_inh_s * 1000.0, exc_to_a56=exc_to_a56, out_43=out_43)

    cases = []
    no_axial_cases = 0
    n43_only_cases = 0
    total_n43_spikes = 0
    arrivals_within_50ms = 0
    arrivals_ge_148ms = 0
    censored_end = 0
    by_seed = Counter()

    for r in silent:
        m, s, i, b, a, j = r["key"]
        by_seed[s] += 1
        pair = []
        for g, cache in enumerate((DEST / "dynamic", DEST / "dynamic_gap")):
            name = indices[g][s, i, 1 + 2 * m + b, a, 5 + j]
            with np.load(cache / f"{name}.npz") as z:
                pair.append(z["events"])
        diff = pair[0] != pair[1]
        channels = [["left", "right", "forward", "MDN", "PDM"][c] for c in np.flatnonzero(diff[:, :5].any(0))]
        cells = r["cells"]
        if not cells:
            no_axial_cases += 1
            mechanism = (
                "pdm_identical_steering_input_0_subthreshold_axial"
                if r["gate"] == 0 and r["steer"] == 0
                else "subthreshold_steering_and_subthreshold_axial"
            )
        else:
            assert list(cells.keys()) == ["43"]
            n43_only_cases += 1
            mechanism = "neuron43_inhibitory_only_and_exc_arrival_after_50ms"
            total_n43_spikes += cells["43"]
            for t_spk, dt in r["timing"]:
                if dt < 0:
                    censored_end += 1
                    assert 20000 - t_spk == 268
                elif dt <= 50:
                    arrivals_within_50ms += 1
                else:
                    arrivals_ge_148ms += 1
        cases.append(
            dict(
                key=r["key"],
                channels=channels,
                n_diff_ticks=int(diff[:, :5].any(1).sum()),
                cells=cells,
                gate=r["gate"],
                steer=r["steer"],
                margin_mv=r["margin"],
                axial_voltage_diff_ticks=r["axial"],
                thorax_diff_ticks=r["thorax"],
                timing=r["timing"],
                mechanism=mechanism,
            )
        )

    assert len(cases) == 14
    assert no_axial_cases == 7 and n43_only_cases == 7
    assert total_n43_spikes == 20
    assert arrivals_within_50ms == 0 and arrivals_ge_148ms == 19 and censored_end == 1

    return dict(
        total_cases=len(cases),
        by_seed=dict(sorted(by_seed.items())),
        no_axial_spike_diff_cases=no_axial_cases,
        neuron43_only_cases=n43_only_cases,
        total_non_common_spikes=total_n43_spikes,
        arrivals_within_50ms=arrivals_within_50ms,
        arrivals_148_to_4102ms=arrivals_ge_148ms,
        censored_before_end_268ms=censored_end,
        circuit_invariants=circuit_checks[3],
        cases=cases,
    )


def build_report() -> dict:
    comp = json.loads((DEST / "motion_gap" / "comparison.json").read_text())
    return dict(
        uniform_5s_keystone=audit_uniform_keystone(),
        gradient_20s=audit_gradient_trajectories(),
        order_timing=audit_order_timing(),
        silent_14_cases=audit_silent_cases(),
        comparison_center_summary=dict(
            paired_means=comp["center"]["paired"]["mean"],
            paired_joint=comp["center"]["paired"]["joint"],
            paired_positive=comp["center"]["paired"]["positive"],
            gap_means=comp["center"]["gap"]["mean"],
            gap_joint=comp["center"]["gap"]["joint"],
            adjusted_means=comp["center"]["adjusted"]["mean"],
            adjusted_joint=comp["center"]["adjusted"]["joint"],
        ),
    )


def print_report(rep: dict) -> None:
    print("=== 1. Uniform 5 s Keystone Ablation (192 runs) vs 20 s Gradient Opportunity (384 runs) ===")
    for cond in ("paired", "gap"):
        print(f"\n[{cond}]")
        print("seed | unif5s_cast(I->C) | unif5s_bend30(I->C) | grad5s(cast/bend) | grad20s(cast/bend) | turn(+/-/0) | mirror(same/flip/one/0) | vs_gy(same/opp) | vs_val(al/opp)")
        for u, g in zip(rep["uniform_5s_keystone"][cond], rep["gradient_20s"][cond]):
            ts = g["turn_signs"]
            mp = g["mirror_pairs"]
            vg = g["first_turn_vs_gy"]
            vv = g["first_turn_vs_learned_valence"]
            print(
                f"  {u['seed']}  |     {u['cast_detect_intact']:2d} -> {u['cast_detect_cut']:2d}     |      {u['bend30_intact']:2d} -> {u['bend30_cut']:2d}      |"
                f"     {g['cast_5s']:2d} / {g['bend30_5s']:2d}     |     {g['cast_20s']:2d} / {g['bend30_20s']:2d}     |"
                f" {ts['+1']:2d}/{ts['-1']:2d}/{ts['0']:2d} |"
                f"  {mp.get('same_anatomical_side',0):2d}/{mp.get('flipped_with_gradient',0):2d}/{mp.get('one_only',0):2d}/{mp.get('neither',0):2d}  |"
                f"    {vg.get('same_as_gy',0):2d}/{vg.get('opp_gy',0):2d}     |   {vv.get('learned_aligned',0):2d}/{vv.get('learned_opposed',0):2d}"
            )

    print("\n=== 2. motion_gap Divergence Timing (order.json, 96 paired-vs-gap pairs) ===")
    print("seed | neural(bef/same/aft/none) | muscle(bef/same/aft/none) | med_mirror_ms | med_gap_ms")
    for r in rep["order_timing"]["per_seed"]:
        nc = r["neural_vs_mirror"]
        mc = r["muscle_vs_mirror"]
        print(
            f"  {r['seed']}  |       {nc['before']:2d}/{nc['same']:2d}/{nc['after']:2d}/{nc['none']:2d}        |"
            f"       {mc['before']:2d}/{mc['same']:2d}/{mc['after']:2d}/{mc['none']:2d}        |"
            f"    {str(r['median_mirror_muscle_ms']):>8s}   |  {str(r['median_gap_muscle_ms']):>8s}"
        )

    s14 = rep["silent_14_cases"]
    print("\n=== 3. silent.json 14 Descending-Different / Muscle-Identical Cases ===")
    print(f"Total cases: {s14['total_cases']} (by seed: {s14['by_seed']})")
    print(f"  - 7 cases with identical axial spikes (cells={{}}): steering_input_=0 when PDM identical (5), or subthreshold steering/axial (2)")
    print(f"  - 7 cases with neuron 43 only (cells={{'43': n}}, {s14['total_non_common_spikes']} non-common spikes total):")
    print(f"      inhibitory-only synapses onto A5(17), A6(18) (tau_inh=10 ms); exc arrivals on (0->18@0, 9->17@570, 10->18@600):")
    print(f"      within 50 ms: {s14['arrivals_within_50ms']}/20; 148..4102 ms after spike: {s14['arrivals_148_to_4102ms']}/20; censored at 20s (268 ms): {s14['censored_before_end_268ms']}/20")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Optional path to write full JSON audit")
    args = parser.parse_args()
    rep = build_report()
    print_report(rep)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
