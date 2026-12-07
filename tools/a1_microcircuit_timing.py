"""Motor-group recruitment order predicted by the L1 EM A1 premotor-to-motor wiring (docs/L1_MUJOCO_BODY_V1.md, step 19).

Pre-registered 2026-12-07 ~23:50, before any run of this script:

Question: the brain-driven body cannot back up because the axial motor layer
activates every muscle of a segment at once (step 18). With L1 group timing
(Heckscher et al. 2012: dorsal lags ventral by ~0.05 s forward and ~0.35 s in
reverse) the same body crawls and backs up. Does the A1 wiring in the L1 EM
snapshot (Zarin, Mark et al. 2019) give that order on its own, without fitting?

Network: every a1 motor neuron whose name starts with "MN" plus every neuron
presynaptic to them, edges among that set (contact counts), Shiu canonical LIF
(brain_sim defaults), signs from the compiled transmitter calls; unknown signs
sampled per seed (p_excitatory 0.7, as in the brain model); background Poisson
100 Hz at 6 mV to every neuron (brain-model values).
Drive: 150 Hz Poisson at the brain-model input weight to A27h_a1l/r (forward)
or A18b_a1l/r (backward) for 500 ms. Seeds 100-109.
Motor groups by target muscle (muscle number = MN number; spatial group from the
body atlas):
  D: MN1, MN2, MN3, MN4, MN9, MN10 (DL); MN5, MN11, MN19, MN20 (DO); RP2 (ISN-Is)
  V: MN6/7, MN12, MN13, MN14, MN30 (VL); MN15/16, MN15/16/17, MN28 (VO);
     MN26, MN27, MN29 (VA); RP5 (ISNb/d-Is)
  L: MN21/22, MN22/23, MN23/24 (LT)
  excluded: MN8 (SBM/LT3, ambiguous), MN18 (DT1), unnamed ISN MNs.
Readout per seed: group onset = median over the group's MNs of the first-spike
time (a silent MN counts as never), and group mean rate.
Primary criterion (medians over seeds):
  (a) forward: V onset before D onset;
  (b) backward: V onset before D onset;
  (c) the D - V lag is larger backward than forward.
Secondary: L onset after D in both directions (the body has no LT muscles yet).
Control: 3 null networks (seeds 1-3) with the targets of premotor -> MN edges
permuted among MNs (brain_sim.shuffle_targets; out-degree, contacts and
in-degree kept). The wiring "predicts" the order only if the intact network
passes (a)-(c) and at most one of three nulls does.
LIF latencies are milliseconds; the criterion is order, not the Heckscher
magnitudes, which come from slower muscle and network dynamics.

v1 result (2026-12-07 23:55): INCONCLUSIVE. Two driven premotors at Shiu
weights do not recruit the MNs (group rates 0.6-2 Hz, background level; every
onset "never"), so the order could not be measured.

v2, pre-registered 2026-12-08 ~00:05, before any v2 run: a global synaptic
gain g multiplies every weight of the microcircuit (the Shiu w_syn was fitted
on the adult brain; VNC premotor -> MN synapses are not calibrated). g is
picked blind to the motor groups: the smallest g in {2, 4, 8, 16} at which the
mean rate of all scored MNs (D, V and L pooled) is >= 20 Hz under BOTH drives
in the intact network, seeds 100-109. The same g is used for the nulls.
Criteria, readout and controls are unchanged. Also reported (exploratory, added
after seeing v1): D/V mean-rate ratio per direction.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

COMPILED = ROOT / "data/local/l1em_public_connectome/compiled/l1em_connectome_v0.json"
D_NUM = {1, 2, 3, 4, 9, 10, 5, 11, 19, 20}
V_NUM = {6, 12, 13, 14, 30, 15, 28, 26, 27, 29}
L_NUM = {21, 22, 23}
SEEDS = tuple(range(100, 110))
GAINS = (2.0, 4.0, 8.0, 16.0)
DURATION_MS = 500.0


def motor_group(name: str) -> str | None:
    if not name.startswith("MN") or "_a1" not in name:
        return None
    if "RP2" in name:
        return "D"
    if "RP5" in name:
        return "V"
    m = re.match(r"MN(\d+)", name)
    if not m:
        return None
    k = int(m.group(1))
    return "D" if k in D_NUM else "V" if k in V_NUM else "L" if k in L_NUM else None


def build(null_seed: int | None, sign_seed: int, gain: float = 1.0):
    from scipy import sparse  # noqa: PLC0415

    from oraclarva.brain_sim import BrainNetwork, SignPolicy, build_network, shuffle_targets  # noqa: PLC0415

    compiled = json.loads(COMPILED.read_text())
    names = {n["skid"]: n["name"] for n in compiled["neurons"]}
    mns = {s for s, nm in names.items() if nm.startswith("MN") and "_a1" in nm}
    keep = set(mns) | {e["pre"] for e in compiled["edges"] if e["post"] in mns}
    net = build_network(compiled, SignPolicy(mode="sample", p_excitatory=0.7, seed=sign_seed), include=keep)
    if null_seed is not None:
        is_mn = np.array([s in mns for s in net.skids])
        c = net.contacts.tocoo()
        into = is_mn[c.col]
        part = sparse.csr_matrix((c.data[into], (c.row[into], c.col[into])), shape=net.contacts.shape)
        rest = sparse.csr_matrix((c.data[~into], (c.row[~into], c.col[~into])), shape=net.contacts.shape)
        net = BrainNetwork(skids=net.skids, signs=net.signs, weights=None, contacts=(rest + shuffle_targets(part, null_seed)).tocsr())
    from oraclarva.brain_sim import BrainParams  # noqa: PLC0415

    net = net.reweighted(w_syn_mv=BrainParams().w_syn_mv * gain)
    return net, [names[s] for s in net.skids]


def run(job):
    from oraclarva.brain_sim import BrainStepper  # noqa: PLC0415

    null_seed, seed, direction, gain = job
    net, names = build(null_seed, seed, gain)
    driver = "A27h_a1" if direction == "forward" else "A18b_a1"
    drive = {i: 150.0 for i, nm in enumerate(names) if nm.startswith(driver)}
    st = BrainStepper(net, seed=seed, background_hz=100.0, background_weight_mv=6.0)
    first = np.full(len(names), np.inf)
    for k in range(int(DURATION_MS)):
        c = st.advance(1.0, drive)
        new = (c > 0) & np.isinf(first)
        first[new] = k + 1.0
    rate = st.total_counts / (DURATION_MS / 1000.0)
    out = {"null": null_seed, "seed": seed, "direction": direction, "gain": gain}
    scored = [i for i, nm in enumerate(names) if motor_group(nm)]
    out["all_rate_hz"] = round(float(np.mean(rate[scored])), 1)
    for g in "DVL":
        idx = [i for i, nm in enumerate(names) if motor_group(nm) == g]
        out[f"{g}_onset_ms"] = float(np.median(first[idx]))
        out[f"{g}_rate_hz"] = round(float(np.mean(rate[idx])), 1)
    return out


def verdict(rows):
    med = {}
    for d in ("forward", "backward"):
        rs = [r for r in rows if r["direction"] == d]
        med[d] = {k: float(np.median([r[k] for r in rs])) for k in rs[0] if k.endswith(("_onset_ms", "_rate_hz"))}
    f, b = med["forward"], med["backward"]
    lag_f, lag_b = f["D_onset_ms"] - f["V_onset_ms"], b["D_onset_ms"] - b["V_onset_ms"]
    a, bb = f["V_onset_ms"] < f["D_onset_ms"], b["V_onset_ms"] < b["D_onset_ms"]
    c = bool(np.nan_to_num(lag_b, posinf=1e9, neginf=-1e9) > np.nan_to_num(lag_f, posinf=1e9, neginf=-1e9))
    return {
        "medians": med,
        "dv_lag_ms": {"forward": lag_f, "backward": lag_b},
        "a_forward_V_before_D": bool(a),
        "b_backward_V_before_D": bool(bb),
        "c_lag_larger_backward": c,
        "primary_pass": bool(a and bb and c),
        "dv_rate_ratio": {d: round(med[d]["D_rate_hz"] / max(med[d]["V_rate_hz"], 1e-9), 2) for d in med},
        "secondary_L_after_D": bool(f["L_onset_ms"] > f["D_onset_ms"] and b["L_onset_ms"] > b["D_onset_ms"]),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "data/local/l1em_public_connectome/runs/control/a1_microcircuit/timing.json")
    args = parser.parse_args(argv)
    nets = (None, 1, 2, 3)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        gain = None
        sweep = {}
        for g in GAINS:
            rs = list(pool.map(run, [(None, s, d, g) for s in SEEDS for d in ("forward", "backward")]))
            sweep[g] = {d: float(np.mean([r["all_rate_hz"] for r in rs if r["direction"] == d])) for d in ("forward", "backward")}
            print("gain", g, sweep[g])
            if min(sweep[g].values()) >= 20.0:
                gain = g
                break
        if gain is None:
            print("no gain recruits the MNs; inconclusive")
            return 1
        jobs = [(n, s, d, gain) for n in nets for s in SEEDS for d in ("forward", "backward")]
        rows = list(pool.map(run, jobs))
    report = {"gain": gain, "gain_sweep": sweep, "runs": rows, "verdicts": {}}
    for n in nets:
        v = verdict([r for r in rows if r["null"] == n])
        report["verdicts"]["intact" if n is None else f"null_{n}"] = v
        print("intact" if n is None else f"null_{n}", json.dumps({k: v[k] for k in v if k != "medians"}), json.dumps(v["medians"]))
    nulls_pass = sum(report["verdicts"][f"null_{n}"]["primary_pass"] for n in (1, 2, 3))
    report["wiring_predicts_order"] = report["verdicts"]["intact"]["primary_pass"] and nulls_pass <= 1
    print("wiring_predicts_order", report["wiring_predicts_order"], "nulls passing", nulls_pass)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
