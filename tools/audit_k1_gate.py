"""Trace the original training kernel and cross fixed histories offline, one worker."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from numba import njit

import track_d_controls as d
from export_mobile_brain import export_graph
from oraclarva import brain_sim as sim
from oraclarva.brain_kernel import run_kernel

OUT = d.STEP.parent/"k1_gate98"
K1 = ("16846805", "18028397")


@njit
def capture(args, ids, counts):
    for i in range(len(counts)):
        run_kernel(i, i+1, *args)
        for j in range(len(ids)):
            counts[i, j] = args[-3][ids[j]]


@njit
def replay(kc, dan, modulation, weights, kc_decay, dan_decay, eta_dt, threshold):
    # Cumulative counts reset between trials. Use the same operation order as run_kernel.
    x = np.zeros(kc.shape[1])
    y = np.zeros(dan.shape[1])
    stats = np.zeros((4, 2, 5))
    peak = np.zeros(dan.shape[1])
    for t in range(len(kc)):
        phase = 0 if t < 20000 else 1 if t < 70000 else 2 if t < 90000 else 3
        for i in range(len(x)):
            x[i] += kc[t, i] - (kc[t-1, i] if t else 0)
        for j in range(len(y)):
            y[j] += dan[t, j] - (dan[t-1, j] if t else 0)
            peak[j] = max(peak[j], y[j])
        for m in range(2):
            activity = 0.
            for j in range(len(y)):
                if y[j] > threshold:
                    activity += (y[j]-threshold)*modulation[j, m]
            mass = 0.
            for i in range(len(x)):
                if weights[i, m] != 0 and x[i] > 1e-12:
                    mass += x[i]
                    if activity > 0.:
                        weights[i, m] *= max(0., 1.-eta_dt*x[i]*activity)
            stats[phase, m, 0] += mass > 0
            stats[phase, m, 1] += activity > 0
            stats[phase, m, 2] += mass > 0 and activity > 0
            stats[phase, m, 3] += mass
            stats[phase, m, 4] += activity
        x *= kc_decay
        y *= dan_decay
    return stats, peak


def classification(v):
    a, b, ab, ba = v
    if a or not b:
        return "no_asymmetry"
    if ab and not ba:
        return "dan"
    if ba and not ab:
        return "kc"
    return "mixed"


def no_sugar_rates(ids, rates, sugar):
    mask = np.isin(ids, sugar)
    if len(ids) != 16 or mask.sum() != 4 or set(ids[mask]) != set(sugar) or not np.allclose(rates, .015):
        raise ValueError("unexpected stimulus")
    return np.where(mask, 0., rates)


def no_odor_rates(ids, rates, sugar, blank):
    odor = no_sugar_rates(ids, rates, sugar)
    return np.zeros_like(rates) if blank else rates-odor


def trial(ctx, state, net, seed, kind, folder, *, no_sugar=False, no_odor=False):
    if no_sugar and no_odor:
        raise ValueError("choose one protocol")
    cols = net.ids(K1)
    kc, dan, mb = (state[k] for k in ("kc", "dan", "mbon"))
    kc = kc[np.any(net.weights[kc][:, cols].toarray() != 0, axis=1)]
    dan = dan[np.any(net.contacts[dan][:, cols].toarray() > 0, axis=1)]
    ids = np.r_[kc, dan]
    contact = net.contacts[dan][:, cols].toarray()
    mod = contact/net.contacts[dan][:, mb].sum(axis=1).A
    initial = net.weights[kc][:, cols].toarray()
    original = json.loads((d.STEP.parent/f"equal_memory98/intact/{kind}/{seed}.json").read_text())
    records, targets, hashes = [], [], []
    params = sim.BrainParams()
    plastic = sim.Plasticity(kc, mb, dan, mod)
    factors = (float(np.exp(-params.dt_ms/plastic.tau_kc_ms)),
               float(np.exp(-params.dt_ms/plastic.tau_dan_ms)), d.ETA*params.dt_ms, d.THRESHOLD)
    for g in ("A+", "B+"):
        cycles = []

        def observe(start, stop, *args):
            if start or stop != 100000:
                raise ValueError("unexpected duration")
            counts = np.empty((stop, len(ids)), dtype=np.int16)
            if no_sugar or no_odor:
                if kind != "paired" or not np.all(args[12][6:10] == 0) or not np.all(args[13][6:10] == 20000):
                    raise ValueError("expected simultaneous sugar")
                prob = (no_odor_rates(args[9], args[10], state["sugar"], g == "B+")
                        if no_odor else no_sugar_rates(args[9], args[10], state["sugar"]))
                args = (*args[:10], prob, *args[11:])
            capture(args, ids, counts)
            if not np.array_equal(counts[-1], args[-3][ids]):
                raise ValueError("count overflow")
            cycles.append(counts)

        with patch.object(sim, "_run_kernel", observe):
            trained, changed = d.train_memory(net, ctx, state, seed, g, kind)
        path = folder/"brain.olb"
        export_graph(path, trained, ctx.background_hz, ctx.background_mv, seed)
        digest = d.digest(path)
        if len(cycles) != 3 or (not (no_sugar or no_odor) and [x["graph"] for x in original["trials"] if x["group"] == g] != [digest]*4):
            raise ValueError("training hash mismatch")
        if not (no_sugar or no_odor) and original["changed_weights"][g] != changed:
            raise ValueError("weight change mismatch")
        hashes.append(digest)
        targets.append(trained.weights[kc][:, cols].toarray())
        records.append(cycles)
    stats, changes, peaks = [], [], []
    for a, b in ((0,0), (1,1), (0,1), (1,0)):
        weights = initial.copy()
        by_cycle, maxima = [], []
        for i in range(3):
            arr, peak = replay(records[a][i][:, :len(kc)], records[b][i][:, len(kc):], mod,
                               weights, *factors)
            by_cycle.append(arr.tolist())
            maxima.append(peak.tolist())
        if kind == "learning_off":
            if not np.array_equal(initial, targets[a]):
                raise ValueError("off graph changed")
            weights = initial.copy()
        elif a == b and not np.array_equal(weights, targets[a]):
            raise ValueError("replay failed to reconstruct weight column")
        changes.append(np.count_nonzero(weights != initial, axis=0).tolist())
        if a == b:
            stats.append(by_cycle)
            peaks.append(maxima)
    first_peaks = [replay(r[0][:20000, :len(kc)], r[0][:20000, len(kc):], mod,
                          initial.copy(), *factors)[1].tolist() for r in records]
    if no_odor:
        return dict(seed=seed, condition="no_odor", groups=["sugar_only", "blank"], graphs=hashes,
                    changes=changes[:2], first_peaks=first_peaks, dan_ids=[net.skids[i] for i in dan],
                    contacts=contact.tolist(), modulation=mod.tolist(), kc_count=np.count_nonzero(initial, axis=0).tolist(),
                    peaks=peaks, stats=stats)
    return dict(seed=seed, condition="no_sugar" if no_sugar else kind, graphs=hashes, changes=changes,
                first_peaks=first_peaks,
                classification=[classification(v) for v in zip(*changes)],
                dan_ids=[net.skids[i] for i in dan], contacts=contact.tolist(), modulation=mod.tolist(),
                kc_count=np.count_nonzero(initial, axis=0).tolist(), peaks=peaks, stats=stats)


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    ref, ctx, _ = d.load_reference()
    d.cond._setup(d.ROOT/ref["fit"], d.ETA, da_threshold=d.THRESHOLD)
    state = d.cond._S
    OUT.mkdir()
    with TemporaryDirectory() as tmp, (OUT/"trials.jsonl").open("x") as out:
        for s in range(6):
            net = ctx.network(s)
            for kind in d.MEMORY_CONDITIONS:
                row = trial(ctx, state, net, s, kind, Path(tmp))
                print(json.dumps(row), file=out, flush=True)
                print(s, kind, row["changes"], row["classification"], flush=True)


if __name__ == "__main__":
    main()
