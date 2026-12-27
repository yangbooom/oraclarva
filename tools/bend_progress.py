"""Paired physical progress after a common first head-sweep direction."""
import json
import numpy as np

from matched_replay import SOURCE, ORDERS, GROUPS
from score_pregoro import trains
from steering_bend import bend


def classify_pair(a, b):
    if not a or not b:
        return "absent"
    return "same" if a == b else "opposite"


def measure(x, start, duration, sign):
    if not (1 <= start <= start+duration <= len(x)) or sign not in (-1, 1):
        raise ValueError("invalid observation window")
    y = sign*1e6*x[start-1:start+duration, 1:39:3].mean(axis=1)
    delta = np.diff(y)
    seq = trains(x[start:start+duration])
    mask = np.zeros(duration, bool)
    for path in seq:
        mask[path[0]:path[-1]+1] = True
    return dict(waves=len(seq), during=float(delta[mask].sum()),
                outside=float(delta[~mask].sum()), total=float(y[-1]-y[0]),
                first_ms=seq[0][0]+1 if seq else None)


def pair(s, order, k):
    traces = []
    for arm in GROUPS:
        with np.load(SOURCE/f"{s}-{order}-{arm}-{k}.npz") as z:
            x = z["trace"]
        assert x.shape == (20000, 46) and np.isfinite(x).all()
        traces.append(x)
    (ta, a), (tb, b) = map(bend, traces)
    endpoints = [float(k*1e6*x[-1, 1:39:3].mean()) for x in traces]
    row = dict(seed=s, order=order, sign=k, group=classify_pair(a, b),
               times=[ta, tb], toward=[k*a, k*b], endpoint=endpoints[0]-endpoints[1])
    if row["group"] == "same":
        n = 20000-max(ta, tb)
        row["duration"] = n
        row["arms"] = [measure(x, t, n, k) for x, t in zip(traces, (ta, tb))]
        u, v = row["arms"]
        for key in ("waves", "during", "outside", "total"):
            row[key] = u[key]-v[key]
        np.testing.assert_allclose(row["total"], row["during"]+row["outside"], atol=1e-9)
    return row


def main():
    rows = [pair(s, o, k) for s in range(6) for o in ORDERS for k in (-1, 1)]
    groups = {}
    for g in ("same", "opposite", "absent"):
        rr = [r for r in rows if r["group"] == g]
        groups[g] = dict(n=len(rr), contribution=sum(r["endpoint"] for r in rr)/12)
    ref = json.loads((SOURCE/"report.json").read_text())
    np.testing.assert_allclose(sum(v["contribution"] for v in groups.values()),
                               np.mean(ref["reward_vs_blank"]), atol=1e-9, rtol=0)
    seeds = []
    for s in range(6):
        rr = [r for r in rows if r["group"] == "same" and r["seed"] == s]
        if rr:
            seeds.append(dict(seed=s, pairs=len(rr), **{
                key:float(np.mean([r[key] for r in rr]))
                for key in ("during", "outside", "total", "waves")}))
    joint = sum(r["during"] > 0 and r["total"] > 0 for r in seeds)
    supported = joint >= 5 and all(sum(r[k] for r in seeds)>0 for k in ("during", "total"))
    result = dict(groups=groups, seeds=seeds, joint=joint, supported=supported)
    print(result)
    (SOURCE/"bend_progress.json").write_text(json.dumps(dict(**result, rows=rows), indent=2))


if __name__ == "__main__":
    main()
