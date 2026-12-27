"""Read stored Step 98 free-crawl traces only. Length crossings are kinematic."""
from collections import Counter
from itertools import product
import json
from statistics import median

import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d

from audit_turn_transfer import ROOT, angle, arc_point, decompose, head_sweeps, wrap


def first_crossings(z, threshold):
    # Causal 51-sample maximum (inclusive endpoints 500 ms apart).
    baseline = maximum_filter1d(z, size=51, origin=25, axis=0, mode="nearest")
    hit = z <= (1-threshold)*baseline
    return [int(x.argmax()) if x.any() else None for x in hit.T]


def classify(bend, tail):
    if bend is None:
        return "neither" if tail is None else "tail_only"
    if tail is None:
        return "bend_only"
    if abs(bend-tail) <= 10:
        return "tie"
    return "bend_first" if bend < tail else "tail_first"


def pivot(xy, side):
    angles = angle(xy[:-1]-xy[1:])
    weights = np.maximum(0, side*wrap(angles[:-1]-angles[1:]))
    if weights.sum() == 0:
        return None
    return float(np.average(np.arange(1, len(angles)), weights=weights))


def measurements(seed):
    with np.load(ROOT/f"crawl_v98/seed{seed}.npz") as data:
        xy = data["nodes_um"].astype(float)
        lengths = uniform_filter1d(data["lengths_um"].astype(float), size=11, axis=0, mode="nearest")
        if not np.allclose(xy.mean(axis=1), data["center_um"], atol=.002):
            raise ValueError("trace mismatch")
    front = angle(xy[:, 0]-arc_point(xy, .25))
    back = angle(arc_point(xy, .5)-xy[:, -1])
    bend = wrap(front-back)
    for start, end, _ in head_sweeps(bend, start_deg=40):
        peak = start + int(np.argmax(abs(bend[start:end])))
        if abs(bend[peak]) <= 90:
            continue
        row = dict(seed=seed, peak_s=peak/100, peak_deg=abs(bend[peak]))
        if end == len(xy) or abs(bend[end]) >= 10:
            yield dict(row, selection="incomplete")
            continue
        follow, unwind, _ = decompose(back[peak], front[peak], front[end], back[end])
        side = np.sign(bend[peak])
        mid = peak + int(np.flatnonzero(abs(bend[peak:end+1]) < 40)[0])
        a, b = pivot(xy[peak], side), pivot(xy[mid], side)
        row.update(follow=follow, unwind=unwind, dominant=bool(follow > unwind),
                   shift=None if a is None or b is None else b-a, closure_s=(end-peak)/100)
        if end+500 >= len(xy):
            row["selection"] = "right_censored"
        elif np.any(abs(bend[end:end+501]) > 40):
            row["selection"] = "new_sweep"
        else:
            theta = np.radians(back[end])
            delta = (xy[end+500]-xy[end]).mean(axis=0)
            row["advance_um"] = float(delta @ [np.cos(theta), np.sin(theta)])
            row["selection"] = "forward" if row["advance_um"] >= 50 else "low_advance"
        for pct in (3, 5, 8):
            hits = first_crossings(lengths[peak:end+1], pct/100)
            first = lambda v: min((t for t in v if t is not None), default=None)
            row[str(pct)] = dict(order=classify(first(hits[3:7]), first(hits[9:12])),
                                 crossings_10ms=hits)
        yield row


def report(rows, pct):
    def group(name):
        return [r for r in rows if r[str(pct)]["order"] == name]

    def describe(rs):
        shifts = [r["shift"] for r in rs if r["shift"] is not None]
        return dict(n=len(rs), seeds=sorted(set(r["seed"] for r in rs)),
                    dominant=sum(r["dominant"] for r in rs),
                    median_follow=median(r["follow"] for r in rs) if rs else None,
                    median_shift=median(shifts) if shifts else None)
    pairs = []
    for a, b in product(group("bend_first"), group("tail_first")):
        x, y = a["closure_s"], b["closure_s"]
        if abs(a["peak_deg"]-b["peak_deg"]) <= 15 and max(x, y) <= 2*min(x, y):
            pairs.append(dict(bend=[a["seed"], a["peak_s"]], tail=[b["seed"], b["peak_s"]],
                              follow_delta=a["follow"]-b["follow"],
                              dominant_delta=int(a["dominant"])-int(b["dominant"])))
    return dict(groups={name: describe(group(name)) for name in
                        ("bend_first", "tail_first", "tie", "bend_only", "tail_only", "neither")},
                pairs=pairs)


if __name__ == "__main__":
    rows = [r for s in range(6) for r in measurements(s)]
    selected = [r for r in rows if r["selection"] == "forward"]
    complete = [r for r in rows if r["selection"] != "incomplete"]
    print(json.dumps(dict(selection=Counter(r["selection"] for r in rows),
                          selected={p: report(selected, p) for p in (3, 5, 8)},
                          all_complete=report(complete, 5), events=rows), indent=2))
