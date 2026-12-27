"""Kinematic diagnostics using stored Step 98 coordinates and chemotaxis summaries."""
import json
from pathlib import Path
from statistics import median

import numpy as np

from run_brain_cast import head_sweeps

ROOT = Path(__file__).resolve().parents[1]/"data/local/l1em_public_connectome/runs/control/mujoco_v1"


def wrap(a):
    return (a + 180) % 360 - 180


def arc_point(xy, fraction):
    length = np.linalg.norm(np.diff(xy, axis=1), axis=2)
    if np.any(length <= 0):
        raise ValueError("degenerate segment")
    cumulative = np.cumsum(length, axis=1)
    target = cumulative[:, -1] * fraction
    j = (cumulative < target[:, None]).sum(axis=1)
    i = np.arange(len(xy))
    back = ((cumulative[i, j] - target)/length[i, j])[:, None]
    return xy[i, j+1] + back*(xy[i, j]-xy[i, j+1])


def angle(v):
    return np.degrees(np.arctan2(v[:, 1], v[:, 0]))


def decompose(rear_peak, front_peak, front_end, rear_end):
    side = np.sign(wrap(front_peak-rear_peak))
    return (side*wrap(rear_end-rear_peak), side*wrap(front_peak-front_end),
            side*wrap(front_end-rear_end))


def events(seed):
    with np.load(ROOT/f"crawl_v98/seed{seed}.npz") as data:
        xy = data["nodes_um"].astype(float)
        waves = data["spikes_A4"]
        rear = angle(xy[:, 6]-xy[:, -1])
        if np.max(abs(wrap(rear-data["heading_deg"]))) > .01:
            raise ValueError("heading mismatch")
    native = wrap(angle(xy[:, 0]-xy[:, 6])-rear)
    front = angle(xy[:, 0]-arc_point(xy, .25))
    back = angle(arc_point(xy, .5)-xy[:, -1])
    bend = wrap(front-back)
    out = []
    for start, end, _ in head_sweeps(bend, start_deg=40):
        peak = start + np.argmax(abs(bend[start:end]))
        row = dict(seed=seed, start_s=float(start/100), peak_deg=float(abs(bend[peak])),
                   native_at_peak=float(abs(native[peak])), complete=False)
        if end < len(xy) and abs(bend[end]) < 10:
            follow, unwind, residual = decompose(back[peak], front[peak], front[end], back[end])
            if abs(follow+unwind+residual-row["peak_deg"]) > 1e-5:
                raise ValueError("angular wrap ambiguity")
            row.update(complete=True, follow=follow, unwind=unwind, residual=residual,
                       closure_s=(end-peak)/100, a4=int(((waves>10*peak)&(waves<=10*end)).sum()))
        out.append(row)
    return out, len(head_sweeps(native)), len(head_sweeps(native, start_deg=40))


def chemo():
    folder = ROOT/"track_b98"
    jobs = json.loads((folder/"manifest.json").read_text())["jobs"]
    rows = []
    for j, (task, args) in enumerate(jobs):
        if task != "chemo":
            continue
        r = json.loads((folder/f"{j}.json").read_text())
        if (r["seed"], r["start_bearing_deg"]) != tuple(args[:2]):
            raise ValueError("job mismatch")
        rows.append(r)
    if len({(r["seed"], r["start_bearing_deg"]) for r in rows}) != 24:
        raise ValueError("incomplete chemistry trials")
    result = {}
    for b in (0, 90, 180, 270, None):
        subset = [r for r in rows if b is None or r["start_bearing_deg"] == b]
        turns = [t for r in subset for t in r["turns"]]
        peaks = [abs(p) for r in subset for p in r["head_sweep_peaks_deg"]]
        sizes = [abs(t["heading_change_deg"]) for t in turns]
        result["all" if b is None else str(b)] = dict(n_turns=len(turns), n_sweeps=len(peaks),
                              sweeps_in_scored_turns=sum(t["head_sweeps"] for t in turns),
                              median_peak=median(peaks) if peaks else None,
                              median_turn=median(sizes) if sizes else None,
                              under10=sum(x < 10 for x in sizes),
                              aligned=sum(r["late_abs_bearing_deg"]<45 for r in subset))
    return result


def summary(rows):
    complete = [r for r in rows if r["complete"]]
    return dict(n=len(rows), complete=len(complete),
                front_return_dominant=sum(bool(r["unwind"] > r["follow"]) for r in complete),
                no_a4=sum(r["a4"] == 0 for r in complete),
                medians={k: median(r[k] for r in complete) if complete else None
                         for k in ("follow", "unwind", "peak_deg", "native_at_peak", "closure_s")})


if __name__ == "__main__":
    data = [events(s) for s in range(6)]
    rows = [r for group, _, _ in data for r in group]
    print(json.dumps(dict(chemo=chemo(), counts=[[a, b, len(group)] for group, a, b in data],
                          total=summary(rows), seeds=[summary(group) for group, _, _ in data],
                          large=summary([r for r in rows if r["peak_deg"] > 90]),
                          no_a4=summary([r for r in rows if r.get("a4") == 0]),
                          with_a4=summary([r for r in rows if r.get("a4", 0) > 0]),
                          events=rows), indent=2))
