"""Recover pre-step odor A exposure from saved Step 98 head kinematics only."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1/movement_timing98"


def concentrations(trace, sign, width_m, slope=5000, *, short_probe=False):
    shapes = ((3000, 53),) if short_probe else ((20000, 53), (20000, 46), (120000, 58))
    if sign not in (-1, 1) or trace.shape not in shapes or not np.isfinite(trace).all():
        raise ValueError("Invalid gradient or incomplete trace")
    # Root orientation Rz(yaw) Ry(pitch). The n1 origin is in the local
    # xz plane, with positive horizontal projection along the root x axis.
    # Reject ambiguous jumps in yaw from the initial straight pose.
    xy = trace[:-1, 3:5] - trace[:-1, :2]
    if np.any(np.linalg.norm(xy, axis=1) < 1e-12):
        raise ValueError("Degenerate head orientation")
    yaw = np.unwrap(np.r_[0., np.arctan2(xy[:, 1], xy[:, 0])])
    if np.max(np.abs(np.diff(yaw))) >= np.pi / 2:
        raise ValueError("Ambiguous head orientation")
    center = np.r_[0., trace[:-1, 1]]
    sides = center[:, None] + np.cos(yaw)[:, None] * np.array([-width_m, width_m])
    return np.clip(.5 + sign * slope * sides, 0., 1.)


def adaptation_drive(c):
    adapted = c[0].copy()
    drive = np.empty_like(c)
    for i, sample in enumerate(c):
        adapted += .001 * (sample - adapted)
        drive[i] = sample - adapted

    return drive


def measure(c, *, drive=None):
    if drive is None:
        drive = adaptation_drive(c)
    if drive.shape != c.shape:
        raise ValueError("Drive and concentration shapes differ")

    def histogram(mask):
        return np.bincount(mask.sum(axis=1), minlength=3).tolist()

    low, high = c == 0., c == 1.
    return dict(min_lr=c.min(0).tolist(), max_lr=c.max(0).tolist(),
                dose_lr_s=(c.sum(0) / 1000).tolist(), mean_c=float(c.mean()),
                field_ms=histogram(low | high), rate_ms=histogram(drive * 48000 * .1 / 1000 >= 1),
                both_low_ms=int(low.all(1).sum()), both_high_ms=int(high.all(1).sum()),
                opposite_ms=int((low.any(1) & high.any(1)).sum()))


def contrast(rows, key, first, second):
    result = {}
    for name in rows[0]:
        if name in ('seed', 'sign', 'group'):
            continue
        means = [np.mean([r[name] for r in rows if r[key] == v], axis=0) for v in (first, second)]
        result[name] = (means[0] - means[1]).tolist()
    return result


def report(partial=False):
    rows = []
    for seed in range(6):
        paths = {(g, s): DEST / f"{seed}-{g}-{s}.npz" for g in ("A+", "B+") for s in (1, -1)}
        if partial and not all(path.exists() for path in paths.values()):
            continue
        params = ROOT / f"data/local/research98/seed{seed}/body.params"
        width = float(params.read_text().split()[21]) / 1000
        if not np.isclose(width, 84.5e-6, atol=1e-15, rtol=0):
            raise ValueError("Unexpected Step 98 head width")
        for (group, sign), path in paths.items():
            with np.load(path) as saved:
                c = concentrations(saved["trace"], sign, width)
            rows.append(dict(seed=seed, group=group, sign=sign, **measure(c)))
    if not rows:
        raise ValueError("No complete seed")
    summary = {}
    for group in ("A+", "B+"):
        subset = [r for r in rows if r["group"] == group]
        summary[group] = dict(plus_minus=contrast(subset, "sign", 1, -1))
        for sign in (1, -1):
            trials = [r for r in subset if r["sign"] == sign]
            summary[group][str(sign)] = {
                k: np.mean([r[k] for r in trials], axis=0).tolist()
                for k in trials[0] if k not in ("seed", "group", "sign")}
    return dict(n_seeds=len(rows)//4, summary=summary, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true", help="Report only complete four-trial seeds")
    print(json.dumps(report(parser.parse_args().partial), indent=2))
