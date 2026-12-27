"""Measure natural anterior and posterior rotations from saved Step 98 poses."""
import json
from pathlib import Path

import numpy as np


def measure(nodes, casts, a5=()):
    def angle(i, j):
        xy = nodes[:, i].astype(float) - nodes[:, j]
        return np.rad2deg(np.unwrap(np.arctan2(xy[:, 1], xy[:, 0])))

    head, rear = angle(0, 3), angle(9, 12)
    starts = [int(t) for i, t in enumerate(casts) if i == 0 or t - casts[i-1] >= 2000]
    rows = []
    for i, t in enumerate(starts):
        # Last stored pose at or before onset, sampled at 10 ms intervals.
        k = t // 10
        if t < 2000 or k + 1000 >= len(nodes):
            continue
        if i + 1 < len(starts) and starts[i+1] <= t + 10000:
            continue
        delta = head[k:k+301] - head[k]
        peak = delta[np.argmax(abs(delta))]
        rows.append(dict(ms=t, peak=abs(peak), rear5=np.sign(peak)*(rear[k+500]-rear[k]),
                         rear10=np.sign(peak)*(rear[k+1000]-rear[k])))
        stop = starts[i+1] if i+1 < len(starts) else len(nodes)*10
        last = max(c for c in casts if c < stop)
        waves = [int(w) for w in a5 if last < w < stop]
        if len(waves) >= 6:
            rows[-1].update(sixth_ms=waves[5], rear6waves=np.sign(peak)*(rear[waves[5]//10]-rear[k]))
    return rows


if __name__ == "__main__":
    root = Path("data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98")
    for seed in range(6):
        with np.load(root / f"seed{seed}.npz") as z:
            print(json.dumps(dict(seed=seed, events=measure(z["nodes_um"], z["casts"], z["spikes_A5"]))))
