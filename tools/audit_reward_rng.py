"""Offline audit of potential shared-stream draw mismatches, never replay spikes."""
import json

import numpy as np

from audit_movement_exposure import DEST, concentrations


def schedule(c):
    adapted = c[0].copy()
    factor = np.ones(2)
    calls = np.zeros(len(c), dtype=int)
    reset = np.zeros_like(c)
    for t, sample in enumerate(c):
        adapted += .001 * (sample - adapted)
        d = sample - adapted
        calls[t] = 30 * int(np.count_nonzero(d > 0))  # 3 ORNs per active side, 10 ticks
        for side, drive in enumerate(d):
            target = min(1., max(0., 1. + min(0., drive) / .05))
            if target > .999:
                target = 1.
            if abs(target - factor[side]) > .001 or (target != factor[side] and target in (0., 1.)):
                factor[side] = target
                reset[t, side] = 1 if target > 0 else -1
    return calls, reset


def first(mask):
    pos = np.flatnonzero(mask)
    return int(pos[0]) if pos.size else None


def report():
    root = DEST.parent
    fixed = list(map(json.loads, (root / "reward_order_response98/probes.jsonl").read_text().splitlines()))
    assert len(fixed) == 24
    combined = {}
    for key in ("valence", "PDM-DN"):
        values = {(r["seed"], r["group"], r["odor"]): r[key] for r in fixed}
        delta = [sum(s * (values[i,"A+",o] - values[i,"B+",o]) for s,o in ((1,"A"),(-1,"B")))/2
                 for i in range(6)]
        saved = json.loads((root/"reward_order_response98/report.json").read_text())["second"][key]["combined"]
        np.testing.assert_array_equal(delta, saved["delta"])
        combined[key] = saved
    timing = json.loads((DEST / "report.json").read_text())
    rows = []
    for r in timing:
        seed, sign = r["seed"], r["sign"]
        dn = min((r[k] for k in ("left","right","mdn","forward","pdm") if r[k] is not None), default=None)
        c = []
        for g in ("A+", "B+"):
            with np.load(DEST / f"{seed}-{g}-{sign}.npz") as data:
                c.append(concentrations(data["trace"], sign, .08449999999999999 / 1000))
        prefix = 20000 if r["xyz"] is None else r["xyz"] + 1
        np.testing.assert_array_equal(c[0][:prefix], c[1][:prefix])
        if dn is not None:
            assert dn < prefix
        (a, x), (b, y) = map(schedule, c)
        rows.append(dict(seed=seed, sign=sign, first_dn_ms=dn, first_xyz_ms=r["xyz"],
                         first_stim_count_ms=first(a != b), first_orn_reset_mask_ms=first(np.any(x != y, axis=1)),
                         unequal_stim_ms=int(np.sum(a != b)), stim_draw_delta=int((a-b).sum())))
    return dict(square=combined, movement_estimated=rows)


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
