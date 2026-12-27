"""Audit only the saved 0–999 ms of dn_timing98. No brain or body imports."""
import json
from pathlib import Path

import numpy as np

DEST = Path("data/local/l1em_public_connectome/runs/control/mujoco_v1/dn_timing98")


def differences(a, b, skids):
    delta = a.astype(np.int64) - b.astype(np.int64)
    ticks, cells = np.nonzero(delta)
    if not len(ticks):
        return None
    return dict(first_ms=int(ticks[0]), first_skids=[skids[i] for i in np.flatnonzero(delta[ticks[0]])],
                changed_ms=len(np.unique(ticks)), cells=len(np.unique(cells)),
                net=int(delta.sum()), cell_total_l1=int(np.abs(delta.sum(axis=0)).sum()),
                events=[[int(t), skids[i], int(delta[t, i])] for t, i in zip(ticks, cells, strict=True)])


def audit(folder=DEST):
    meta = json.loads((folder / "groups.json").read_text())
    results = {}
    for seed in range(6):
        data = {}
        for group in ("A+", "B+"):
            with np.load(folder / f"{seed}-{group}-A.npz") as a, np.load(folder / f"{seed}-{group}-B.npz") as b:
                if set(a.files) != set(b.files) or set(a.files) != set(meta["groups"]) | {"sums", "delivered"}:
                    raise ValueError("Inconsistent channels")
                for k in a.files:
                    if len(a[k]) != 4000 or len(b[k]) != 4000:
                        raise ValueError("Expected 4000 ms")
                    np.testing.assert_array_equal(a[k][:1000], b[k][:1000])
                data[group] = {k: a[k][:1000] for k in a.files}
        x, y = data["A+"], data["B+"]
        rows = {k: differences(x[k], y[k], ids["skids"]) for k, ids in meta["groups"].items()}
        for i, k in enumerate(meta["output_order"]):
            delivered = np.flatnonzero(x["delivered"][:, i] != y["delivered"][:, i])
            summed = np.flatnonzero(x["sums"][:999, i] != y["sums"][:999, i])
            np.testing.assert_array_equal(delivered, summed + 1)
            if rows[k]:
                rows[k]["first_delivered_ms"] = int(delivered[0]) if len(delivered) else None
        results[seed] = {k: r for k, r in rows.items() if r is not None}
    return results


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
