"""Read run_brain_crawl.py JSON files with sibling --save-traces directories.

Emit JSON with mean backward travel per cycle (µm). node_slip_um is indexed
from head to tail, starting at zero. slip_um averages nodes 3 through 10.
Stride, period and contraction retain the runner's median conventions.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from run_brain_crawl import SEGS, forward_cycles


def analyze_trace(trace):
    cycles, _ = forward_cycles({s: trace[f"spikes_{s}"] for s in SEGS})
    xy = trace["nodes_um"].astype(float)
    casts = trace["casts"]
    groups = {"all_cycles": [], "straight_cycles": [], "cast_cycles": []}
    for i, j in cycles:
        # Keep samples whose timestamps fall in [i, j), in milliseconds.
        x = xy[(i + 9) // 10:(j + 9) // 10]
        if len(x) < 2:
            raise ValueError(f"too few samples for cycle [{i}, {j})")
        displacement = (x[-1] - x[0]).mean(axis=0)
        distance = np.linalg.norm(displacement)
        if not np.isfinite(distance) or distance == 0:
            raise ValueError(f"undefined forward axis for cycle [{i}, {j})")
        steps = np.diff(x @ (displacement / distance), axis=0)
        slip = np.maximum(0, -steps).sum(axis=0)
        groups["all_cycles"].append(slip)
        has_cast = np.any((i <= casts) & (casts < j))
        groups["cast_cycles" if has_cast else "straight_cycles"].append(slip)

    def summarize(rows):
        if not rows:
            return None
        return {
            "cycles": len(rows),
            "slip_um": float(np.asarray(rows)[:, 3:11].mean(axis=1).mean()),
            "node_slip_um": np.mean(rows, axis=0).tolist(),
        }

    return {key: summarize(rows) for key, rows in groups.items()}


def measure(path):
    runs = []
    for row in sorted(json.loads(path.read_text())["runs"], key=lambda r: r["seed"]):
        seed = row["seed"]
        with np.load(path.with_suffix("") / f"seed{seed}.npz") as trace:
            groups = analyze_trace(trace)
        for key, stats in groups.items():
            if (stats or {}).get("cycles", 0) != (row[key] or {}).get("cycles", 0):
                raise ValueError(f"{path} seed {seed}: inconsistent {key} count")
            if stats:
                stats.update(row[key])
        runs.append({"seed": seed, **groups})
    return {"source": str(path), "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    reports = [measure(path) for path in parser.parse_args().results]
    output = {"reports": reports}
    if len(reports) == 2:
        a, b = [report["runs"] for report in reports]
        if not a or [r["seed"] for r in a] != [r["seed"] for r in b]:
            parser.error("paired comparison requires matching seeds")
        if any(r["all_cycles"] is None for r in a + b):
            parser.error("paired comparison requires forward cycles for every seed")
        output["paired_median_delta"] = {
            key: float(np.median([y["all_cycles"][key] - x["all_cycles"][key]
                                  for x, y in zip(a, b)]))
            for key in ("stride_um", "slip_um")
        }
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
