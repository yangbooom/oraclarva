"""Compare one saved adb instrumentation capture with archived Python retention weights."""
import argparse
import hashlib
import json
from zipfile import BadZipFile
from pathlib import Path
import re

from android_instrumentation import research_result, unique
from retention_reference import STAGES, reference

RUNS = Path(__file__).resolve().parents[1]/"data/local/l1em_public_connectome/runs/control/mujoco_v1"


def read_reference(seed, order, group, runs):
    slot = order.index(group[0])+1
    training = runs/"matched_training98"
    graph = hashlib.sha256((training/f"{seed}-{slot}-{group}.olb").read_bytes()).hexdigest()
    rows = json.loads((training/f"{seed}.json").read_text(), object_pairs_hook=unique)
    if {r["graph"] for r in rows if (r["seed"], r["slot"], r["group"]) == (seed, slot, group)} != {graph}:
        raise ValueError("wrong archived training graph")
    matrices = reference(runs/f"matched_retention98/{seed}-{order}-{group}.npz", graph, {})
    return graph, matrices


def verify(text, seed, order, group, runs=RUNS):
    if type(seed) is not int or seed not in range(6) or order not in ("AB", "BA") or group not in ("A+", "B+"):
        raise ValueError("invalid requested retention condition")
    row = research_result(text)
    condition = dict(matched="retention-"+order, seed=seed, order=order, group=group)
    if type(row.get("seed")) is not int:
        raise ValueError("invalid retention metadata")
    hashes = row.pop("stage_sha256", None)
    if row != condition:
        raise ValueError("device condition mismatch")
    if (not isinstance(hashes, dict) or set(hashes) != STAGES or
            any(not isinstance(v, str) or not re.fullmatch("[0-9a-f]{64}", v) for v in hashes.values())):
        raise ValueError("expected 12 named SHA-256 digests")

    graph, matrices = read_reference(seed, order, group, runs)
    stages = {}
    for name, matrix in matrices.items():
        digest = hashlib.sha256(matrix.tobytes()).hexdigest()
        stages[name] = dict(python_sha256=digest, device_sha256=hashes[name], exact=digest == hashes[name])
    mismatches = [name for name, result in stages.items() if not result["exact"]]
    return dict(**condition, graph=graph, exact=not mismatches, mismatches=mismatches, stages=stages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=range(6))
    parser.add_argument("--order", required=True, choices=("AB", "BA"))
    parser.add_argument("--group", required=True, choices=("A+", "B+"))
    args = parser.parse_args()
    try:
        report = verify(args.capture.read_text(), args.seed, args.order, args.group)
    except (OSError, ValueError, KeyError, BadZipFile, EOFError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["exact"] else 1)
