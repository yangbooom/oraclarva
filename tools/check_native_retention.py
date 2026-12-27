"""Inspect one archived paired graph. Only --evolve runs native neural trials."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from check_native_conditioning import ROOT, prepare, compare
from matched_retention import OUT, graph_for, restore

from retention_reference import STAGES, reference


def build(directory):
    exe = directory/"retention"
    subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-Wall", "-Wextra",
                    "-Werror", "-DORACLARVA_RETENTION_HOST", *(ROOT/f"native/{name}.cpp" for name in
                    ("mobile_brain", "mobile_plasticity", "matched_retention_probe")), "-o", exe],
                   check=True)
    return exe


def compare_stages(raw, expected):
    results = {}
    for name in sorted(expected):
        label = (name+"\n").encode()
        if not raw.startswith(label):
            raise ValueError(f"missing native stage {name}")
        size = expected[name].nbytes
        results[name] = compare(raw[len(label):len(label)+size], {name: expected[name]})
        raw = raw[len(label)+size:]
    if raw:
        raise ValueError("trailing native output")
    return results


def check(directory, seed, order, group, evolve=False, *, executable=None):
    archive = OUT/f"{seed}-{order}-{group}.npz"
    if evolve and not archive.is_file():
        raise ValueError(f"missing Python reference {archive}")
    _, net, ctx, state, _ = prepare(directory, seed, group, "paired")
    trained = graph_for(seed, order, group)
    checked = directory/"verified.olb"
    # Python reconstructs the original projection and checks full CSR roundtrip.
    plastic, _, digest = restore(seed, order, group, net, ctx, state, checked)
    if (not np.array_equal(plastic.modulation, state["modulation"]) or
            plastic.eta != state["eta"] or plastic.da_threshold != state["da_threshold"]):
        raise ValueError("training and retention plasticity differ")
    if hashlib.sha256(checked.read_bytes()).hexdigest() != digest:
        raise ValueError("trained graph changed during verification")
    rows = json.loads((trained.parent/f"{seed}.json").read_text())
    matches = [r["graph"] for r in rows if r["seed"] == seed and r["group"] == group
               and r["slot"] == order.index(group[0])+1]
    if not matches or set(matches) != {digest}:
        raise ValueError("wrong archived reward condition")
    initial = dict(naive=plastic.km_initial, trained=plastic.km)
    expected = reference(archive, digest, initial) if evolve else initial
    exe = executable or build(directory)
    raw = subprocess.check_output([exe, directory, checked, order, "--evolve" if evolve else "--inspect"])
    results = compare_stages(raw, expected)
    return dict(seed=seed, order=order, group=group, graph=digest, evolved=evolve,
                exact=all(r["exact"] for r in results.values()), stages=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", required=True, type=int, choices=range(6))
    parser.add_argument("--order", required=True, choices=("AB", "BA"))
    parser.add_argument("--group", required=True, choices=("A+", "B+"))
    parser.add_argument("--evolve", action="store_true", help="Run 28 neural exposures against saved Python matrices")
    args = parser.parse_args()
    if os.getenv("PYTHONHASHSEED") != "0":
        parser.error("set PYTHONHASHSEED=0")
    with tempfile.TemporaryDirectory() as directory:
        report = check(Path(directory), **vars(args))
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["exact"] else 1)
