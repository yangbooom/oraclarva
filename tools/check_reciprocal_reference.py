"""Verify seed 0 reward B+ both ways via Python and original hemisphere labels."""
import json
import os
import tarfile

import numpy as np

from run_reciprocal_probe import DEST, learned, load_reference, read_trial, setup


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Set PYTHONHASHSEED=0")
    ref, _, _ = load_reference()
    p = ref["parameters"]
    setup(ref["fit"], p)
    ctx = learned._C["ctx"]
    with tarfile.open(ctx.fit.SNAPSHOT) as archive:
        raw = json.load(archive.extractfile("annotations_for_skeletons.json"))
    odor = learned.cond._S["odor_b"]
    for side in ("left", "right"):
        ids = set(ctx.state["base"].ids(ctx.fit._members(raw, "mw " + side)))
        selected = np.array([i for i in odor if i in ids], dtype=np.int64)
        if len(selected) != 3:
            raise ValueError("Invalid receptor count")
        learned._C["a_" + side] = selected
    for sign, direction in ((1, "plus_y"), (-1, "minus_y")):
        path = DEST / "paired" / "0" / f"B+_{sign}.json"
        expected = read_trial(path, 0, "paired", "B+", sign)
        params = dict(p, duration_s=20., gradient=5000., training="paired")
        y = learned.run_one((0, "B+", direction, params))["displacement_y_um"]
        print(json.dumps(dict(sign=sign, python_um=y, native_um=expected)), flush=True)
        if y != expected:
            raise ValueError("Displacement mismatch")


if __name__ == "__main__":
    main()
