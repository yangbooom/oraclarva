"""Repack two saved seed-0 conditioning cases and check their recorded parity, offline."""
import json
import re
import tempfile
from pathlib import Path

from export_android_conditioning import ROOT, BASE, pack, verify_training
from export_research_bundle import digest


def compare_inputs(paired, off):
    cfg = paired["training.cfg"]
    prefix = b"OLTRAIN1 3066 0 A+ paired 0.002 8\n"
    if not cfg.startswith(prefix) or off != {
        **paired, "training.cfg": cfg.replace(b" paired ", b" learning_off ", 1)
    }:
        raise ValueError("inputs must differ only at the paired/learning_off gate")


def validate_result(row, case):
    changed = row["changed_weights"]
    if (row["case"] != case or row["phase"] != "trained" or row["exact"] is not True
            or row["differences"] != {} or row["fields"] != 25 or row["matrix_shape"] != [222,48]
            or not re.fullmatch("[0-9a-f]{64}", row["native_sha256"])
            or row["native_sha256"] != row["python_sha256"] or row["increased_weights"] != 0
            or type(changed) is not int or not 0 <= changed <= 222*48
            or (changed > 0) != (case["training"] == "paired")):
        raise ValueError("invalid training report or plasticity outcome")
    return changed


def check(local):
    root = local/"conditioning98"
    dual = root/"android-dual/seed0"
    verify_training(dual)
    inputs, changed = {}, {}
    with tempfile.TemporaryDirectory() as tmp:
        for gate, folder in (("paired","paired-seed0-A"), ("learning_off","off-seed0-A")):
            source = root/folder
            target = Path(tmp)/gate
            spec = pack(local/"research98/seed0", source, target)
            meta = json.loads((source/"training.json").read_text())
            if (spec["training"] != gate or spec["group"] != "A+" or spec["schema"] != 2
                    or meta["reference_sha256"] != digest(local/"l1em_public_connectome/runs/control/mujoco_v1/crawl_v98.json")):
                raise ValueError("unexpected training case")
            inputs[gate] = {k:(target/k).read_bytes() for k in spec["files"]}
            row = json.loads((source/"comparison.json").read_text())
            changed[gate] = validate_result(row, meta)
    compare_inputs(inputs["paired"], inputs["learning_off"])
    for name in BASE | {"training.cfg"}:
        if inputs["paired"][name] != (dual/name).read_bytes():
            raise ValueError(f"dual Android input differs: {name}")
    return dict(seed=0, group="A+", changed=changed, identical_files=sorted(BASE),
                evidence="saved training reports and repacked Android inputs")


if __name__ == "__main__":
    print(json.dumps(check(ROOT/"data/local"), indent=2))
