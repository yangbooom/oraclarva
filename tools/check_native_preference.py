"""Check odor A against Python trials or odor B against Python-trained frozen native trials."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
from check_native_research import build, displacement_y_um
from export_research_bundle import ROOT, digest, verify
from export_trained_brain import export_trained


def validate_training(directory, spec, metadata, group, training):
    if (metadata["seed"], metadata["group"], metadata["training"], metadata["fit_sha256"]) != (
            spec["seed"], group, training, spec["fit"]):
        raise ValueError("Mismatched native training protocol")
    for name in ("brain.olb", "brain.orn", "training.cfg"):
        if digest(directory/name) != metadata["files"][name]:
            raise ValueError(f"Corrupted training input: {name}")
    if metadata["files"]["brain.olb"] != spec["files"]["brain.olb"]:
        raise ValueError("Different initial brain")


def reciprocal_references(root, seed, group, training):
    from run_reciprocal_probe import read_trial
    expected = {}
    for direction, sign in (("plus_y",1), ("minus_y",-1)):
        path = root/training/str(seed)/f"{group}_{sign}.json"
        y = read_trial(path, seed, training, group, sign)
        casts = json.loads(path.read_text())["cast_steps"]
        if type(casts) is not int or not 0 <= casts <= 20000:
            raise ValueError(f"invalid cast count in {path}")
        expected[direction] = {"y_um":y, "cast_steps":casts}
    return expected


def compare_b(trace, reference):
    if (trace.shape != (20000,46) or not np.isfinite(trace).all()
            or not np.isin(trace[:,45], [0.,1.]).all()):
        raise ValueError("invalid native B trace")
    y = displacement_y_um(trace)
    casts = int(trace[:,45].sum())
    return dict(native_um=y, reference_um=reference["y_um"], delta_um=y-reference["y_um"],
                native_cast_steps=casts, reference_cast_steps=reference["cast_steps"],
                exact=(y==reference["y_um"] and casts==reference["cast_steps"]))


def odor_a_references(source,seed,group,training):
    jobs = json.loads((source / "manifest.json").read_text())["jobs"]
    expected = {}
    for i, (name, args) in enumerate(jobs):
        if name == training and args[:2] == [seed, group]:
            r = json.loads((source/f"{i}.json").read_text())
            if (r["training"], r["seed"], r["group"], r["condition"]) != (name, seed, group, args[2]):
                raise ValueError("Mismatched Python trial")
            expected[args[2]] = r["displacement_y_um"]
    if set(expected) != {"plus_y", "minus_y"}:
        raise ValueError("Need complete paired Python trials")
    return expected


def check(folder, group, training, native_training=False, odor="A"):
    if odor not in ("A","B") or (odor=="B" and not native_training):
        raise ValueError("odor B requires --native-training")
    spec = verify(folder)
    seed = spec["seed"]
    source = ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1"
    expected = (reciprocal_references(source/"reciprocal98", seed, group, training)
                if odor=="B" else odor_a_references(source/"track_b98",seed,group,training))
    with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
        work = Path(tmp)
        for name in spec["files"]:
            if name not in {"brain.olb", "brain.orn"}:
                shutil.copyfile(folder/name, work/name)
        extra = []
        if native_training:
            from check_native_conditioning import prepare
            training_dir = work/"inputs"
            metadata, *_ = prepare(training_dir, seed, group, training)
            validate_training(training_dir, spec, metadata, group, training)
            for name in ("brain.olb", "brain.orn"):
                shutil.copyfile(training_dir/name, work/name)
            extra = [training_dir/"training.cfg"]
            if odor == "B":
                from export_android_conditioning import check_channels
                check_channels(training_dir, seed)
                if digest(training_dir/"brain_b.orn") != metadata["files"]["brain_b.orn"]:
                    raise ValueError("corrupt odor B channels")
                shutil.copyfile(training_dir/"brain_b.orn", work/"brain_b.orn")
                extra.append("B")
        else:
            metadata = export_trained(work/"brain.olb", seed, group, training)
        exe = build(work)
        rows = {}
        for direction, gy in (("plus_y", 5000), ("minus_y", -5000)):
            raw = subprocess.check_output([exe, work, "20000", str(gy), *extra])
            trace = np.frombuffer(raw, dtype=np.float64).reshape(20000, 46)
            if odor=="B":
                rows[direction] = compare_b(trace, expected[direction])
                continue
            y = displacement_y_um(trace)
            rows[direction] = dict(native_um=y, python_um=expected[direction], delta_um=y-expected[direction])
        exact = all(r["exact"] if odor=="B" else r["delta_um"]==0 for r in rows.values())
        return dict(model=metadata, odor=odor, reference="reciprocal98" if odor=="B" else "track_b98",
                    trials=rows, exact=exact)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--group", choices=("A+", "B+"), required=True)
    parser.add_argument("--training", choices=("paired", "learning_off", "fictive_punishment"), default="paired")
    parser.add_argument("--native-training", action="store_true")
    parser.add_argument("--odor", choices=("A","B"), default="A")
    a = parser.parse_args()
    if a.odor=="B" and not a.native_training:
        parser.error("select --native-training to compare B to the frozen reciprocal probes")
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("Set PYTHONHASHSEED=0")
    result = check(a.bundle, a.group, a.training, a.native_training, a.odor)
    print(json.dumps(result, indent=2))
    if not result["exact"]:
        raise SystemExit(1)
