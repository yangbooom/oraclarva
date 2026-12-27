"""Step 98 single-process second-slot sugar conditioning. No body or behavioral score."""
import json
import math
import os

import numpy as np

from run_track_b import OUT, ROOT, SEEDS, learned, research_baseline, setup

GROUPS = ("A+", "B+")
KEYS = {(s, g) for s in SEEDS for g in GROUPS}


def score(values):
    if set(values) != KEYS or not all(math.isfinite(v) for v in values.values()):
        raise ValueError("Expected six complete and finite reinforcement pairs")
    # First use the original four-decimal ratio, then sum integer units to preserve exact zero.
    units = {key: round(round(float(value), 4) * 10000) for key, value in values.items()}
    differences = [units[s, "B+"] - units[s, "A+"] for s in SEEDS]
    positive = sum(x > 0 for x in differences)
    return dict(difference_pp=[x / 100 for x in differences], positive=positive,
                mean_pp=sum(differences) / (100 * len(SEEDS)), passed=positive >= 5 and sum(differences) > 0)


def first_slot(ref):
    manifest = json.loads((OUT / "manifest.json").read_text())
    if (manifest["fit"], manifest["eta"], manifest["da_threshold"]) != (ref["fit"], .002, 8.):
        raise ValueError("Mismatched training reference")
    rows = {}
    for i, (kind, args) in enumerate(manifest["jobs"]):
        if kind != "paired":
            continue
        seed, group, direction, p = args
        if (p["bg_hz"], p["bg_mv"], p["pdm_input_gain"]) != tuple(
                ref["parameters"][k] for k in ("bg_hz", "bg_mv", "pdm_input_gain")):
            raise ValueError("Mismatched brain settings")
        r = json.loads((OUT / f"{i}.json").read_text())
        if (r["seed"], r["group"], r["condition"], r["training"]) != (seed, group, direction, kind):
            raise ValueError("Mismatched first-slot identity")
        rows[seed, group, direction] = r["aversive_mbon_input_depression"]
    values = {(s, g): rows[s, g, "plus_y"] for s, g in KEYS}
    if len(rows) != 24 or any(rows[s, g, "minus_y"] != v for (s, g), v in values.items()):
        raise ValueError("First-slot duplicate probes disagree")
    return values


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Set PYTHONHASHSEED=0")
    ref = research_baseline.baseline()
    research_baseline.verify_fit(ref["fit"])
    original = first_slot(ref)
    setup(ref["fit"], ref["parameters"])
    cond = learned.cond
    s = cond._S
    out = ROOT / "reward_order98"
    out.mkdir(exist_ok=False)
    values = {}
    for seed in SEEDS:
        for group in GROUPS:
            x, y = (s["odor_a"], s["odor_b"]) if group == "A+" else (s["odor_b"], s["odor_a"])
            net = learned._C["ctx"].network(seed)
            p, _ = cond.train(net, x, y, "paired", seed, reward_second=True)
            depression = 1. - p.km.sum(axis=0) / np.maximum(p.km_initial.sum(axis=0), 1e-12)
            value = float(depression[s["av_local"]].mean())
            values[seed, group] = value
            np.savez_compressed(out / f"{seed}-{group}.npz", naive=p.km_initial, trained=p.km)
            row = dict(seed=seed, group=group, first_slot=original[seed, group], second_slot=round(value, 4),
                       second_slot_raw=value)
            with (out / "trials.jsonl").open("a") as stream:
                print(json.dumps(row), file=stream)
            print(row, flush=True)
    report = dict(fit_sha256=ref["fit_sha256"], first=score(original), second=score(values))
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
