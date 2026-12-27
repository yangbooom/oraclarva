"""Read completed continuous98 JSON only. No simulator imports or worker creation."""
import json
import math
from pathlib import Path
from statistics import mean

DEST = Path("data/local/l1em_public_connectome/runs/control/mujoco_v1/continuous98")
SEEDS = range(6)
GROUPS = ("A+", "B+")
SIGNS = (1, -1)


def arm_summary(groups):
    a, b = groups
    return dict(changed=[x["changed"] for x in groups],
                start_um=[x["start_um"] for x in groups],
                start_gap_um=a["start_um"] - b["start_um"],
                m4_um=a["toward_um"] - b["toward_um"],
                toward_um=[x["toward_um"] for x in groups],
                pdm_spikes=[x["pdm_spikes"] for x in groups],
                pdm_gap_spikes=b["pdm_spikes"] - a["pdm_spikes"],
                same_pose=a["training"]["pose"] == b["training"]["pose"],
                same_counts=a["training"]["counts"] == b["training"]["counts"])


def summarize(rows):
    by = {}
    for r in rows:
        seed, learn, group, sign = key = tuple(r[k] for k in ("seed", "learn", "group", "sign"))
        if (type(seed) is not int or seed not in SEEDS or type(learn) is not bool or group not in GROUPS
                or type(sign) is not int or sign not in SIGNS or key in by):
            raise ValueError(f"Invalid or duplicate trial: {key}")
        if (type(r["changed"]) is not int or r["changed"] < 0 or (not learn and r["changed"] != 0)
                or not math.isfinite(r["start_um"]) or not math.isfinite(r["delta_um"])
                or type(r["pdm"]) is not int or r["pdm"] < 0
                or set(r["training"]) != {"pose", "counts", "km"}):
            raise ValueError(f"Invalid metrics: {key}")
        by[key] = r

    arms = {}
    pairs = []
    seeds = {}
    for seed in SEEDS:
        for learn, label in ((True, "on"), (False, "off")):
            groups = []
            for group in GROUPS:
                mirror = [by[seed, learn, group, k] for k in SIGNS if (seed, learn, group, k) in by]
                if len(mirror) < 2:
                    continue
                plus, minus = mirror
                if any(plus[k] != minus[k] for k in ("start_um", "changed", "training")):
                    raise ValueError(f"Inconsistent pre-probe state: {seed} {label} {group}")
                item = dict(seed=seed, arm=label, group=group, changed=plus["changed"],
                            start_um=plus["start_um"], training=plus["training"],
                            toward_um=plus["delta_um"] - minus["delta_um"],
                            pdm_spikes=(plus["pdm"] + minus["pdm"]) / 2)
                groups.append(item)
                pairs.append(item)
            if len(groups) == 2:
                if not learn and groups[0]["training"]["km"] != groups[1]["training"]["km"]:
                    raise ValueError("Control weights differ across reward groups")
                arms[seed, label] = arm_summary(groups)
        if (seed, "on") in arms and (seed, "off") in arms:
            on, off = arms[seed, "on"], arms[seed, "off"]
            diff = {k: on[k] - off[k] for k in ("start_gap_um", "m4_um", "pdm_gap_spikes")}
            diff["pdm_by_group"] = [x - y for x, y in zip(on["pdm_spikes"], off["pdm_spikes"], strict=True)]
            diff["start_by_group_um"] = [x - y for x, y in zip(on["start_um"], off["start_um"], strict=True)]
            seeds[seed] = dict(on=on, off=off, corrected=diff)
            arms[seed, "corrected"] = diff
    bounds, means = {}, {}
    for label in ("on", "off", "corrected"):
        complete = [r for (s, a), r in arms.items() if a == label]
        positive = sum(r["m4_um"] > 0 for r in complete)
        bounds[label] = [positive, positive + len(SEEDS) - len(complete)]
        means[label] = {k: mean(r[k] for r in complete) for k in ("m4_um", "start_gap_um", "pdm_gap_spikes")} if complete else None
    passed = None
    if len(seeds) == len(SEEDS):
        passed = all(bounds[k][0] >= 5 and means[k]["m4_um"] > 0 for k in ("on", "corrected"))
    return dict(n=len(by), unique_training_groups=len(pairs), bounds=bounds,
                means=means, passed=passed, seeds=seeds, mirror_pairs=pairs)


def read(folder=DEST):
    rows = []
    for s in SEEDS:
        for learn in (True, False):
            for g in GROUPS:
                for sign in SIGNS:
                    path = folder / str(s) / f"{int(learn)}_{g}_{sign}.json"
                    if not path.exists():
                        continue
                    row = json.loads(path.read_text())
                    if (row["seed"], row["learn"], row["group"], row["sign"]) != (s, learn, g, sign):
                        raise ValueError(path)
                    rows.append(row)
    return summarize(rows)


if __name__ == "__main__":
    print(json.dumps(read(), indent=2))
