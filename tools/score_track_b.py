"""Read completed Step 98 trials, without interpreting missing trials as failures."""
import json
from statistics import mean

from run_track_b import OUT, ROOT, SEEDS, touch


def summarize(rows):
    learning = {}
    for kind in ("paired", "fictive_punishment", "learning_off"):
        y = {(r["seed"], r["group"], r["condition"]): r["displacement_y_um"]
             for name, r in rows if name == kind}
        pairs = {}
        for s in SEEDS:
            if all((s, g, c) in y for g in ("A+", "B+") for c in ("plus_y", "minus_y")):
                a, b = (y[s, g, "plus_y"] - y[s, g, "minus_y"] for g in ("A+", "B+"))
                pairs[s] = {"toward_a_after_a_um": a, "toward_a_after_b_um": b, "m4_um": a - b}
        m = [p["m4_um"] for p in pairs.values()]
        learning[kind] = dict(seeds=pairs, positive=sum(x > 0 for x in m),
                              negative=sum(x < 0 for x in m), mean_um=mean(m) if m else None)
    passed = None
    if all(len(x["seeds"]) == len(SEEDS) for x in learning.values()):
        reward, punishment, off = (learning[k] for k in ("paired", "fictive_punishment", "learning_off"))
        passed = (reward["positive"] >= 5 and reward["mean_um"] > 0
                  and punishment["negative"] >= 5 and punishment["mean_um"] < 0
                  and off["negative"] == off["positive"] == 0)
    chem = {(r["seed"], r["start_bearing_deg"]): r for name, r in rows if name == "chemo" and r["seed"] < 4}
    gate = {(r["seed"], r["start_bearing_deg"]): r for name, r in rows if name == "gate_off"}
    paired = [key for key in chem if key in gate and key[1] != 0]
    angled = [r for (s, b), r in chem.items() if b != 0]
    h = mean(r["navigation_index_1s"] for r in chem.values()) if chem else None
    p = sum(chem[k]["navigation_index_1s"] > gate[k]["navigation_index_1s"] for k in paired)
    l = sum(r["late_abs_bearing_deg"] < 45. for r in angled)
    complete = len(chem) == 16 and len(paired) == 6 and len(angled) == 12
    return dict(completed=len(rows), learning=learning, learning_pass=passed,
                touch=touch.summarize([r for name, r in rows if name == "touch"]),
                chemo=dict(h1=h, n=len(chem), p1=p, pairs=len(paired), l1=l, angled=len(angled),
                           passed=(h > .15 and p >= 5 and l >= 9) if complete else None),
                chemo_extra=[r for name, r in rows if name == "chemo" and r["seed"] >= 4])


def memory_contrasts(scores, training):
    """Positive contrasts mean the predicted change, for reward or punishment."""
    om, rest = scores["omission"], scores["rest"]
    if any(om[k] != rest[k] for k in ("naive", "trained", "retained")) or om["naive"] != 0:
        raise ValueError("Unmatched pre-intervention state")
    sign = {"paired": 1, "fictive_punishment": -1}[training]
    return dict(acquisition=sign * om["trained"], retention=sign * om["retained"],
                extinction_vs_rest=abs(rest["rest"]) - abs(om["omission"]),
                extinction_vs_retained=abs(om["retained"]) - abs(om["omission"]),
                relearning_change=sign * (om["retrained"] - om["omission"]),
                relearning_direction=sign * om["retrained"],
                rest_retrained=sign * rest["retrained"])


def memory_summary(training):
    root = ROOT / "track_b98_memory" / training
    scores = {}
    for seed in SEEDS:
        arms = {}
        for arm in ("omission", "rest"):
            stages = {}
            for stage in ("naive", "trained", "retained", arm, "retrained"):
                paths = [root / arm / g / str(seed) / f"{stage}.json" for g in ("A+", "B+")]
                if not all(path.exists() for path in paths):
                    continue
                y = {}
                for group, path in zip(("A+", "B+"), paths, strict=True):
                    record = json.loads(path.read_text())
                    if record["stage"] != stage or record["arm"] != arm:
                        raise ValueError(path)
                    for row in record["runs"]:
                        if (row["group"], row["training"], row["seed"]) != (group, training, seed):
                            raise ValueError(path)
                        y[group, row["condition"]] = row["displacement_y_um"]
                stages[stage] = ((y["A+", "plus_y"] - y["A+", "minus_y"])
                                 - (y["B+", "plus_y"] - y["B+", "minus_y"]))
            if len(stages) == 5:
                arms[arm] = stages
        if len(arms) == 2:
            scores[seed] = memory_contrasts(arms, training)
    gates = {}
    if len(scores) == len(SEEDS):
        for key in next(iter(scores.values())):
            values = [v[key] for v in scores.values()]
            gates[key] = dict(positive=sum(x > 0 for x in values), mean=mean(values))
            if key != "rest_retrained":
                gates[key]["passed"] = gates[key]["positive"] >= 5 and mean(values) > 0
    return dict(complete_seeds=scores, contrasts=gates)


def main():
    plan = json.loads((OUT / "manifest.json").read_text())["jobs"]
    rows = []
    for i, (kind, args) in enumerate(plan):
        path = OUT / f"{i}.json"
        if path.exists():
            row = json.loads(path.read_text())
            if kind in ("chemo", "gate_off"):
                key = (row["seed"], row["start_bearing_deg"])
            elif kind == "touch":
                key = (row["seed"], row["condition"])
            else:
                key = (row["seed"], row["group"], row["condition"])
                if row["training"] != kind:
                    raise ValueError(path)
            if tuple(args[:-1]) != key:
                raise ValueError(path)
            rows.append((kind, row))
    report = summarize(rows)
    report["memory"] = {kind: memory_summary(kind) for kind in ("paired", "fictive_punishment")}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
