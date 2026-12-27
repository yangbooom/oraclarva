"""Read complete registered odor pairs and 40 s extensions without pooling seeds."""
import argparse
import json
import math
from statistics import mean

from delayed_preference import DEST, KINDS
from run_reciprocal_probe import CONDITIONS, OUT, score


def summarize(rows, kind):
    if set(rows) != set(range(6)):
        raise ValueError("Incomplete seed set")
    sign = {"paired": 1, "fictive_punishment": -1, "learning_off": 0}[kind]
    result = {}
    for key in rows[0]:
        v = [rows[s][key] for s in range(6)]
        if not all(map(math.isfinite, v)):
            raise ValueError("Nonfinite score")
        n = sum(x * sign > 0 if sign else x == 0 for x in v)
        passed = n >= 5 and sign * mean(v) > 0 if sign else n == 6
        result[key] = dict(values=v, expected=n, mean=mean(v), passed=passed)
    return result


def delayed(kind):
    jobs = json.loads((OUT/"manifest.json").read_text())["jobs"]
    rows = {}
    for seed in range(6):
        y = {}
        for i, (name, args) in enumerate(jobs):
            if name != kind or args[0] != seed:
                continue
            row = json.loads((DEST/f"{i}.json").read_text())
            ref = json.loads((OUT/f"{i}.json").read_text())
            for trial in (ref, row):
                if [trial[k] for k in ("training", "seed", "group", "condition")] != [kind, *args[:3]]:
                    raise ValueError("Mismatched extension")
            if row["y20"] != ref["displacement_y_um"]:
                raise ValueError("Prefix mismatch")
            y[tuple(args[1:3])] = row
        def toward(group, key):
            return y[group, "plus_y"][key] - y[group, "minus_y"][key]
        rows[seed] = {key: toward("A+", key)-toward("B+", key) for key in ("y20", "y40")}
    return summarize(rows, kind)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delayed", action="store_true")
    args = parser.parse_args()
    if args.delayed:
        report = {k: delayed(k) for k in KINDS}
    else:
        report = {k: summarize({s: score(s, k) for s in range(6)}, k) for k in CONDITIONS}
    print(json.dumps(report, indent=2))
