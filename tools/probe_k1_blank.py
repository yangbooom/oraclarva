"""Complete the first-slot odor x reward comparison using two additional controls."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from audit_k1_gate import OUT, d, trial

DEST = OUT.with_name("k1_blank98")


def analyze(by_arm):
    times = {}
    for arm, names in (("paired", ("AS", "BS")), ("no_sugar", ("A", "B")),
                       ("no_odor", ("sugar", "blank"))):
        rows = by_arm[arm]
        if [r["seed"] for r in rows] != list(range(6)):
            raise ValueError("missing seeds")
        values = np.asarray([r["stats"] for r in rows])[:, :, 0, 0, :, 1]
        if not np.array_equal(values[:, :, 0], values[:, :, 1]):
            raise ValueError("unexpected gate difference")
        for i, label in enumerate(names):
            times[label] = values[:, i, 0]/10
    sugar = times["sugar"]-times["blank"]
    diffs = {"sugar": sugar, **{name: times[name+"S"]-times[name]-sugar for name in "AB"}}
    return dict(first_ms={k: v.tolist() for k, v in times.items()},
                effects={k: dict(delta_ms=v.tolist(), mean_ms=float(v.mean()),
                                positive=int((v>0).sum()), passed=bool((v>0).sum() >= 5 and v.mean()>0))
                         for k, v in diffs.items()})


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    ref, ctx, _ = d.load_reference()
    d.cond._setup(d.ROOT/ref["fit"], d.ETA, da_threshold=d.THRESHOLD)
    rows = {"no_odor": []}
    for arm, path in (("paired", OUT), ("no_sugar", OUT.with_name("k1_sugar98"))):
        rows[arm] = [r for r in map(json.loads, (path/"trials.jsonl").read_text().splitlines())
                     if r["condition"] == arm]
    DEST.mkdir()
    with TemporaryDirectory() as tmp, (DEST/"trials.jsonl").open("x") as out:
        for s in range(6):
            row = trial(ctx, d.cond._S, ctx.network(s), s, "paired", Path(tmp), no_odor=True)
            for arm in ("paired", "no_sugar"):
                if any(rows[arm][s][key] != row[key] for key in ("dan_ids", "contacts", "modulation", "kc_count")):
                    raise ValueError("incompatible archive")
            rows["no_odor"].append(row)
            print(json.dumps(row), file=out, flush=True)
            print(s, row["changes"], row["first_peaks"], flush=True)
    report = analyze(rows)
    (DEST/"report.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
