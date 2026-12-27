"""Compare archived simultaneous reward with zero-rate, RNG-matched sugar inputs."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from audit_k1_gate import OUT, d, trial

DEST = OUT.with_name("k1_sugar98")


def compare(rows, first=True):
    times = {}
    for name, group in rows.items():
        stats = np.array([r["stats"] for r in group])
        selected = stats[:, :, :1 if first else 3, 0, :, 1]
        if not np.array_equal(selected[..., 0], selected[..., 1]):
            raise ValueError("unexpected difference between gates")
        times[name] = selected[..., 0].sum(axis=2)/10
    a, b = times["no_sugar"].T
    a_s, b_s = times["paired"].T
    contrasts = dict(odor=b-a, sugar_b=b_s-b, sugar_a=a_s-a, interaction=(b_s-b)-(a_s-a))
    return dict(times_ms={k: v.tolist() for k, v in times.items()},
                contrasts={k: dict(delta_ms=v.tolist(), positive=int((v>0).sum()), mean_ms=float(v.mean()),
                                   passed=bool((v>0).sum() >= 5 and v.mean() > 0))
                           for k, v in contrasts.items()})


def main():
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    ref, ctx, _ = d.load_reference()
    d.cond._setup(d.ROOT/ref["fit"], d.ETA, da_threshold=d.THRESHOLD)
    old = [r for r in map(json.loads, (OUT/"trials.jsonl").read_text().splitlines()) if r["condition"] == "paired"]
    if [r["seed"] for r in old] != list(range(6)):
        raise ValueError("missing archive")
    rows = dict(paired=old, no_sugar=[])
    DEST.mkdir()
    with TemporaryDirectory() as tmp, (DEST/"trials.jsonl").open("x") as out:
        for seed in range(6):
            record = trial(ctx, d.cond._S, ctx.network(seed), seed, "paired", Path(tmp), no_sugar=True)
            if any(record[k] != old[seed][k] for k in ("contacts", "modulation", "dan_ids", "kc_count")):
                raise ValueError("archive mapping mismatch")
            rows["no_sugar"].append(record)
            print(json.dumps(record), file=out, flush=True)
            print(seed, record["changes"][:2], flush=True)
    report = dict(first=compare(rows), pooled=compare(rows, False))
    (DEST/"report.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
