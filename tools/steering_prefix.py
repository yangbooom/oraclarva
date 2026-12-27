"""Isolate crossed steering inhibition up to first muscle divergence."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import tempfile

import numpy as np

from audit_first_heading import classify
from matched_replay import SOURCE, DEST, ORDERS, GROUPS, ix
from score_matched_replay import read


def run(exe, s, order, arm, sign):
    folder = ix.base.ROOT / f"data/local/research98/seed{s}"
    with np.load(SOURCE/f"{s}-{order}-{arm}-{sign}.npz") as z:
        trace = z["trace"]
    events = read(s, order, arm, sign)[:, GROUPS.index(arm), :7]
    x = np.column_stack((trace, events))
    assert x.shape == (20000, 53) and np.isfinite(x).all()
    t = int(subprocess.check_output([exe, folder, folder, "--swap-steering"], input=x.tobytes()))
    assert -1 <= t < len(x)
    h = classify(trace, sign)
    return dict(seed=s, order=order, arm=arm, sign=sign, control=t,
                cast=h["cast_tick"], bend_ms=h["ms5"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        exe = ix.base.build(Path(tmp), driver="relay_prefix")
        with ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(run, exe, s, order, arm, k)
                    for s in range(6) for order in ORDERS for arm in GROUPS for k in (-1, 1)]
            rows = [j.result() for j in jobs]
    bends = [r for r in rows if r["bend_ms"] is not None]
    print(len(rows), len(bends), sum(r["control"] >= 0 for r in rows),
          sum(0 <= r["control"] < r["bend_ms"]-1 for r in bends))
    (DEST/"steering_prefix.json").write_text(json.dumps(rows, indent=2))
