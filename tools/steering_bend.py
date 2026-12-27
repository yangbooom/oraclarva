"""Closed-loop first bend after exchanging descending steering outputs only."""
import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from matched_replay import DEST, SOURCE, graph_for, ix, prepare

OUT = DEST.parent/"steering_bend98"


def bend(x):
    angle = np.degrees(np.arctan2(x[:, 1]-x[:, 4], x[:, 3]-x[:, 0]))
    idx = np.flatnonzero(np.abs(angle) >= 5)
    return (int(idx[0])+1, int(np.sign(angle[idx[0]]))) if len(idx) else (None, 0)


def run(exe, folder, s, rows):
    folder.mkdir()
    assert len(list(prepare(folder, s))) == 8
    for r in rows:
        o, a, k = r["order"], r["arm"], r["sign"]
        name = f"{s}-{o}-{a}-{k}.npz"
        with np.load(SOURCE/name) as z:
            x = z["trace"]
        t, side = bend(x)
        assert t == r["bend_ms"]
        u, alt = t, side
        rerun = 0 <= r["control"] < (t or 20000)
        if rerun:
            shutil.copyfile(graph_for(s, o, a), folder/"brain.olb")
            raw = subprocess.check_output([exe, folder, str(k*ix.base.d.GRADIENT)])
            y = np.frombuffer(raw, np.float64).reshape(-1, 46)
            assert np.isfinite(y).all() and len(y) > r["control"]
            np.testing.assert_array_equal(x[:r["control"]], y[:r["control"]])
            u, alt = bend(y)
            assert len(y) == (u or 20000)
            np.savez_compressed(OUT/name, trace=y)
        r.update(original=side, swapped=alt, swapped_ms=u, rerun=rerun)
    print(s, len(rows), sum(r["rerun"] for r in rows), flush=True)
    return rows


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    rows = json.loads((DEST/"steering_prefix.json").read_text())
    assert len(rows) == 48
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        exe = ix.base.build(root, driver="steering_bend", counter=True, thin=True)
        with ThreadPoolExecutor(6) as pool:
            jobs = [pool.submit(run, exe, root/str(s), s, [r for r in rows if r["seed"] == s])
                    for s in range(6)]
            results = [r for job in jobs for r in job.result()]
    (OUT/"report.json").write_text(json.dumps(results, indent=2))
