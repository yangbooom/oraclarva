"""Cross local cast noise with matched, frozen uniform odor histories."""
from pathlib import Path
import json
import subprocess
import tempfile

import numpy as np

from score_matched_replay import read, ORDERS, ix, DEST


def score(x, seed):
    if x.shape != (6, 2, 2) or not 0 <= seed < 6:
        raise ValueError("expected six paired detector records")
    times, sides = x[:, :, 0], x[:, :, 1]
    if not np.array_equal(times == -1, sides == 0) or not np.isin(sides, range(4)).all():
        raise ValueError("invalid first event")
    original = sides[seed]
    opposite = sorted(original) == [1, 2]
    repeats = int((sides == original).all(axis=1).sum())-1
    return dict(original_opposite=opposite, repeats=repeats, robust=opposite and repeats>=3,
                timing_changed=int((times[:, 0]!=times[:, 1]).sum()),
                opposite_count=int(((sides.min(axis=1)==1)&(sides.max(axis=1)==2)).sum()))


def fixtures():
    root = ix.base.ROOT
    paths = [root/f"data/local/research98/seed{s}/cast" for s in range(6)]
    for ext in ("", ".steer", ".hold"):
        tables = [Path(str(p)+ext).read_text().splitlines() for p in paths]
        if not ext:
            assert len({tuple(t[1:3]) for t in tables}) == 6
            for t in tables:
                del t[1:3]
        assert all(t == tables[0] for t in tables)
    return paths

def build(tmp):
    root = ix.base.ROOT
    exe = Path(tmp)/"first"
    subprocess.run(["c++", "-O3", "-std=c++17", "-ffp-contract=off", "-Wall", "-Werror",
            "native/first_cast_noise.cpp", "native/mobile_cast.cpp", "native/lif_core.cpp",
            "-o", exe], cwd=root, check=True)
    return exe


def main():
    paths = fixtures()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(tmp)
        for s in range(6):
            for order in ORDERS:
                events = read(s, order, "blank", 0)
                pairs = []
                for arm in range(2):
                    buf = subprocess.check_output([exe, str(s), *paths], input=events[:, arm, :7].tobytes())
                    pairs.append(np.fromstring(buf.decode(), dtype=int, sep=" ").reshape(6, 2))
                x = np.stack(pairs, axis=1)
                rows.append(dict(seed=s, order=order, **score(x, s), records=x.tolist()))
    for r in rows:
        print({k:v for k,v in r.items() if k!="records"})
    (DEST/"first_noise.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
