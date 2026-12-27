"""Read archived matched replays only. Compare left/right signals before motor relays."""
from pathlib import Path
import struct
import numpy as np

root = Path(__file__).resolve().parents[1] / "data/local"
runs = root / "l1em_public_connectome/runs/control/mujoco_v1"
for seed in range(6):
    folder = root / f"research98/seed{seed}"
    with (folder / "brain.orn").open("rb") as f:
        assert struct.unpack("<8sI4d", f.read(44))[:2] == (b"OLORN001", seed)
        groups = [np.fromfile(f, "<u4", struct.unpack("<I", f.read(4))[0])
                  for _ in range(7)]
    left, right, pdm = groups[2], groups[3], groups[6]
    assert not set(left) & set(right)
    if not seed:
        reference = groups
        print("L/R/PDM", left, right, pdm)
    for a, b in zip(reference, groups):
        np.testing.assert_array_equal(a, b)
    cast = (folder / "cast").read_text().splitlines()
    assert list(map(float, cast[3].split()[:2])) == [0, 4e-10]
    assert float(cast[4].split()[4]) == 0
    steer = (folder / "cast.steer").read_text().splitlines()
    assert all(int(x.split()[1]) in (8,9) for x in steer
               if x.startswith("synapse ") and int(x.split()[2]) in (8,9))


def first(events):
    ticks = np.flatnonzero(events.any(axis=1))
    return tuple(events[ticks[0]]) if ticks.size else (0,0)


rows = [[], [], []]
paths = sorted((runs / "matched_replay98").glob("*.npz"))
assert len(paths) == 60
for p in paths:
    with np.load(p) as x, np.load(runs / "matched_k1_exchange98" / p.name) as y:
        np.testing.assert_array_equal(x["concentration"], y["concentration"])
        a, b = x["events"], y["events"]
    assert a.shape == b.shape == (20000, 2, 9)
    if "blank" in p.name:
        continue
    for out, u, v in zip(rows, [a[:,0], a[:,0], a[:,1]], [a[:,1], b[:,0], b[:,1]]):
        d = u.astype(int) - v.astype(int)
        side = (d[:,0] != d[:,1]).any()
        gate = d[:,4].any()
        cast = d[:,5:7].any()
        assert gate or not cast
        f, g = first(u[:,5:7]), first(v[:,5:7])
        out.append([side, gate, side and not gate, cast, f != g,
                    f != g and sum(f) == sum(g) == 1])
for row in rows:
    assert len(row) == 48
    print("side gate side_only cast first_category first_switch", np.sum(row,axis=0))
