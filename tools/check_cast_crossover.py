"""Cross existing uniform brain inputs with six cast random streams."""
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from export_research_bundle import ROOT, verify


def main():
    home = ROOT/"data/local/research98"
    folders = [home/f"seed{i}" for i in range(6)]
    for i, folder in enumerate(folders):
        if verify(folder)["seed"] != i:
            raise ValueError("Seed mismatch")
        if (folder/"cast").read_text().splitlines()[3:] != (folders[0]/"cast").read_text().splitlines()[3:]:
            raise ValueError("Non-random cast difference")
        for name in ("cast.steer", "cast.hold"):
            if (folder/name).read_bytes() != (folders[0]/name).read_bytes():
                raise ValueError("Cast wiring differs")
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp)/"cross"
        sources = ["lif_core", "mobile_cast", "mobile_brain", "mobile_plasticity", "cast_crossover"]
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-Wall", "-Wextra",
                        "-Werror", *(ROOT/f"native/{s}.cpp" for s in sources), "-o", exe], check=True)
        raw = subprocess.check_output([exe, *folders])
    import io
    b, k, t, n = np.loadtxt(io.BytesIO(raw), dtype=int).T
    counts = np.zeros((6, 6), dtype=int)
    for i in range(6):
        with np.load(ROOT/f"data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98/seed{i}.npz") as ref:
            np.testing.assert_array_equal(t[(b == i) & (k == i)], ref["casts"])
        for j in range(6):
            counts[i, j] = n[(b == i) & (k == j)].sum()
    (home/"cast_cross.txt").write_bytes(raw)
    print(counts)
    print("PDM", [int(n[(b == i) & (k == -1)].sum()) for i in range(6)])
    for m in (counts, counts.T):
        print("unique maximum", int((m[1] > np.delete(m, 1, axis=0).max(axis=0)).sum()))


if __name__ == "__main__":
    main()
