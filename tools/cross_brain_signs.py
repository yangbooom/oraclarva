"""Factor sign draws and sensory/background streams under the same uniform field."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from export_mobile_brain import context, DEFAULT, export_graph
from export_research_bundle import ROOT, verify

HOME = ROOT/"data/local/research98"


def run(signs):
    folders = [HOME/f"seed{i}" for i in range(6)]
    ctx, params = context(DEFAULT)
    if params["sign_seed"] is not None:
        raise ValueError("Expected sample-dependent sign draws")
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        exe = Path(tmp)/"cross"
        sources = ["lif_core", "mobile_cast", "mobile_brain", "mobile_plasticity", "cast_crossover"]
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-Wall", "-Wextra",
                        "-Werror", *(ROOT/f"native/{s}.cpp" for s in sources), "-o", exe], check=True)
        inputs = []
        for i, folder in enumerate(folders):
            if verify(folder)["seed"] != i:
                raise ValueError("Seed mismatch")
            work = Path(tmp)/str(i)
            work.mkdir()
            for name in ("brain.orn", "cast", "cast.steer", "cast.hold"):
                (work/name).symlink_to(folder/name)
            inputs.append(work)
        original = np.loadtxt(HOME/"cast_cross.txt", dtype=int)
        for s in signs:
            net = ctx.network(s)
            for i, work in enumerate(inputs):
                export_graph(work/"brain.olb", net, ctx.background_hz, ctx.background_mv, i)
            if (inputs[s]/"brain.olb").read_bytes() != (folders[s]/"brain.olb").read_bytes():
                raise ValueError("Graph mismatch")
            raw = subprocess.check_output([exe, *inputs])
            import io
            rows = np.loadtxt(io.BytesIO(raw), dtype=int)
            np.testing.assert_array_equal(rows[rows[:,0] == s], original[original[:,0] == s])
            (HOME/f"sign_cross{s}.txt").write_bytes(raw)
            print(s, "matched", flush=True)


def summarize():
    counts = np.zeros((6,6))
    pdm = np.zeros_like(counts)
    for s in range(6):
        b,k,t,n = np.loadtxt(HOME/f"sign_cross{s}.txt", dtype=int).T
        for i in range(6):
            counts[s,i] = n[(b == i) & (k >= 0)].sum()/6
            pdm[s,i] = n[(b == i) & (k == -1)].sum()
    print("mean casts", counts.round(2), "PDM", pdm)
    for m in (counts, counts.T):
        print("unique maximum", int((m[1] > np.delete(m, 1, axis=0).max(axis=0)).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signs", type=int, nargs="+", choices=range(6))
    args = parser.parse_args()
    if args.signs:
        run(args.signs)
    else:
        summarize()
