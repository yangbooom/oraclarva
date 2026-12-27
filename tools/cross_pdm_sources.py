"""Exchange entire outgoing sign assignments of variable PDM input neurons."""
import argparse
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from cross_brain_signs import HOME, ROOT, context, DEFAULT, export_graph, verify


def exchange(other):
    ctx, _ = context(DEFAULT)
    nets = [ctx.network(i) for i in range(6)]
    signs = np.stack([net.signs for net in nets])
    direct = nets[0].weights[:, ctx.groups["PDM-DN"]].getnnz(axis=1) > 0
    mask = direct & (np.ptp(signs, axis=0) > 0)
    if mask.sum() != 48:
        raise ValueError("Unexpected input population")
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        exe = Path(tmp)/"cross"
        sources = ["lif_core", "mobile_cast", "mobile_brain", "mobile_plasticity", "cast_crossover"]
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-Wall", "-Wextra",
                        "-Werror", *(ROOT/f"native/{s}.cpp" for s in sources), "-o", exe], check=True)
        inputs = []
        for i in range(6):
            folder = HOME/f"seed{i}"
            if verify(folder)["seed"] != i:
                raise ValueError("Seed mismatch")
            work = Path(tmp)/str(i)
            work.mkdir()
            for name in ("brain.orn", "cast", "cast.steer", "cast.hold"):
                (work/name).symlink_to(folder/name)
            inputs.append(work)
        for j in other:
            for target, donor in ((1, j), (j, 1)):
                replacement = np.where(mask, signs[donor], signs[target])
                original = ctx.state["signs"][target]
                try:
                    ctx.state["signs"][target] = replacement
                    net = ctx.network(target)
                finally:
                    ctx.state["signs"][target] = original
                np.testing.assert_array_equal(net.signs, replacement)
                if (abs(net.weights) != abs(nets[target].weights)).nnz:
                    raise ValueError("Connection magnitude changed")
                for i, work in enumerate(inputs):
                    export_graph(work/"brain.olb", net, ctx.background_hz, ctx.background_mv, i)
                raw = subprocess.check_output([exe, *inputs])
                (HOME/f"exchange{target}_{donor}.txt").write_bytes(raw)
                print(target, donor, "changed", int(sum(replacement != signs[target])), flush=True)


def average(name):
    _, k, _, n = np.loadtxt(HOME/f"{name}.txt", dtype=int).T
    return n[k>=0].sum()/36


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--others", nargs="+", type=int, choices=(0,2,3,4,5))
    args = parser.parse_args()
    if args.others:
        exchange(args.others)
    else:
        high = average("sign_cross1")
        for j in (0,2,3,4,5):
            low = average(f"sign_cross{j}")
            print(j, (high-average(f"exchange1_{j}"))/(high-low),
                  (average(f"exchange{j}_1")-low)/(high-low))
