"""Locally pack a Track B frozen KC→MBON graph and the bilateral odor A probe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from export_mobile_brain import DEFAULT, LOCAL, ROOT, export_channels, export_graph
from run_track_b import learned, research_baseline, setup


def export_snapshot(path, prepared, params, seed, plasticity, stripped):
    """Bake one trained state, preserving the measured ORN order on each side."""
    ctx = prepared["ctx"]
    left, right = (np.asarray(prepared[k]) for k in ("a_left", "a_right"))
    if left.shape != (3,) or right.shape != (3,):
        raise ValueError("Expected three odor A ORNs per side")
    ids = np.concatenate((left, right))
    if (ids.dtype.kind not in "iu" or len(np.unique(ids)) != 6 or ids.min() < 0
            or ids.max() >= len(stripped.skids)):
        raise ValueError("Invalid bilateral odor A neuron indices")
    graph = plasticity.bake(stripped)
    channels = SimpleNamespace(state={"odor_left": left, "odor_right": right}, groups=ctx.groups)
    export_graph(path, graph, ctx.background_hz, ctx.background_mv, seed)
    export_channels(path.with_suffix(".orn"), channels, prepared["steer"], params, seed)
    return graph


def export_trained(path, seed, group, training="paired", reference=DEFAULT):
    """Reproduce the conditioning used by run_learned_navigation before export."""
    path = Path(path).resolve()
    if LOCAL.resolve() not in path.parents or path.suffix != ".olb":
        raise ValueError("Choose an .olb under data/local/")
    if seed not in range(6) or group not in ("A+", "B+") or training not in ("paired", "learning_off", "fictive_punishment"):
        raise ValueError("Expected a registered Track B condition")
    source = json.loads(Path(reference).read_text())
    params = source["parameters"]
    fit = ROOT / source["fit"]
    research_baseline.verify_fit(fit)
    if research_baseline.compare(params):
        raise ValueError("Expected the Step 98 reference")
    setup(fit, params)
    s = learned.cond._S
    x, y = (s["odor_a"], s["odor_b"]) if group == "A+" else (s["odor_b"], s["odor_a"])
    net = learned._C["ctx"].network(seed)
    plastic, stripped = learned.cond.train(net, x, y, training, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    graph = export_snapshot(path, learned._C, params, seed, plastic, stripped)
    return dict(seed=seed, group=group, training=training, neurons=len(graph.skids), edges=graph.weights.nnz,
                sha256={p.suffix: hashlib.sha256(p.read_bytes()).hexdigest() for p in (path, path.with_suffix(".orn"))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=range(6), required=True)
    parser.add_argument("--group", choices=("A+", "B+"), required=True)
    parser.add_argument("--training", choices=("paired", "fictive_punishment", "learning_off"), default="paired")
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("Set PYTHONHASHSEED=0")
    print(json.dumps(export_trained(args.out, args.seed, args.group, args.training), indent=2))


if __name__ == "__main__":
    main()
