"""Pack one fitted step 98 graph locally. Do not redistribute the fitted graph."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oraclarva.brain_body import BrainContext  # noqa: E402
from oraclarva.brain_sim import BrainParams  # noqa: E402

LOCAL = ROOT / "data/local"
DEFAULT = LOCAL / "l1em_public_connectome/runs/control/mujoco_v1/crawl_v98.json"


def context(reference):
    report = json.loads(Path(reference).read_text())
    p = report["parameters"]
    fit_rel = report.get("fit") or report["meta"]["fit"]
    ctx = BrainContext.load(ROOT / fit_rel, p["bg_hz"], p["bg_mv"],
                            {"PDM-DN": p["pdm_input_gain"]})
    return ctx, p


def fitted_graph(reference, seed):
    ctx, p = context(reference)
    sign = p.get("sign_seed")
    return ctx.network(seed if sign is None else sign), ctx.background_hz, ctx.background_mv, seed


def export_graph(path, net, background_hz, weight_mv, seed):
    p = BrainParams()
    w = net.weights.tocsr()
    n = len(net.skids)
    if w.shape != (n, n) or not 0 < n <= 65536 or w.nnz > 2**32-1:
        raise ValueError("unsupported graph size")
    w.check_format(full_check=True)
    prob = np.broadcast_to(np.asarray(background_hz, dtype=float), (n,)) * p.dt_ms / 1000.
    if not np.isfinite(prob).all() or np.any(prob < 0) or not np.isfinite(w.data).all():
        raise ValueError("invalid probability or weight")
    if not weight_mv:
        prob = np.zeros(n)
    with path.open("wb") as output:
        output.write(struct.pack("<8sIIIdd", b"OLBRAIN1", n, w.nnz, seed % 2**32,
                                 weight_mv, np.exp(-p.dt_ms/p.tau_ms)))
        for a, dtype in ((w.indptr,"<u4"),(w.indices,"<u2"),(w.data,"<f8"),(prob,"<f8")):
            output.write(np.asarray(a, dtype=dtype).tobytes())


def export_channels(path, ctx, steer, params, seed):
    """Step 98 bilateral ORNs and descending projections, in fitted CSR order."""
    from numba.np.random._constants import ke_double, we_double, fe_double, ziggurat_exp_r
    kw = params.get("transducer_kw") or {}
    if kw.get("log_c0") is not None:
        raise ValueError("only the step 98 linear transducer is supported")
    beta = 0.7 if kw.get("beta") is None else float(kw["beta"])
    tau_s = 1.0 if kw.get("tau_s") is None else float(kw["tau_s"])
    inh_scale = 0.2 if kw.get("inhibition_scale") is None else float(kw["inhibition_scale"])
    groups = [ctx.state["odor_left"], ctx.state["odor_right"], steer["left"], steer["right"],
              ctx.groups["MDN"], ctx.groups["dVNC_to_A8_A9"], ctx.groups["PDM-DN"]]
    with path.open("wb") as out:
        out.write(struct.pack("<8sI4d", b"OLORN001", seed, params["transducer_hz"],
                              beta, tau_s, inh_scale))
        for group in groups:
            out.write(struct.pack("<I", len(group)))
            out.write(np.asarray(group, dtype="<u4").tobytes())
        # Start independent NumPy PCG64 streams without reimplementing SeedSequence.
        for side_seed in (seed, seed + 7919):
            state = np.random.PCG64(side_seed).state["state"]
            for k in ("state", "inc"):
                out.write(state[k].to_bytes(16, "little"))
        # Numerical integration tables used by the local NumPy-compatible sampler.
        for a,dtype in ((ke_double, "<u8"),(we_double, "<f8"),(fe_double, "<f8")):
            assert len(a)==256
            out.write(np.asarray(a, dtype=dtype).tobytes())
        out.write(struct.pack("<d",ziggurat_exp_r))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT)
    parser.add_argument("--seed", type=int, choices=range(8), default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    path = args.out.resolve()
    if LOCAL.resolve() not in path.parents or path.suffix != ".olb":
        parser.error("choose a local data/local/*.olb output")
    path.parent.mkdir(parents=True, exist_ok=True)
    from run_brain_odor_navigation import steering_groups
    ctx, p = context(args.reference)
    sign = p.get("sign_seed")
    graph = (ctx.network(args.seed if sign is None else sign), ctx.background_hz,
             ctx.background_mv, args.seed)
    export_channels(path.with_suffix(".orn"), ctx, steering_groups(ctx), p, args.seed)
    export_graph(path, *graph)
    print(json.dumps(dict(neurons=len(graph[0].skids), edges=graph[0].weights.nnz,
                          bytes=path.stat().st_size, seed=args.seed,
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())))


if __name__ == "__main__":
    main()
