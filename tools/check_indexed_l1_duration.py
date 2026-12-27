"""Host-only full L1 fixed-rate indexed retrieval across the old 20-bit tick boundary."""
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from export_mobile_brain import DEFAULT, ROOT, context, export_graph
from export_research_bundle import verify, digest
from oraclarva.brain_sim import BrainStepper


def checkpoints():
    edge = 2**20
    return sorted({*range(10000, 1200001, 10000), edge-1, edge, edge+1, 1199999})


def run():
    base = ROOT / "data/local/research98/seed0"
    spec = verify(base)
    ctx, _ = context(DEFAULT)
    net = ctx.network(0)
    if len(net.skids) != 3066 or spec["seed"] != 0:
        raise ValueError("Expected Step 98 full seed 0 graph")
    rates = {int(i): hz for side, hz in (("left", 130.), ("right", 390.))
             for i in ctx.state["odor_" + side]}
    if len(rates) != 12:
        raise ValueError("Expected twelve distinct ORNs")
    oracle = BrainStepper(net, seed=0, background_hz=ctx.background_hz,
                          background_weight_mv=ctx.background_mv)
    oracle.enable_indexed_retrieval()
    ends = checkpoints()
    chunks = np.diff([0, *ends])
    stimulus = " ".join(f"{i} {rates[i]}" for i in sorted(rates))
    plan = "".join(f"{n} {len(rates)} {stimulus}\n" for n in chunks)
    with tempfile.TemporaryDirectory() as tmp:
        graph = Path(tmp) / "brain.olb"
        export_graph(graph, net, ctx.background_hz, ctx.background_mv, 0)
        if digest(graph) != spec["files"]["brain.olb"]:
            raise ValueError("Different fitted brain")
        exe = Path(tmp) / "probe"
        subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off",
                        "-DORACLARVA_PROBE_COUNTER", "-DORACLARVA_PROBE_THIN",
                        "native/mobile_brain.cpp", "native/mobile_brain_probe.cpp",
                        "-o", exe], cwd=ROOT, check=True)
        raw = subprocess.check_output([exe, graph], input=plan.encode())
    offset = total = 0
    names = ("spikes", "voltage", "conductance", "refractory", "ring", "background_next")
    for n, end in zip(chunks, ends, strict=True):
        counts = oracle.advance(int(n)*.1, rates)
        total += int(counts.sum())
        for name, expected in zip(names, (counts, *oracle.state[:5]), strict=True):
            actual = np.frombuffer(raw, expected.dtype, expected.size, offset).reshape(expected.shape)
            if not np.isfinite(expected).all() or actual.tobytes() != expected.tobytes():
                raise ValueError(f"Divergence at tick {end} in {name}")
            offset += expected.nbytes
    if oracle.step != 1200000 or len(raw) != offset or not total:
        raise ValueError("Incomplete or silent comparison")
    return dict(seed=0, neurons=3066, rates_hz=rates, ticks=oracle.step, checkpoints=ends,
                compared=names, bytes_compared=offset, spikes=total, exact=True,
                graph_sha256=spec["files"]["brain.olb"], trace_sha256=hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    print(json.dumps(run()))
