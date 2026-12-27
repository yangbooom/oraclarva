"""Native channel reader and a known post-learning weight."""
import shutil
import struct
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import export_trained_brain as trained  # noqa: E402
from oraclarva.brain_sim import BrainNetwork, Plasticity  # noqa: E402


def test_fixed_graph_and_three_orns_per_side(tmp_path):
    initial = BrainNetwork(list("abcdefgh"), np.ones(8), csr_matrix(([42.], ([6], [7])), shape=(8, 8)))
    p = Plasticity(kc_idx=np.array([6]), mbon_idx=np.array([7]), dan_idx=np.array([5]), modulation=np.ones((1, 1)))
    stripped = p.attach(initial)
    p.km[:] = 21.
    ctx = SimpleNamespace(state={"odor_left": [6], "odor_right": [7]},
                          groups={"MDN": [6], "dVNC_to_A8_A9": [7], "PDM-DN": [6]},
                          background_hz=100., background_mv=6.)
    params = dict(transducer_hz=48000., transducer_kw=dict(beta=1., tau_s=1., inhibition_scale=.05))
    setup = dict(ctx=ctx, a_left=[2, 0, 1], a_right=[4, 3, 5], steer={"left": [6], "right": [7]})
    path = tmp_path / "frozen.olb"
    graph = trained.export_snapshot(path, setup, params, 4, p, stripped)
    assert graph.weights[6, 7] == 21.
    assert initial.weights[6, 7] == 42.
    assert ctx.state["odor_left"] == [6]
    raw = path.with_suffix(".orn").read_bytes()
    assert struct.unpack_from("<8I", raw, struct.calcsize("<8sI4d")) == (3, 2, 0, 1, 3, 4, 3, 5)
    with pytest.raises(ValueError):
        trained.export_snapshot(path, dict(setup, a_right=[4, 3, 1]), params, 4, p, stripped)
    if not shutil.which("c++"):
        pytest.skip("C++17 required for native parser")
    probe = tmp_path / "probe"
    subprocess.run(["c++", "-std=c++17", "native/mobile_brain.cpp", "native/mobile_brain_probe.cpp",
                    "-o", probe], cwd=ROOT, check=True)
    subprocess.run([probe, path, path.with_suffix(".orn")], input=b"", check=True)
