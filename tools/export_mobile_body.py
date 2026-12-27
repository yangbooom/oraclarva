"""Export the generated step 98 MJCF and its external passive-law parameters."""
import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from oraclarva.mujoco_body import F, K_AX, L, _safe, node_half_sizes_m  # noqa: E402
from oraclarva.research_baseline import baseline  # noqa: E402

LOCAL = ROOT / "data/local"
DEFAULT = LOCAL / "l1em_public_connectome/runs/control/mujoco_v1/crawl_v98.json"


def reference_body(reference=DEFAULT, *, parameters=None):
    from run_brain_odor_navigation import make_larva
    if parameters is not None:
        params = dict(parameters)
    else:
        # CI can use the checked-in step 98 manifest without a local L1EM fit.
        ref_path = Path(reference)
        report = baseline() if ref_path == DEFAULT and not ref_path.exists() else json.loads(ref_path.read_text())
        params = report["parameters"]
    if not (params["posterior_calibration"] and params["t1_wave_only"]):
        raise ValueError("expected step 98 calibrated body")
    return make_larva(params)[0].body.mujoco


def export_body(directory, body):
    p = body.params
    dt = body.model.opt.timestep
    if (p.hydrostatic_scale or p.mouth_hook_anchor_scale != 1 or p.mouth_hook_lateral_anchor_scale
            or p.swing_lateral_traction_fraction is not None or body.n_nodes != 13
            or body.data.time or np.any(body.data.qpos) or abs(dt-1e-4) > 1e-15):
        raise ValueError("unsupported body options or initial state")
    directory.mkdir(parents=True, exist_ok=True)
    (directory/"body.xml").write_text(body.xml, encoding="utf-8")
    k2, c = p.k2_n_per_m*K_AX, p.c_n_s_per_m*K_AX
    decay = np.exp(-dt*k2/c) if c > 0 else 0.
    alpha = 1.-np.exp(-dt/p.normal_force_tau_s) if p.normal_force_tau_s > 0 else 1.
    values = (body._k1, k2, decay, p.compression_stiffness_scale, int(p.compression_relaxation),
              p.adhesion_n_per_node*F, p.adhesion_capture_m*L, p.contact_gate_force_n*F, alpha,
              p.swing_strain_start, p.swing_strain_full, p.swing_traction_fraction,
              p.drag_backward_n_s_per_m, p.drag_forward_n_s_per_m, p.drag_lateral_n_s_per_m,
              p.ground_stick_force_n, p.ground_lateral_stick_scale, p.free_lateral_head_nodes, node_half_sizes_m(body.spec)[0][1]*L)
    with (directory/"body.params").open("w", encoding="utf-8") as f:
        print("OLBODY01", mujoco.mj_version(), len(body._act_index), file=f)
        print(*values, file=f)
        print(*body._rest_len, file=f)
        for key in body._act_index:
            print(key, "a_"+_safe(key), file=f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if LOCAL.resolve() not in args.out.resolve().parents:
        parser.error("choose a directory below data/local")
    export_body(args.out, reference_body(args.reference))
