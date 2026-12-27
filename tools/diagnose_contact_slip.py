#!/usr/bin/env python3
"""Diagnose physical pad-floor contact slip and neural/mechanical state across Step 98 crawl.

Compiles a temporary instrumented copy of the Step 98 native host (without
modifying ``native/`` or ``src/oraclarva/``), replays ``crawl_v98`` seeds 0..5
with AT MOST 2 simulation workers, verifies exact 46-column parity against
``crawl_v98/seed{s}.npz``, and saves per-seed / per-cycle / per-node contact-slip
diagnostics under ``data/local/research98/seed1_diag/``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

from check_native_research import compare_trace  # noqa: E402
from export_research_bundle import verify  # noqa: E402
from run_brain_crawl import SEGS, interval_audit  # noqa: E402

ARCHIVE = ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98"
OUT_DIR = ROOT / "data/local/research98/seed1_diag"

# Per-ms binary record emitted by the temporary instrumented driver:
# - trace[46] (float64): exact 46-col ResearchLoop output
# - normal_nN[13] (float64): mean filtered normal_ (nN) over 10 substeps
# - raw_normal_nN[13] (float64): mean actual mj_contactForce[0] (nN) over 10 substeps
# - v_ax_mm_s[13] (float64): mean actuator_velocity[ax_i] (mm/s, + = backward/tail)
# - v_lat_mm_s[13] (float64): mean actuator_velocity[lat_i] (mm/s)
# - b_ax[13] (float64): mean effective axial damping coeff (model units)
# - b_lat[13] (float64): mean effective lateral damping coeff (model units)
# - swing_factor[13] (float64): mean swing traction factor in [swing_, 1.0]
# - stick_sat_ax[13] (float64): fraction of substeps where stick_ capped b_ax
# - stick_sat_lat[13] (float64): fraction of substeps where stick_ capped b_lat
# - slip_fwd_mm_s[13] (float64): load-weighted local forward contact speed (mm/s, + = headward)
# - slip_lat_mm_s[13] (float64): load-weighted local lateral contact speed (mm/s)
# - slip_rear_imp_frac[13] (float64): fraction of substeps with local rearward pad slip (v_fwd < 0)
# - strain[12] (float64): end-of-ms segment compression strain (-qpos/rest_length)
# - cast_lr[2] (float64): cast:left, cast:right spike flags
# - relax_lr[12] (float64): cast relaxation_ (A1..A6 x L/R)
# - hold_trace[18] (float64): TurnHoldCircuit trace (T1..A6 x L/R)
# - axial_flags[20] (float64):
#     0..5: mechanosensory:shortening:A1..A6 (4..9)
#     6..11: A27h:A1..A6 (13..18)
#     12..17: GDL:A1..A6 (19..24)
#     18: SEZ-DN1 (43)
#     19: Pair1 (3)
DIAG_DTYPE = np.dtype([
    ("trace", "<f8", (46,)),
    ("normal_nN", "<f8", (13,)),
    ("raw_normal_nN", "<f8", (13,)),
    ("v_ax_mm_s", "<f8", (13,)),
    ("v_lat_mm_s", "<f8", (13,)),
    ("b_ax", "<f8", (13,)),
    ("b_lat", "<f8", (13,)),
    ("swing_factor", "<f8", (13,)),
    ("stick_sat_ax", "<f8", (13,)),
    ("stick_sat_lat", "<f8", (13,)),
    ("slip_fwd_mm_s", "<f8", (13,)),
    ("slip_lat_mm_s", "<f8", (13,)),
    ("slip_rear_imp_frac", "<f8", (13,)),
    ("strain", "<f8", (12,)),
    ("cast_lr", "<f8", (2,)),
    ("relax_lr", "<f8", (12,)),
    ("hold_trace", "<f8", (18,)),
    ("axial_flags", "<f8", (20,)),
])


def _sub(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise ValueError(f"Could not find patch anchor in {path.name}: {old!r}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def build_instrumented_host(tmp_dir: Path) -> Path:
    import mujoco  # noqa: PLC0415

    native = tmp_dir / "native"
    native.mkdir(parents=True, exist_ok=True)
    for src in (ROOT / "native").iterdir():
        if src.suffix in (".h", ".hpp", ".inc", ".cpp"):
            shutil.copyfile(src, native / src.name)

    # 1. Patch mobile_mujoco.hpp to expose a MsDiag struct and accumulator
    mj_hpp = native / "mobile_mujoco.hpp"
    _sub(
        mj_hpp,
        "  const State& normal() const { return normal_; }",
        """  const State& normal() const { return normal_; }
  struct MsDiag {
    std::array<double, 13> normal_nN{};
    std::array<double, 13> raw_normal_nN{};
    std::array<double, 13> v_ax_mm_s{};
    std::array<double, 13> v_lat_mm_s{};
    std::array<double, 13> b_ax{};
    std::array<double, 13> b_lat{};
    std::array<double, 13> swing_factor{};
    std::array<double, 13> stick_sat_ax{};
    std::array<double, 13> stick_sat_lat{};
    std::array<double, 13> slip_fwd_mm_s{};
    std::array<double, 13> slip_lat_mm_s{};
    std::array<double, 13> slip_rear_imp_frac{};
    std::array<double, 12> strain{};
  };
  MsDiag last_diag{};""",
    )

    # 2. Patch mobile_mujoco.cpp to accumulate substep diagnostics without altering physics
    mj_cpp = native / "mobile_mujoco.cpp"
    _sub(
        mj_cpp,
        "    double contact = gate_ > 0 ? std::min(1., normal_[i]/gate_) : 1.;\n"
        "    contact *= 1. - (1.-swing_) * fraction;\n"
        "    auto drag = [&](int index, double coefficient, double limit) {\n"
        "      double b = contact * coefficient * 1e6;\n"
        "      if (stick_ > 0)\n"
        "        b = std::min(b, contact * limit * 1e9 /\n"
        "                          std::max(std::abs(d->actuator_velocity[index]), 1e-12));\n"
        "      m->actuator_biasprm[mjNBIAS*index + 2] = -b;\n"
        "    };\n"
        "    drag(ax_[i], d->actuator_velocity[ax_[i]] > 0 ? backward_ : forward_, stick_);\n"
        "    drag(lat_[i], i >= free_head_ ? lateral_ : 0., stick_*lateral_stick_);",
        """    const double sw = 1. - (1.-swing_) * fraction;
    double contact = gate_ > 0 ? std::min(1., normal_[i]/gate_) : 1.;
    contact *= sw;
    auto drag = [&](int index, double coefficient, double limit, bool& sat, double& b_out) {
      double b = contact * coefficient * 1e6;
      sat = false;
      if (stick_ > 0) {
        const double b_lim = contact * limit * 1e9 / std::max(std::abs(d->actuator_velocity[index]), 1e-12);
        if (b_lim < b) {
          b = b_lim;
          sat = true;
        }
      }
      b_out = b;
      m->actuator_biasprm[mjNBIAS*index + 2] = -b;
    };
    bool sat_ax = false, sat_lat = false;
    double b_ax_val = 0., b_lat_val = 0.;
    drag(ax_[i], d->actuator_velocity[ax_[i]] > 0 ? backward_ : forward_, stick_, sat_ax, b_ax_val);
    drag(lat_[i], i >= free_head_ ? lateral_ : 0., stick_*lateral_stick_, sat_lat, b_lat_val);
    last_diag.normal_nN[i] += normal_[i];
    last_diag.v_ax_mm_s[i] += d->actuator_velocity[ax_[i]];
    last_diag.v_lat_mm_s[i] += d->actuator_velocity[lat_[i]];
    last_diag.b_ax[i] += b_ax_val;
    last_diag.b_lat[i] += b_lat_val;
    last_diag.swing_factor[i] += sw;
    last_diag.stick_sat_ax[i] += sat_ax ? 1.0 : 0.0;
    last_diag.stick_sat_lat[i] += sat_lat ? 1.0 : 0.0;""",
    )
    _sub(
        mj_cpp,
        "void MobileMujoco::AdvanceMillisecond() {\n  for (int step = 0; step < 10; ++step) {",
        """void MobileMujoco::AdvanceMillisecond() {
  last_diag = {};
  std::array<double, 13> slip_w_sum{};
  for (int step = 0; step < 10; ++step) {""",
    )
    _sub(
        mj_cpp,
        "    UpdateNormals();",
        """    // Capture post-step2 contact force and contact-point slip velocity
    for (int c = 0; c < data_->ncon; ++c) {
      const auto& con = data_->contact[c];
      if (con.geom[0] != floor_ && con.geom[1] != floor_) continue;
      const int pad = con.geom[0] == floor_ ? con.geom[1] : con.geom[0];
      const auto it = std::find(pads_.begin(), pads_.end(), pad);
      if (it == pads_.end()) continue;
      const int i = static_cast<int>(it - pads_.begin());
      double w6[6]{};
      mj_contactForce(model_.get(), data_.get(), c, w6);
      const double fn = std::abs(w6[0]);
      double jac[3 * 39]{}, v[3]{};
      mj_jac(model_.get(), data_.get(), jac, nullptr, con.pos, model_->geom_bodyid[pad]);
      mju_mulMatVec(v, jac, data_->qvel, 3, model_->nv);
      const auto* R = data_->xmat + 9 * nodes_[i];
      const double norm = std::hypot(R[0], R[3]);
      const double v_fwd = -(v[0] * R[0] + v[1] * R[3]) / std::max(norm, 1e-12);
      const double v_lat = (v[0] * R[3] - v[1] * R[0]) / std::max(norm, 1e-12);
      last_diag.raw_normal_nN[i] += fn;
      last_diag.slip_fwd_mm_s[i] += fn * v_fwd;
      last_diag.slip_lat_mm_s[i] += fn * v_lat;
      if (v_fwd < 0.) last_diag.slip_rear_imp_frac[i] += fn;
      slip_w_sum[i] += fn;
    }
    UpdateNormals();""",
    )
    _sub(
        mj_cpp,
        "    contacts_ += data_->ncon;\n    constraints_ += data_->nefc;\n#endif\n  }\n}",
        """    contacts_ += data_->ncon;
    constraints_ += data_->nefc;
#endif
  }
  for (int i = 0; i < kNodes; ++i) {
    last_diag.normal_nN[i] *= 0.1;
    last_diag.raw_normal_nN[i] *= 0.1;
    last_diag.v_ax_mm_s[i] *= 0.1;
    last_diag.v_lat_mm_s[i] *= 0.1;
    last_diag.b_ax[i] *= 0.1;
    last_diag.b_lat[i] *= 0.1;
    last_diag.swing_factor[i] *= 0.1;
    last_diag.stick_sat_ax[i] *= 0.1;
    last_diag.stick_sat_lat[i] *= 0.1;
    if (slip_w_sum[i] > 0.) {
      last_diag.slip_fwd_mm_s[i] /= slip_w_sum[i];
      last_diag.slip_lat_mm_s[i] /= slip_w_sum[i];
      last_diag.slip_rear_imp_frac[i] /= slip_w_sum[i];
    }
  }
  for (int i = 1; i < kNodes; ++i) {
    last_diag.strain[i - 1] = -data_->qpos[qpos_[i]] / rest_length_[i];
  }
}""",
    )

    # 3. Patch research_loop.hpp to record cast/relaxation/hold/axial spikes
    loop_hpp = native / "research_loop.hpp"
    _sub(
        loop_hpp,
        "  const MobileMujoco& body() const { return body_; }",
        """  const MobileMujoco& body() const { return body_; }
  struct ExtraDiag {
    std::array<double, 2> cast_lr{};
    std::array<double, 12> relax_lr{};
    std::array<double, 18> hold_trace{};
    std::array<double, 20> axial_flags{};
  };
  ExtraDiag last_extra{};""",
    )
    _sub(
        loop_hpp,
        "    row[45] = frame.cast[0] || frame.cast[1];",
        """    row[45] = frame.cast[0] || frame.cast[1];
    last_extra = {};
    last_extra.cast_lr = {frame.cast[0] ? 1.0 : 0.0, frame.cast[1] ? 1.0 : 0.0};
    for (int s = 0; s < 6; ++s) {
      last_extra.relax_lr[2 * s] = frame.relaxation[s][0];
      last_extra.relax_lr[2 * s + 1] = frame.relaxation[s][1];
    }
    const auto& ht = cast_.trace();
    std::copy(ht.begin(), ht.end(), last_extra.hold_trace.begin());
    for (auto id : spikes) {
      if (id >= 4 && id <= 9) last_extra.axial_flags[id - 4] = 1.0;
      else if (id >= 13 && id <= 18) last_extra.axial_flags[6 + (id - 13)] = 1.0;
      else if (id >= 19 && id <= 24) last_extra.axial_flags[12 + (id - 19)] = 1.0;
      else if (id == 43) last_extra.axial_flags[18] = 1.0;
      else if (id == 3) last_extra.axial_flags[19] = 1.0;
    }""",
    )

    # 4. Write a dedicated driver that streams the combined record to a binary file
    driver = native / "research_contact_diag.cpp"
    driver.write_text(
        """#include "research_loop.hpp"
#include <cstdlib>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 4) return 2;
  try {
    oraclarva::ResearchLoop loop(argv[1], false);
    const int n = std::stoi(argv[2]);
    std::ofstream out(argv[3], std::ios::binary);
    if (!out) throw std::runtime_error("cannot open diag output");
    for (int i = 0; i < n; ++i) {
      const auto row = loop.Step(.5, 0., 0.);
      const auto& md = loop.body().last_diag;
      const auto& ex = loop.last_extra;
      out.write(reinterpret_cast<const char*>(row.data()), sizeof(row));
      out.write(reinterpret_cast<const char*>(md.normal_nN.data()), sizeof(md.normal_nN));
      out.write(reinterpret_cast<const char*>(md.raw_normal_nN.data()), sizeof(md.raw_normal_nN));
      out.write(reinterpret_cast<const char*>(md.v_ax_mm_s.data()), sizeof(md.v_ax_mm_s));
      out.write(reinterpret_cast<const char*>(md.v_lat_mm_s.data()), sizeof(md.v_lat_mm_s));
      out.write(reinterpret_cast<const char*>(md.b_ax.data()), sizeof(md.b_ax));
      out.write(reinterpret_cast<const char*>(md.b_lat.data()), sizeof(md.b_lat));
      out.write(reinterpret_cast<const char*>(md.swing_factor.data()), sizeof(md.swing_factor));
      out.write(reinterpret_cast<const char*>(md.stick_sat_ax.data()), sizeof(md.stick_sat_ax));
      out.write(reinterpret_cast<const char*>(md.stick_sat_lat.data()), sizeof(md.stick_sat_lat));
      out.write(reinterpret_cast<const char*>(md.slip_fwd_mm_s.data()), sizeof(md.slip_fwd_mm_s));
      out.write(reinterpret_cast<const char*>(md.slip_lat_mm_s.data()), sizeof(md.slip_lat_mm_s));
      out.write(reinterpret_cast<const char*>(md.slip_rear_imp_frac.data()), sizeof(md.slip_rear_imp_frac));
      out.write(reinterpret_cast<const char*>(md.strain.data()), sizeof(md.strain));
      out.write(reinterpret_cast<const char*>(ex.cast_lr.data()), sizeof(ex.cast_lr));
      out.write(reinterpret_cast<const char*>(ex.relax_lr.data()), sizeof(ex.relax_lr));
      out.write(reinterpret_cast<const char*>(ex.hold_trace.data()), sizeof(ex.hold_trace));
      out.write(reinterpret_cast<const char*>(ex.axial_flags.data()), sizeof(ex.axial_flags));
    }
    return out.good() ? 0 : 1;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\\n';
    return 1;
  }
}
""",
        encoding="utf-8",
    )

    home = Path(mujoco.__file__).parent
    lib = next(iter(sorted([*home.glob("libmujoco.*dylib"), *home.glob("libmujoco.so*")])))
    if sys.platform == "darwin":
        target = tmp_dir / "mujoco.framework/Versions/A"
        target.mkdir(parents=True, exist_ok=True)
        link = target / lib.name
        if not link.exists():
            link.symlink_to(lib)
    exe = tmp_dir / "research_contact_diag"
    sources = [
        "lif_core",
        "mobile_brain",
        "mobile_plasticity",
        "mobile_cast",
        "mobile_muscles",
        "mobile_mujoco",
        "research_contact_diag",
    ]
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(home / "include"),
            *[str(native / f"{s}.cpp") for s in sources],
            str(lib),
            f"-Wl,-rpath,{home}",
            f"-Wl,-rpath,{tmp_dir}",
            "-o",
            str(exe),
        ],
        check=True,
    )
    return exe


def _cycle_contact_stats(rec: np.ndarray, a: int, b: int, casts: np.ndarray, spikes: dict) -> dict:
    """Compute exact per-ms contact, slip, bend, and A2 stats over [a, b)."""
    sl = slice(a, b)
    xyz = rec["trace"][sl, :39].reshape(-1, 13, 3)[:, :, :2] * 1e6
    # Pre-step pose: row a-1 if a > 0 else initial pose (0 -> straight)
    if a > 0:
        p_prev = rec["trace"][a - 1, :39].reshape(13, 3)[:, :2] * 1e6
    else:
        p_prev = xyz[0]
    poses = np.vstack([p_prev[None], xyz])
    axis = poses[:-1, 6] - poses[:-1, 12]
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    dpos = np.diff(poses, axis=0)
    center_step = (dpos.mean(1) * axis).sum(1)
    rear_step = (dpos[:, 6:].mean(1) * axis).sum(1)
    stride_um = float(np.linalg.norm(poses[-1].mean(0) - poses[0].mean(0)))

    # Anterior bend (nodes 0->3 vs 12->6)
    h = poses[:, 0] - poses[:, 3]
    r = poses[:, 6] - poses[:, 12]
    bend_deg = (np.degrees(np.arctan2(h[:, 1], h[:, 0]) - np.arctan2(r[:, 1], r[:, 0])) + 180.0) % 360.0 - 180.0

    # Node groups: anterior (0..3), mid (4..8), posterior (9..12)
    groups = {
        "head_0_3": slice(0, 4),
        "mid_4_8": slice(4, 9),
        "rear_9_12": slice(9, 13),
        "all_0_12": slice(0, 13),
    }
    retreat_mask = center_step < 0.0
    advance_mask = center_step >= 0.0

    def group_metrics(gslice: slice) -> dict:
        fn = rec["raw_normal_nN"][sl, gslice]
        fn_filt = rec["normal_nN"][sl, gslice]
        v_ax = rec["v_ax_mm_s"][sl, gslice] * 1000.0  # um/s, + = tailward
        v_lat = np.abs(rec["v_lat_mm_s"][sl, gslice]) * 1000.0
        sw = rec["swing_factor"][sl, gslice]
        sat_ax = rec["stick_sat_ax"][sl, gslice]
        sat_lat = rec["stick_sat_lat"][sl, gslice]
        slip_fwd = rec["slip_fwd_mm_s"][sl, gslice] * 1000.0
        slip_lat = np.abs(rec["slip_lat_mm_s"][sl, gslice]) * 1000.0
        rear_imp = rec["slip_rear_imp_frac"][sl, gslice]

        def wavg(arr, mask=None):
            w = fn if mask is None else fn[mask]
            val = arr if mask is None else arr[mask]
            s = float(w.sum())
            return float((w * val).sum() / s) if s > 0.0 else 0.0

        return {
            "mean_normal_uN": float(fn.mean() * 1e-3),
            "mean_filtered_normal_uN": float(fn_filt.mean() * 1e-3),
            "contact_gate_mean": float(np.minimum(1.0, fn_filt / 1000.0).mean()),
            "mean_swing_factor": float(sw.mean()),
            "swing_lt_0_5_frac": float((sw < 0.5).mean()),
            "stick_sat_ax_frac": float(sat_ax.mean()),
            "stick_sat_lat_frac": float(sat_lat.mean()),
            "mean_abs_v_ax_um_s": float(np.abs(v_ax).mean()),
            "mean_v_ax_um_s": float(v_ax.mean()),
            "mean_abs_v_lat_um_s": float(v_lat.mean()),
            "loaded_slip_fwd_um_s": wavg(slip_fwd),
            "loaded_slip_fwd_retreat_um_s": wavg(slip_fwd, retreat_mask) if retreat_mask.any() else 0.0,
            "loaded_slip_fwd_advance_um_s": wavg(slip_fwd, advance_mask) if advance_mask.any() else 0.0,
            "loaded_abs_slip_lat_um_s": wavg(slip_lat),
            "loaded_rearward_slip_frac": wavg(rear_imp),
        }

    # Segment A2 strain (segment index 5 in 0..11 corresponds to ax6: nodes 5-6)
    a2_strain = rec["strain"][sl, 5]
    # Segment A2 3D length from trace for exact consistency
    xyz3 = rec["trace"][sl, :39].reshape(-1, 13, 3) * 1e6
    a2_len = np.linalg.norm(xyz3[:, 6] - xyz3[:, 5], axis=1)
    a2_contraction = float(100.0 * (1.0 - a2_len.min() / a2_len.max()))

    t_list = [a] + [int(spikes[n][(spikes[n] > a) & (spikes[n] < b)].item()) for n in SEGS[2:]] + [b]
    dt = np.diff(t_list).tolist()
    is_normal = all(300 <= x <= 900 for x in dt[:4])
    has_cast = bool(np.any((casts >= a) & (casts < b)))
    # Check A2 window [t_A2, t_A1) for cast relaxation on A2 (relax_lr indices 2,3)
    t_a2 = t_list[3]
    t_a1 = t_list[4]
    a2_relax = rec["relax_lr"][t_a2:min(b, t_a2 + 1000), 2:4]
    # Check hold trace on A2 (hold_trace indices 8,9 -> T1=0,1; T2=2,3; T3=4,5; A1=6,7; A2=8,9)
    a2_hold = rec["hold_trace"][sl, 8:10]

    return {
        "start_ms": int(a),
        "end_ms": int(b),
        "duration_ms": int(b - a),
        "dt_ms": dt,
        "normal_intervals": is_normal,
        "has_cast": has_cast,
        "cast_count": int(((casts >= a) & (casts < b)).sum()),
        "stride_um": stride_um,
        "net_advance_um": float(center_step.sum()),
        "advance_pos_um": float(center_step.clip(min=0.0).sum()),
        "retreat_neg_um": float(center_step.clip(max=0.0).sum()),
        "rear_net_advance_um": float(rear_step.sum()),
        "retreat_ms": int(retreat_mask.sum()),
        "bend_start_deg": float(bend_deg[0]),
        "bend_end_deg": float(bend_deg[-1]),
        "bend_max_abs_deg": float(np.abs(bend_deg).max()),
        "a2_contraction_1ms_pct": a2_contraction,
        "a2_strain_min": float(a2_strain.min()),
        "a2_strain_max": float(a2_strain.max()),
        "a2_post_spike_max_relax_s_1": float(a2_relax.max()) if a2_relax.size else 0.0,
        "a2_hold_asym_mean": float(np.abs(a2_hold[:, 0] - a2_hold[:, 1]).mean()),
        "groups": {name: group_metrics(g) for name, g in groups.items()},
    }


def replay_seed(exe: Path, work_dir: Path, seed: int, steps: int) -> dict:
    bundle = ROOT / f"data/local/research98/seed{seed}"
    spec = verify(bundle)
    if spec["seed"] != seed:
        raise ValueError(f"Seed mismatch for {bundle}")
    bin_path = work_dir / f"seed{seed}_diag.bin"
    subprocess.run([str(exe), str(bundle), str(steps), str(bin_path)], check=True)
    rec = np.fromfile(bin_path, dtype=DIAG_DTYPE)
    if len(rec) != steps:
        raise ValueError(f"Expected {steps} records, got {len(rec)}")

    # Verify exact parity against archived crawl_v98/seed{seed}.npz
    with np.load(ARCHIVE / f"seed{seed}.npz") as ref:
        parity = compare_trace(rec["trace"], ref)
        if not parity["exact"]:
            raise RuntimeError(f"Parity mismatch for seed {seed}: {parity}")
        spikes = {n: ref[f"spikes_{n}"] for n in SEGS}
        casts = ref["casts"]

    cycles, bad = interval_audit(spikes)
    valid_cycles = [c for c in cycles if c[1] <= steps]
    cycle_rows = [_cycle_contact_stats(rec, a, b, casts, spikes) for a, b in valid_cycles]

    # Save 10 ms compact diagnostic array for downstream analysis & fast tests
    np.savez_compressed(
        OUT_DIR / f"seed{seed}_contact_10ms.npz",
        normal_nN=rec["normal_nN"][::10].astype(np.float32),
        raw_normal_nN=rec["raw_normal_nN"][::10].astype(np.float32),
        v_ax_mm_s=rec["v_ax_mm_s"][::10].astype(np.float32),
        v_lat_mm_s=rec["v_lat_mm_s"][::10].astype(np.float32),
        swing_factor=rec["swing_factor"][::10].astype(np.float32),
        stick_sat_ax=rec["stick_sat_ax"][::10].astype(np.float32),
        stick_sat_lat=rec["stick_sat_lat"][::10].astype(np.float32),
        slip_fwd_mm_s=rec["slip_fwd_mm_s"][::10].astype(np.float32),
        slip_lat_mm_s=rec["slip_lat_mm_s"][::10].astype(np.float32),
        strain=rec["strain"][::10].astype(np.float32),
        cast_lr=rec["cast_lr"].astype(np.uint8),
        relax_lr=rec["relax_lr"][::10].astype(np.float32),
        hold_trace=rec["hold_trace"][::10].astype(np.float32),
        axial_flags=rec["axial_flags"].astype(np.uint8),
    )
    bin_path.unlink(missing_ok=True)

    # Full-run per-node contact slip summary (120,000 ms)
    node_summary = []
    fn = rec["raw_normal_nN"]
    for i in range(13):
        w = fn[:, i]
        ws = float(w.sum())
        sf = rec["slip_fwd_mm_s"][:, i] * 1000.0
        sl_ = np.abs(rec["slip_lat_mm_s"][:, i]) * 1000.0
        node_summary.append({
            "node": i,
            "mean_normal_uN": float(w.mean() * 1e-3),
            "loaded_frac": float((w > 0).mean()),
            "swing_mean": float(rec["swing_factor"][:, i].mean()),
            "stick_sat_ax_frac": float(rec["stick_sat_ax"][:, i].mean()),
            "stick_sat_lat_frac": float(rec["stick_sat_lat"][:, i].mean()),
            "loaded_slip_fwd_um_s": float((w * sf).sum() / ws) if ws > 0 else 0.0,
            "loaded_abs_slip_lat_um_s": float((w * sl_).sum() / ws) if ws > 0 else 0.0,
            "loaded_rearward_frac": float((w * rec["slip_rear_imp_frac"][:, i]).sum() / ws) if ws > 0 else 0.0,
        })

    # Cast-window vs quiet-window slip (within 2000 ms after any cast spike)
    cast_idx = np.flatnonzero(rec["trace"][:, 45])
    t_all = np.arange(steps)
    post_cast = ((t_all[:, None] >= cast_idx) & (t_all[:, None] < cast_idx + 2000)).any(1) if len(cast_idx) else np.zeros(steps, dtype=bool)
    window_slip = {}
    for wname, mask in (("post_cast_2s", post_cast), ("quiet", ~post_cast)):
        sub_w = fn[mask]
        sub_sf = rec["slip_fwd_mm_s"][mask] * 1000.0
        sub_ri = rec["slip_rear_imp_frac"][mask]
        sub_sw = rec["swing_factor"][mask]
        sub_sat = rec["stick_sat_ax"][mask]
        entry = {}
        for gname, gs in (("head_0_3", slice(0, 4)), ("mid_4_8", slice(4, 9)), ("rear_9_12", slice(9, 13))):
            wg = sub_w[:, gs]
            s = float(wg.sum())
            entry[gname] = {
                "ms": int(mask.sum()),
                "mean_normal_uN": float(wg.mean() * 1e-3) if mask.any() else 0.0,
                "swing_mean": float(sub_sw[:, gs].mean()) if mask.any() else 0.0,
                "stick_sat_ax_frac": float(sub_sat[:, gs].mean()) if mask.any() else 0.0,
                "loaded_slip_fwd_um_s": float((wg * sub_sf[:, gs]).sum() / s) if s > 0 else 0.0,
                "loaded_rearward_frac": float((wg * sub_ri[:, gs]).sum() / s) if s > 0 else 0.0,
            }
        window_slip[wname] = entry

    return {
        "seed": seed,
        "steps": steps,
        "exact_parity": True,
        "rejected_reasons": bad,
        "n_valid_cycles": len(cycle_rows),
        "cast_count": int(len(cast_idx)),
        "sez_dn1_spikes": int(rec["axial_flags"][:, 18].sum()),
        "node_summary": node_summary,
        "window_slip": window_slip,
        "cycles": cycle_rows,
    }


def summarize_all(seed_reports: list[dict]) -> dict:
    # Aggregate normal-interval cast vs straight cycles across all 6 seeds
    cast_diffs = []
    for r in seed_reports:
        norm_cast = [c for c in r["cycles"] if c["normal_intervals"] and c["has_cast"]]
        norm_straight = [c for c in r["cycles"] if c["normal_intervals"] and not c["has_cast"]]
        if norm_cast and norm_straight:
            cast_diffs.append({
                "seed": r["seed"],
                "n_cast": len(norm_cast),
                "n_straight": len(norm_straight),
                "net_advance_diff_um": float(np.mean([c["net_advance_um"] for c in norm_cast]) - np.mean([c["net_advance_um"] for c in norm_straight])),
                "retreat_diff_um": float(np.mean([c["retreat_neg_um"] for c in norm_cast]) - np.mean([c["retreat_neg_um"] for c in norm_straight])),
                "head_slip_fwd_diff_um_s": float(np.mean([c["groups"]["head_0_3"]["loaded_slip_fwd_um_s"] for c in norm_cast]) - np.mean([c["groups"]["head_0_3"]["loaded_slip_fwd_um_s"] for c in norm_straight])),
                "head_rearward_frac_diff": float(np.mean([c["groups"]["head_0_3"]["loaded_rearward_slip_frac"] for c in norm_cast]) - np.mean([c["groups"]["head_0_3"]["loaded_rearward_slip_frac"] for c in norm_straight])),
                "head_stick_sat_ax_diff": float(np.mean([c["groups"]["head_0_3"]["stick_sat_ax_frac"] for c in norm_cast]) - np.mean([c["groups"]["head_0_3"]["stick_sat_ax_frac"] for c in norm_straight])),
            })
    return {
        "seeds": seed_reports,
        "cast_vs_straight_by_seed": cast_diffs,
        "cast_vs_straight_mean": {
            k: float(np.mean([d[k] for d in cast_diffs]))
            for k in ("net_advance_diff_um", "retreat_diff_um", "head_slip_fwd_diff_um_s", "head_rearward_frac_diff", "head_stick_sat_ax_diff")
        } if cast_diffs else {},
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(6)), choices=range(6))
    parser.add_argument("--steps", type=int, default=120000)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args(argv)

    workers = min(2, max(1, args.workers))
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        exe = build_instrumented_host(tmp_path)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            reports = list(pool.map(lambda s: replay_seed(exe, tmp_path, s, args.steps), args.seeds))

    summary = summarize_all(reports)
    out_json = OUT_DIR / "contact_slip_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "saved": str(out_json),
        "seeds": [r["seed"] for r in reports],
        "cast_vs_straight_mean": summary["cast_vs_straight_mean"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
    raise SystemExit(main())
