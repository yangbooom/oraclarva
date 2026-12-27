#!/usr/bin/env python3
"""Diagnose chemotaxis L1 turn-transfer failure and touch_v5 resumption failure.

Analyzes stored archives (``track_b98/``, ``crawl_v98/``, ``hold_transfer_cut98/``,
``touch98.jsonl``, ``touch_projection0.jsonl``) and runs targeted, <=2-worker
instrumented Step 98 native replays (without modifying ``native/`` or
``src/oraclarva/``) for:
1. ``touch_v5`` seeds 0..5 (40 s): backward wave A18b, Pair1 gate, SEZ-DN1,
   A2 adaptation lock, cast interference, and pad-floor slip during [12, 37] s.
2. Targeted chemotaxis 120 s runs (e.g. s=0 b=180, s=2 b=90, s=3 b=180, s=5 b=180):
   TurnHoldCircuit propagation, cast L/R reset/co-firing, PDM tonic subtraction,
   and head-sweep follow vs unwind mechanics.

Saves diagnostic artifacts under ``data/local/research98/turn_touch_diag/``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from math import atan2, cos, degrees, radians, sin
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

from audit_turn_transfer import events as att_events, summary as att_summary  # noqa: E402
from check_native_touch import measure as measure_touch, protocol_fields  # noqa: E402
from export_research_bundle import verify  # noqa: E402
from oraclarva.brain_body import BrainContext  # noqa: E402
from oraclarva.research_baseline import baseline  # noqa: E402
from run_brain_cast import body_bend_deg, head_sweeps  # noqa: E402
from run_brain_chemotaxis import START_HEADING_DEG, segment as chemo_segment, wrap_deg  # noqa: E402
from run_brain_odor_navigation import make_larva  # noqa: E402

ARCHIVE = ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1"
OUT_DIR = ROOT / "data/local/research98/turn_touch_diag"

TOUCH_DIAG_DTYPE = np.dtype([
    ("trace", "<f8", (46,)),
    ("normal_nN", "<f8", (13,)),
    ("raw_normal_nN", "<f8", (13,)),
    ("swing_factor", "<f8", (13,)),
    ("slip_fwd_mm_s", "<f8", (13,)),
    ("slip_lat_mm_s", "<f8", (13,)),
    ("strain", "<f8", (12,)),
    ("cast_lr", "<f8", (2,)),
    ("relax_lr", "<f8", (12,)),
    ("hold_trace", "<f8", (18,)),
    ("bwd_a18b", "<f8", (6,)),      # A18b:A1..A6 (25..30)
    ("axial_misc", "<f8", (6,)),    # MDN(2), Pair1(3), SEZ-DN1(43), rec_A1(10), rec_A6(11), short_A2(5)
    ("gates", "<f8", (2,)),         # pair1_gate, sez_tonic
])

CHEMO_DIAG_DTYPE = np.dtype([
    ("trace", "<f8", (46,)),
    ("normal_nN", "<f8", (13,)),
    ("swing_factor", "<f8", (13,)),
    ("slip_fwd_mm_s", "<f8", (13,)),
    ("slip_lat_mm_s", "<f8", (13,)),
    ("strain", "<f8", (12,)),
    ("cast_lr", "<f8", (2,)),
    ("hold_trace", "<f8", (18,)),
    ("hold_and", "<f8", (16,)),     # hold_ spikes 29..44
    ("cast_state", "<f8", (4,)),    # cast_gate, pdm_count, brain_left, brain_right
])


def _sub(path: Path, old: str, new: str) -> None:
    text = path.read_text(encoding="utf-8")
    if old not in text:
        raise ValueError(f"Could not find patch anchor in {path.name}: {old!r}")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")


def build_instrumented_binaries(tmp_dir: Path) -> tuple[Path, Path]:
    import mujoco  # noqa: PLC0415

    native = tmp_dir / "native"
    native.mkdir(parents=True, exist_ok=True)
    for src in (ROOT / "native").iterdir():
        if src.suffix in (".h", ".hpp", ".inc", ".cpp"):
            shutil.copyfile(src, native / src.name)

    # Patch mobile_mujoco.hpp & .cpp for contact/slip diagnostics
    _sub(
        native / "mobile_mujoco.hpp",
        "  const State& normal() const { return normal_; }",
        """  const State& normal() const { return normal_; }
  struct MsDiag {
    std::array<double, 13> normal_nN{};
    std::array<double, 13> raw_normal_nN{};
    std::array<double, 13> swing_factor{};
    std::array<double, 13> slip_fwd_mm_s{};
    std::array<double, 13> slip_lat_mm_s{};
    std::array<double, 12> strain{};
  };
  MsDiag last_diag{};""",
    )
    _sub(
        native / "mobile_mujoco.cpp",
        "    double contact = gate_ > 0 ? std::min(1., normal_[i]/gate_) : 1.;\n"
        "    contact *= 1. - (1.-swing_) * fraction;",
        """    const double sw = 1. - (1.-swing_) * fraction;
    double contact = gate_ > 0 ? std::min(1., normal_[i]/gate_) : 1.;
    contact *= sw;
    last_diag.normal_nN[i] += normal_[i];
    last_diag.swing_factor[i] += sw;""",
    )
    _sub(
        native / "mobile_mujoco.cpp",
        "void MobileMujoco::AdvanceMillisecond() {\n  for (int step = 0; step < 10; ++step) {",
        """void MobileMujoco::AdvanceMillisecond() {
  last_diag = {};
  std::array<double, 13> slip_w_sum{};
  for (int step = 0; step < 10; ++step) {""",
    )
    _sub(
        native / "mobile_mujoco.cpp",
        "    UpdateNormals();",
        """    for (int c = 0; c < data_->ncon; ++c) {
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
      slip_w_sum[i] += fn;
    }
    UpdateNormals();""",
    )
    _sub(
        native / "mobile_mujoco.cpp",
        "    contacts_ += data_->ncon;\n    constraints_ += data_->nefc;\n#endif\n  }\n}",
        """    contacts_ += data_->ncon;
    constraints_ += data_->nefc;
#endif
  }
  for (int i = 0; i < kNodes; ++i) {
    last_diag.normal_nN[i] *= 0.1;
    last_diag.raw_normal_nN[i] *= 0.1;
    last_diag.swing_factor[i] *= 0.1;
    if (slip_w_sum[i] > 0.) {
      last_diag.slip_fwd_mm_s[i] /= slip_w_sum[i];
      last_diag.slip_lat_mm_s[i] /= slip_w_sum[i];
    }
  }
  for (int i = 1; i < kNodes; ++i) {
    last_diag.strain[i - 1] = -data_->qpos[qpos_[i]] / rest_length_[i];
  }
}""",
    )

    # Patch mobile_axial.hpp to expose pair1_gate and tonic_
    _sub(
        native / "mobile_axial.hpp",
        "  const SparseLIFNetwork& network() const { return network_; }",
        """  const SparseLIFNetwork& network() const { return network_; }
  double pair_gate() const { return pair_gate_; }
  double sez_tonic() const { return tonic_; }""",
    )

    # Patch mobile_cast.hpp & .cpp to record last_hold_and_spikes
    _sub(
        native / "mobile_cast.hpp",
        "  const auto& trace() const { return trace_; }",
        """  const auto& trace() const { return trace_; }
  std::array<double, 16> last_hold_and{};""",
    )
    _sub(
        native / "mobile_cast.cpp",
        "  for (auto id : spikes) {",
        """  last_hold_and.fill(0.);
  for (auto id : spikes) {
    if (id >= 29 && id < 45) last_hold_and[id - 29] = 1.;""",
    )

    # Patch research_loop.hpp to expose extra diagnostics
    _sub(
        native / "research_loop.hpp",
        "  const MobileMujoco& body() const { return body_; }",
        """  const MobileMujoco& body() const { return body_; }
  struct TurnTouchDiag {
    std::array<double, 2> cast_lr{};
    std::array<double, 12> relax_lr{};
    std::array<double, 18> hold_trace{};
    std::array<double, 16> hold_and{};
    std::array<double, 6> bwd_a18b{};
    std::array<double, 6> axial_misc{};
    std::array<double, 2> gates{};
    std::array<double, 4> cast_state{};
  };
  TurnTouchDiag tt_diag{};""",
    )
    _sub(
        native / "research_loop.hpp",
        "    row[45] = frame.cast[0] || frame.cast[1];",
        """    row[45] = frame.cast[0] || frame.cast[1];
    tt_diag = {};
    tt_diag.cast_lr = {frame.cast[0] ? 1.0 : 0.0, frame.cast[1] ? 1.0 : 0.0};
    for (int s = 0; s < 6; ++s) {
      tt_diag.relax_lr[2 * s] = frame.relaxation[s][0];
      tt_diag.relax_lr[2 * s + 1] = frame.relaxation[s][1];
    }
    const auto& ht = cast_.trace();
    std::copy(ht.begin(), ht.end(), tt_diag.hold_trace.begin());
    tt_diag.hold_and = cast_.last_hold_and;
    for (auto id : spikes) {
      if (id >= 25 && id <= 30) tt_diag.bwd_a18b[id - 25] = 1.0;
      else if (id == 2) tt_diag.axial_misc[0] = 1.0;
      else if (id == 3) tt_diag.axial_misc[1] = 1.0;
      else if (id == 43) tt_diag.axial_misc[2] = 1.0;
      else if (id == 10) tt_diag.axial_misc[3] = 1.0;
      else if (id == 11) tt_diag.axial_misc[4] = 1.0;
      else if (id == 5) tt_diag.axial_misc[5] = 1.0;
    }
    tt_diag.gates = {axial_.pair_gate(), axial_.sez_tonic()};
    tt_diag.cast_state = {cast_.gate(), static_cast<double>(counts[4]), static_cast<double>(counts[0]), static_cast<double>(counts[1])};""",
    )

    (native / "research_touch_diag.cpp").write_text(
        """#include "mobile_touch.hpp"
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  try {
    oraclarva::ResearchLoop loop(argv[1]);
    const oraclarva::MobileTouch touch(std::cin);
    std::ofstream out(argv[2], std::ios::binary);
    if (!out) throw std::runtime_error("cannot open touch diag out");
    for (int i = 0; i < 40000; ++i) {
      const auto row = loop.Step(0., 0., 0., touch.At(i));
      const auto& md = loop.body().last_diag;
      const auto& tt = loop.tt_diag;
      out.write(reinterpret_cast<const char*>(row.data()), sizeof(row));
      out.write(reinterpret_cast<const char*>(md.normal_nN.data()), sizeof(md.normal_nN));
      out.write(reinterpret_cast<const char*>(md.raw_normal_nN.data()), sizeof(md.raw_normal_nN));
      out.write(reinterpret_cast<const char*>(md.swing_factor.data()), sizeof(md.swing_factor));
      out.write(reinterpret_cast<const char*>(md.slip_fwd_mm_s.data()), sizeof(md.slip_fwd_mm_s));
      out.write(reinterpret_cast<const char*>(md.slip_lat_mm_s.data()), sizeof(md.slip_lat_mm_s));
      out.write(reinterpret_cast<const char*>(md.strain.data()), sizeof(md.strain));
      out.write(reinterpret_cast<const char*>(tt.cast_lr.data()), sizeof(tt.cast_lr));
      out.write(reinterpret_cast<const char*>(tt.relax_lr.data()), sizeof(tt.relax_lr));
      out.write(reinterpret_cast<const char*>(tt.hold_trace.data()), sizeof(tt.hold_trace));
      out.write(reinterpret_cast<const char*>(tt.bwd_a18b.data()), sizeof(tt.bwd_a18b));
      out.write(reinterpret_cast<const char*>(tt.axial_misc.data()), sizeof(tt.axial_misc));
      out.write(reinterpret_cast<const char*>(tt.gates.data()), sizeof(tt.gates));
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

    (native / "research_chemo_diag.cpp").write_text(
        """#include "research_loop.hpp"
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
  if (argc != 6) return 2;
  try {
    oraclarva::ResearchLoop loop(argv[1], false);
    const int n = std::stoi(argv[2]);
    const double gx = std::stod(argv[3]);
    const double gy = std::stod(argv[4]);
    std::ofstream out(argv[5], std::ios::binary);
    if (!out) throw std::runtime_error("cannot open chemo diag out");
    for (int i = 0; i < n; ++i) {
      const auto row = loop.Step(0.5, gx, gy);
      const auto& md = loop.body().last_diag;
      const auto& tt = loop.tt_diag;
      out.write(reinterpret_cast<const char*>(row.data()), sizeof(row));
      out.write(reinterpret_cast<const char*>(md.normal_nN.data()), sizeof(md.normal_nN));
      out.write(reinterpret_cast<const char*>(md.swing_factor.data()), sizeof(md.swing_factor));
      out.write(reinterpret_cast<const char*>(md.slip_fwd_mm_s.data()), sizeof(md.slip_fwd_mm_s));
      out.write(reinterpret_cast<const char*>(md.slip_lat_mm_s.data()), sizeof(md.slip_lat_mm_s));
      out.write(reinterpret_cast<const char*>(md.strain.data()), sizeof(md.strain));
      out.write(reinterpret_cast<const char*>(tt.cast_lr.data()), sizeof(tt.cast_lr));
      out.write(reinterpret_cast<const char*>(tt.hold_trace.data()), sizeof(tt.hold_trace));
      out.write(reinterpret_cast<const char*>(tt.hold_and.data()), sizeof(tt.hold_and));
      out.write(reinterpret_cast<const char*>(tt.cast_state.data()), sizeof(tt.cast_state));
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

    common = ["lif_core", "mobile_brain", "mobile_plasticity", "mobile_cast", "mobile_muscles", "mobile_mujoco"]
    touch_exe = tmp_dir / "research_touch_diag"
    chemo_exe = tmp_dir / "research_chemo_diag"
    for exe, driver in ((touch_exe, "research_touch_diag"), (chemo_exe, "research_chemo_diag")):
        subprocess.run(
            [
                "c++", "-std=c++17", "-O3", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                "-I", str(home / "include"),
                *[str(native / f"{s}.cpp") for s in (*common, driver)],
                str(lib), f"-Wl,-rpath,{home}", f"-Wl,-rpath,{tmp_dir}", "-o", str(exe),
            ],
            check=True,
        )
    return touch_exe, chemo_exe


def analyze_archived_turn_transfer() -> dict:
    """Summarize stored crawl_v98, hold_transfer_cut98, and track_b98 chemotaxis."""
    from analyze_cast_transfer import measure as measure_transfer  # noqa: E402

    # 1. Crawl_v98 25 isolated cast windows (0/25 reach 30 deg rear rotation in 10s)
    transfer_rows = []
    for seed in range(6):
        with np.load(ARCHIVE / f"crawl_v98/seed{seed}.npz") as z:
            for ev in measure_transfer(z["nodes_um"], z["casts"], z["spikes_A5"]):
                transfer_rows.append({"seed": seed, **ev})
    rear5 = [float(r["rear5"]) for r in transfer_rows]
    rear10 = [float(r["rear10"]) for r in transfer_rows]

    # 2. Crawl_v98 48 head sweeps > 40 deg (37/43 snap back)
    sweep_events = []
    for seed in range(6):
        ev, _, _ = att_events(seed)
        sweep_events.extend(ev)
    sweep_sum = att_summary(sweep_events)
    sweep_summary_clean = {
        "n_total": int(sweep_sum["n"]),
        "n_complete": int(sweep_sum["complete"]),
        "front_return_dominant": int(sweep_sum["front_return_dominant"]),
        "no_a4_during_closure": int(sweep_sum["no_a4"]),
        "medians": {k: float(v) for k, v in sweep_sum["medians"].items()},
    }

    # 3. hold_transfer_cut98 summary
    cut_report = json.loads((ARCHIVE / "hold_transfer_cut98/report.json").read_text())

    # 4. track_b98 chemotaxis 24 runs + 8 gate_off runs
    manifest = json.loads((ARCHIVE / "track_b98/manifest.json").read_text())
    chemo_rows = []
    gate_off_rows = []
    for i, (kind, _) in enumerate(manifest["jobs"]):
        row = json.loads((ARCHIVE / f"track_b98/{i}.json").read_text())
        if kind == "chemo":
            chemo_rows.append(row)
        elif kind == "gate_off":
            gate_off_rows.append(row)

    by_bearing = {}
    for b in (0, 90, 180, 270):
        sub = [r for r in chemo_rows if int(r["start_bearing_deg"]) == b]
        s03 = [r for r in sub if r["seed"] < 4]
        by_bearing[str(b)] = {
            "seeds_0_3": {
                "n": len(s03),
                "late_lt_45_count": int(sum(r["late_abs_bearing_deg"] < 45.0 for r in s03)),
                "ni_1s_mean": float(np.mean([r["navigation_index_1s"] for r in s03])),
            },
            "seeds_0_5": {
                "n": len(sub),
                "late_lt_45_count": int(sum(r["late_abs_bearing_deg"] < 45.0 for r in sub)),
                "ni_1s_mean": float(np.mean([r["navigation_index_1s"] for r in sub])),
                "total_casts_mean": float(np.mean([r["cast_spikes"]["left"] + r["cast_spikes"]["right"] for r in sub])),
                "total_sweeps_mean": float(np.mean([len(r["head_sweep_peaks_deg"]) for r in sub])),
                "abs_heading_change_per_sweep_deg": [
                    round(abs(r["net_heading_change_deg"]) / max(1, len(r["head_sweep_peaks_deg"])), 2)
                    for r in sorted(sub, key=lambda x: x["seed"])
                ],
                "trials": [
                    {
                        "seed": r["seed"],
                        "ni_1s": r["navigation_index_1s"],
                        "late_abs_bearing_deg": r["late_abs_bearing_deg"],
                        "net_heading_change_deg": r["net_heading_change_deg"],
                        "casts": r["cast_spikes"],
                        "n_sweeps": len(r["head_sweep_peaks_deg"]),
                        "n_turns": len(r["turns"]),
                        "first_turn_s": r["turns"][0]["start_s"] if r["turns"] else None,
                    }
                    for r in sorted(sub, key=lambda x: x["seed"])
                ],
            },
        }

    angled_03 = [r for r in chemo_rows if r["seed"] < 4 and r["start_bearing_deg"] != 0]
    return {
        "crawl_25_windows": {
            "n": len(transfer_rows),
            "rear_30deg_in_10s": int(sum(x >= 30.0 for x in rear10)),
            "rear5_median_deg": float(np.median(rear5)),
            "rear10_median_deg": float(np.median(rear10)),
            "peak_median_deg": float(np.median([r["peak"] for r in transfer_rows])),
        },
        "crawl_48_sweeps": sweep_summary_clean,
        "hold_transfer_cut98": {
            "medians_deg": cut_report["medians"],
            "mean_deg": cut_report["mean"],
            "positive_seeds": cut_report["positive"],
        },
        "chemo_l1_summary": {
            "seeds_0_3_h1_ni_1s": float(np.mean([r["navigation_index_1s"] for r in chemo_rows if r["seed"] < 4])),
            "seeds_0_3_l1_lt45": int(sum(r["late_abs_bearing_deg"] < 45.0 for r in angled_03)),
            "seeds_0_3_l1_total": len(angled_03),
            "gate_off_max_sweeps": int(max(len(r["head_sweep_peaks_deg"]) for r in gate_off_rows)),
            "gate_off_max_abs_net_heading": float(max(abs(r["net_heading_change_deg"]) for r in gate_off_rows)),
            "by_bearing": by_bearing,
        },
    }


def analyze_touch_replay(exe: Path, work_dir: Path, seeds: list[int]) -> tuple[dict, dict]:
    ref = baseline()
    p = ref["parameters"]
    ctx = BrainContext.load(ref["fit"], p["bg_hz"], p["bg_mv"], {"PDM-DN": p["pdm_input_gain"]})
    jobs = json.loads((ARCHIVE / "track_b98/manifest.json").read_text())["jobs"]
    touch98_rows = {
        json.loads(line)["seed"]: json.loads(line)
        for line in (ROOT / "data/local/research98/touch98.jsonl").read_text().splitlines()
    }

    def run_seed(seed: int):
        folder = ROOT / f"data/local/research98/seed{seed}"
        verify(folder)
        i, job = next((idx, j) for idx, (kind, j) in enumerate(jobs) if kind == "touch" and j[:2] == [seed, "head_touch"])
        original = json.loads((ARCHIVE / f"track_b98/{i}.json").read_text())
        protocol = make_larva(dict(p, seed=seed))[0].protocol
        fields = protocol_fields(job, protocol, ctx)
        bin_path = work_dir / f"touch_seed{seed}.bin"
        subprocess.run([str(exe), str(folder), str(bin_path)], input=" ".join(map(str, fields)).encode(), check=True)
        rec = np.fromfile(bin_path, dtype=TOUCH_DIAG_DTYPE)
        if len(rec) != 40000:
            raise ValueError(f"Expected 40000 ms for touch seed {seed}, got {len(rec)}")
        bin_path.unlink(missing_ok=True)

        measured = measure_touch(rec["trace"])
        t98 = touch98_rows[seed]
        if round(measured["backup_um"], 2) != round(t98["backup_um"], 2) or round(measured["resume_um"], 2) != round(t98["resume_um"], 2):
            raise RuntimeError(f"Touch parity mismatch seed {seed}: {measured} vs {t98}")
        if round(measured["backup_um"], 1) != original["displacement_0_5s_um"] or round(measured["resume_um"], 1) != original["displacement_5_15s_um"]:
            raise RuntimeError(f"Touch JSON parity mismatch seed {seed}")

        xy = rec["trace"][:, :39].reshape(-1, 13, 3)[:, :, :2] * 1e6
        # Fixed touch axis at 12000 ms (index 11999)
        fwd_fixed = xy[11999, 0] - xy[11999, 6]
        fwd_fixed /= np.linalg.norm(fwd_fixed)
        # Instantaneous rear axis (12 -> 6) and anatomical forward (6 -> 0)
        rear_ax = xy[:-1, 6] - xy[:-1, 12]
        rear_ax /= np.linalg.norm(rear_ax, axis=1)[:, None]
        dcenter = np.diff(xy.mean(1), axis=0)
        step_fixed = dcenter @ fwd_fixed
        step_rear = (dcenter * rear_ax).sum(1)
        # Head bend over time
        hvec = xy[:, 0] - xy[:, 3]
        rvec = xy[:, 6] - xy[:, 12]
        bend = (np.degrees(np.arctan2(hvec[:, 1], hvec[:, 0]) - np.arctan2(rvec[:, 1], rvec[:, 0])) + 180.0) % 360.0 - 180.0
        head_ang = np.degrees(np.unwrap(np.arctan2(hvec[:, 1], hvec[:, 0])))
        rear_ang = np.degrees(np.unwrap(np.arctan2(rvec[:, 1], rvec[:, 0])))

        # Backward wave spikes (A18b:A1..A6) in [12000, 22000)
        bwd = {f"A{k+1}": (np.flatnonzero(rec["bwd_a18b"][:, k]) * 0.001).tolist() for k in range(6)}
        # Segment shortening during [12000, 22000) and [22000, 37000)
        xyz3 = rec["trace"][:, :39].reshape(-1, 13, 3) * 1e6
        seg_len = np.linalg.norm(np.diff(xyz3, axis=1), axis=2)  # 12 segments: A6=9, A1=4
        # Analyze [12000, 22000) backup window and [22000, 37000) resume window
        w_bk = slice(11999, 21999)
        w_rs = slice(21999, 36999)
        casts = np.flatnonzero(rec["trace"][:, 45])
        a2_spikes = np.flatnonzero(rec["trace"][:, 40])
        a5_spikes = np.flatnonzero(rec["trace"][:, 43])
        a1_spikes = np.flatnonzero(rec["trace"][:, 39])
        short_a2_spikes = np.flatnonzero(rec["axial_misc"][:, 5])
        rec_a6_spikes = np.flatnonzero(rec["axial_misc"][:, 4])
        rec_a1_spikes = np.flatnonzero(rec["axial_misc"][:, 3])
        mdn_spikes = np.flatnonzero(rec["axial_misc"][:, 0])
        pair1_spikes = np.flatnonzero(rec["axial_misc"][:, 1])
        sez_spikes = np.flatnonzero(rec["axial_misc"][:, 2])

        # First-wave vs rest breakdown inside [22000, 37000)
        sub_rs_rear_pos = float(step_rear[w_rs].clip(min=0.0).sum())
        sub_rs_rear_neg = float(step_rear[w_rs].clip(max=0.0).sum())
        sub_rs_fixed_pos = float(step_fixed[w_rs].clip(min=0.0).sum())
        sub_rs_fixed_neg = float(step_fixed[w_rs].clip(max=0.0).sum())

        # State at touch onset t=12000 ms
        a5_before = a5_spikes[a5_spikes < 12000]
        a1_before = a1_spikes[a1_spikes < 12000]
        last_a5 = int(a5_before[-1]) if len(a5_before) else None
        last_a1 = int(a1_before[-1]) if len(a1_before) else None

        # Contact slip in [12, 22) and [22, 37)
        def slip_stats(sl):
            fn = rec["raw_normal_nN"][sl]
            sf = rec["slip_fwd_mm_s"][sl] * 1000.0
            sw = rec["swing_factor"][sl]
            out = {}
            for name, gs in (("head_0_3", slice(0, 4)), ("mid_4_8", slice(4, 9)), ("rear_9_12", slice(9, 13))):
                w = fn[:, gs]
                ws = float(w.sum())
                out[name] = {
                    "mean_normal_uN": float(w.mean() * 1e-3),
                    "swing_mean": float(sw[:, gs].mean()),
                    "loaded_slip_fwd_um_s": float((w * sf[:, gs]).sum() / ws) if ws > 0 else 0.0,
                }
            return out

        summary_row = {
            "seed": seed,
            "backup_um": float(measured["backup_um"]),
            "resume_um": float(measured["resume_um"]),
            "recovery_projection_um": float(measured["recovery_projection_um"]),
            "resume_fixed_pos_um": sub_rs_fixed_pos,
            "resume_fixed_neg_um": sub_rs_fixed_neg,
            "resume_rear_pos_um": sub_rs_rear_pos,
            "resume_rear_neg_um": sub_rs_rear_neg,
            "rear_heading_change_0_12_deg": float(rear_ang[11999] - rear_ang[0]),
            "rear_heading_change_12_22_deg": float(rear_ang[21999] - rear_ang[11999]),
            "rear_heading_change_22_37_deg": float(rear_ang[36999] - rear_ang[21999]),
            "bend_at_12s_deg": float(bend[11999]),
            "bend_at_22s_deg": float(bend[21999]),
            "bend_max_abs_22_37_deg": float(np.abs(bend[21999:37000]).max()),
            "casts_12_22": casts[(casts >= 12000) & (casts < 22000)].tolist(),
            "casts_22_37": casts[(casts >= 22000) & (casts < 37000)].tolist(),
            "last_a5_before_12s_ms": last_a5,
            "last_a1_before_12s_ms": last_a1,
            "mdn_spikes_ms": mdn_spikes.tolist(),
            "pair1_spikes_ms": pair1_spikes.tolist(),
            "rec_a6_spikes_ms": rec_a6_spikes.tolist(),
            "rec_a1_spikes_ms": rec_a1_spikes.tolist(),
            "short_a2_spikes_ms": short_a2_spikes.tolist(),
            "a2_spikes_ms": a2_spikes.tolist(),
            "a18b_first_after_12s_s": {k: [t for t in v if t >= 12.0][:3] for k, v in bwd.items()},
            "cycles_22_37": measured["cycles"],
            "pair1_gate_at_22s": float(rec["gates"][21999, 0]),
            "pair1_gate_at_25s": float(rec["gates"][24999, 0]),
            "sez_spikes_22_37": int(((sez_spikes >= 22000) & (sez_spikes < 37000)).sum()),
            "slip_12_22": slip_stats(slice(12000, 22000)),
            "slip_22_37": slip_stats(slice(22000, 37000)),
        }
        compact = {
            f"seed{seed}_xy_10ms": (xy[::10]).astype(np.float32),
            f"seed{seed}_gates_10ms": rec["gates"][::10].astype(np.float32),
            f"seed{seed}_hold_10ms": rec["hold_trace"][::10].astype(np.float32),
            f"seed{seed}_relax_10ms": rec["relax_lr"][::10].astype(np.float32),
            f"seed{seed}_casts_ms": casts.astype(np.int32),
        }
        return summary_row, compact

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run_seed, seeds))

    rows = [r for r, _ in results]
    npz_data = {}
    for _, c in results:
        npz_data.update(c)
    return {"seeds": rows}, npz_data


def analyze_chemo_replay(exe: Path, work_dir: Path, cases: list[tuple[int, float]]) -> tuple[dict, dict]:
    manifest = json.loads((ARCHIVE / "track_b98/manifest.json").read_text())
    chemo_ref = {}
    for i, (kind, _) in enumerate(manifest["jobs"]):
        if kind == "chemo":
            r = json.loads((ARCHIVE / f"track_b98/{i}.json").read_text())
            chemo_ref[(r["seed"], float(r["start_bearing_deg"]))] = r

    def run_case(pair: tuple[int, float]):
        seed, bearing0 = pair
        folder = ROOT / f"data/local/research98/seed{seed}"
        verify(folder)
        gradient_deg = float(wrap_deg(START_HEADING_DEG - float(bearing0)))
        g = 100.0
        gx = g * cos(radians(gradient_deg))
        gy = g * sin(radians(gradient_deg))
        bin_path = work_dir / f"chemo_s{seed}_b{int(bearing0)}.bin"
        subprocess.run([str(exe), str(folder), "120000", f"{gx:.17g}", f"{gy:.17g}", str(bin_path)], check=True)
        rec = np.fromfile(bin_path, dtype=CHEMO_DIAG_DTYPE)
        if len(rec) != 120000:
            raise ValueError(f"Expected 120000 rows, got {len(rec)}")
        bin_path.unlink(missing_ok=True)

        # Compare at 50 ms sampling against track_b98 chemo reference
        idx50 = np.arange(0, 120000, 50)
        times50 = idx50 * 0.001 + 0.001
        xy50 = rec["trace"][idx50, :39].reshape(-1, 13, 3)[:, :, :2] * 1e6
        heading50 = np.array([degrees(atan2(*(n[6] - n[-1])[::-1])) for n in xy50])
        bend50 = [body_bend_deg(n) for n in xy50]
        seg = chemo_segment(times50, bend50, heading50, gradient_deg, turn_gap_s=2.0)
        late_abs_b = float(np.median(np.abs(wrap_deg(heading50[times50 >= times50[-1] - 30.0] - gradient_deg))))
        centers50 = np.array([n.mean(axis=0) for n in xy50])
        up = np.array([cos(radians(gradient_deg)), sin(radians(gradient_deg))])
        up_disp = float((centers50[-1] - centers50[0]) @ up)
        path_1s = float(np.linalg.norm(np.diff(centers50[::20], axis=0), axis=1).sum())
        ni_1s = round(up_disp / path_1s, 3)

        ref = chemo_ref[(seed, float(bearing0))]
        casts_l = int(rec["cast_lr"][:, 0].sum())
        casts_r = int(rec["cast_lr"][:, 1].sum())
        a1_waves = int(rec["trace"][:, 39].sum())

        # Analyze cast gate - tonic suppression fraction and hold resets
        cast_gate = rec["cast_state"][:, 0]
        # Recompute cast_tonic in Python from pdm_count (tau_tonic=2.0, gate_tau=0.5, frac=2.0)
        pdm_cnt = rec["cast_state"][:, 1]
        tonic = np.zeros(len(pdm_cnt))
        decay_t = float(np.exp(-0.001 / 2.0))
        cur = 0.0
        for k in range(len(pdm_cnt)):
            cur = cur * decay_t + pdm_cnt[k]
            tonic[k] = cur
        net_gate_drive = cast_gate - 2.0 * tonic * (0.5 / 2.0)

        # Analyze head sweeps at 10 ms resolution for unwind vs follow and hold_and shift events
        xy10 = rec["trace"][::10, :39].reshape(-1, 13, 3)[:, :, :2] * 1e6
        h10 = np.degrees(np.unwrap(np.arctan2(xy10[:, 0, 1] - xy10[:, 3, 1], xy10[:, 0, 0] - xy10[:, 3, 0])))
        r10 = np.degrees(np.unwrap(np.arctan2(xy10[:, 6, 1] - xy10[:, 12, 1], xy10[:, 6, 0] - xy10[:, 12, 0])))
        bend10 = np.array([body_bend_deg(n) for n in xy10])
        sweeps_40 = head_sweeps(bend10, start_deg=40.0, end_deg=10.0)
        sweep_follow, sweep_unwind = [], []
        for s0, s1, _ in sweeps_40:
            if s1 >= len(xy10) or abs(bend10[s1]) >= 10.0:
                continue
            pk = s0 + int(np.argmax(np.abs(bend10[s0:s1])))
            side = float(np.sign(bend10[pk]))
            sweep_follow.append(float(side * (r10[s1] - r10[pk])))
            sweep_unwind.append(float(side * (h10[pk] - h10[s1])))

        # Detect co-occurring L/R casts within 500 ms (canceling hold!)
        c_ms_l = np.flatnonzero(rec["cast_lr"][:, 0])
        c_ms_r = np.flatnonzero(rec["cast_lr"][:, 1])
        c_all = np.sort(np.concatenate([c_ms_l, c_ms_r]))
        c_sides = np.array([1 if t in set(c_ms_l.tolist()) else -1 for t in c_all])
        opp_within_1s = int(sum((c_all[i + 1] - c_all[i] < 1000) and (c_sides[i + 1] != c_sides[i]) for i in range(len(c_all) - 1)))

        # Hold trace mean magnitude per segment (T2..A6)
        ht = rec["hold_trace"]
        hold_seg_asym = {
            seg: float(np.abs(ht[:, 2 * idx] - ht[:, 2 * idx + 1]).mean() * 1e9)
            for idx, seg in enumerate(["T1", "T2", "T3", "A1", "A2", "A3", "A4", "A5", "A6"])
        }

        row = {
            "seed": seed,
            "start_bearing_deg": bearing0,
            "ref_ni_1s": ref["navigation_index_1s"],
            "replay_ni_1s": ni_1s,
            "ref_late_abs_bearing_deg": ref["late_abs_bearing_deg"],
            "replay_late_abs_bearing_deg": round(late_abs_b, 1),
            "ref_casts": ref["cast_spikes"],
            "replay_casts": {"left": casts_l, "right": casts_r},
            "ref_waves": ref["forward_waves"],
            "replay_waves": a1_waves,
            "n_turns": len(seg["turns"]),
            "n_sweeps_20deg": len(seg["sweeps"]),
            "n_complete_sweeps_40deg": len(sweep_follow),
            "unwind_dominant_count": int(sum(u > f for f, u in zip(sweep_follow, sweep_unwind))),
            "follow_median_deg": float(np.median(sweep_follow)) if sweep_follow else None,
            "unwind_median_deg": float(np.median(sweep_unwind)) if sweep_unwind else None,
            "opposite_cast_within_1s": opp_within_1s,
            "hold_shift_and_events": int(rec["hold_and"].sum()),
            "hold_asym_nA_by_seg": hold_seg_asym,
            "net_gate_drive_positive_frac": float((net_gate_drive > 0.0).mean()),
            "net_gate_drive_mean": float(net_gate_drive.mean()),
            "brain_steering_lr_total": [int(rec["cast_state"][:, 2].sum()), int(rec["cast_state"][:, 3].sum())],
        }
        compact = {
            f"s{seed}_b{int(bearing0)}_xy_10ms": xy10.astype(np.float32),
            f"s{seed}_b{int(bearing0)}_hold_10ms": ht[::10].astype(np.float32),
            f"s{seed}_b{int(bearing0)}_net_gate_10ms": net_gate_drive[::10].astype(np.float32),
        }
        return row, compact

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(run_case, cases))
    rows = [r for r, _ in results]
    npz_data = {}
    for _, c in results:
        npz_data.update(c)
    return {"cases": rows}, npz_data


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--touch-seeds", type=int, nargs="+", default=list(range(6)), choices=range(6))
    parser.add_argument("--chemo-cases", nargs="+", default=["0:180", "2:90", "3:180", "5:180"])
    parser.add_argument("--skip-replays", action="store_true")
    args = parser.parse_args(argv)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    archived = analyze_archived_turn_transfer()

    touch_summary, chemo_summary = {}, {}
    if not args.skip_replays:
        chemo_pairs = [(int(s), float(b)) for s, b in (x.split(":") for x in args.chemo_cases)]
        with tempfile.TemporaryDirectory() as tmp:
            touch_exe, chemo_exe = build_instrumented_binaries(Path(tmp))
            tmp_work = Path(tmp)
            if args.touch_seeds:
                touch_summary, touch_npz = analyze_touch_replay(touch_exe, tmp_work, args.touch_seeds)
                np.savez_compressed(OUT_DIR / "touch_10ms.npz", **touch_npz)
            if chemo_pairs:
                chemo_summary, chemo_npz = analyze_chemo_replay(chemo_exe, tmp_work, chemo_pairs)
                np.savez_compressed(OUT_DIR / "chemo_10ms.npz", **chemo_npz)

    summary = {
        "archived_turn_transfer": archived,
        "touch_v5_replay": touch_summary,
        "chemo_replay": chemo_summary,
    }
    out_json = OUT_DIR / "summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"saved": str(out_json)}, indent=2))
    return 0


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
    raise SystemExit(main())
