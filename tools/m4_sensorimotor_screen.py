#!/usr/bin/env python3
"""Offline M4 sensorimotor candidate builder, validator, and job planner (H-M4-1..H-M4-5).

Validates candidate configurations against:
1. Frozen Step 98 causal and biological boundary contracts.
2. ``oraclarva.research_baseline.compare()`` parameter diff reporting.
3. Python <-> C++ exporter & native parity constraints (``export_mobile_*.py``
   and ``native/mobile_*.{hpp,cpp}``).
4. Unseen-seed lock (training seeds 0..5 only until >= 80% pilot gate +
   explicit pre-registration) and immutable Step 98 / M1 / M2 artifact paths.

Running with ``--dry-run`` (or importing/planning in tests) executes 0 MuJoCo
simulations and touches no simulation binaries.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from oraclarva import research_baseline  # noqa: E402

ALLOWED_PILOT_SEEDS = frozenset(range(6))
DEFAULT_OUT_DIR = ROOT / "data/local/m4_sensorimotor_screen"
PROTECTED_LOCAL_NAMES = frozenset(
    {
        "crawl_v98",
        "crawl_v98.json",
        "track_b98",
        "valence10",
        "research98",
        "conditioning98",
        "hold_transfer_cut98",
        "bilateral_recovery98",
        "matched_retention98",
        "mbe_restore98",
        "boundary_crawl98",
        "seed1_diag",
        "turn_touch_diag",
    }
)
PROHIBITED_KEYS = frozenset(
    {
        "action_command",
        "behavior_fsm",
        "external_policy",
        "target_heading_input",
        "yaw_input_to_body",
        "desired_heading_input",
        "authored_translation",
        "ground_negative_x_retention",
        "ground_positive_x_retention",
    }
)
DETERMINISTIC_ENV = {
    "PYTHONHASHSEED": "0",
    "PYTHONPATH": "tools:src",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
}


@dataclass(frozen=True, slots=True)
class ExporterIssue:
    component: str
    severity: str  # "blocker" | "warning"
    parameter: str
    reason: str
    sync_targets: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class CandidateSpec:
    candidate_id: str
    hypothesis: str
    title: str
    rationale: str
    parameter_patch: Mapping[str, Any]
    structural_changes: Mapping[str, Any]
    assays: tuple[str, ...]
    falsification_rule: str
    target_gates: Mapping[str, str]


def _deep_merge(base: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(dict(base))
    for key, value in patch.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _flatten_dict(mapping: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            out.update(_flatten_dict(value, name))
        else:
            out[name] = value
    return out


def default_candidates() -> tuple[CandidateSpec, ...]:
    """Pre-registered M4 screen candidates grounded in M2 diagnostics (H-M4-1..H-M4-5)."""
    return (
        CandidateSpec(
            candidate_id="h_m4_1_relax3",
            hypothesis="H-M4-1",
            title="Reduce contralateral cast relaxation to 3.0 s^-1 (full A1-A3 parity-clean)",
            rationale=(
                "M2 seed1_diag showed 10.0 s^-1 crossed relaxation drops A2 contraction "
                "during cast-overlapping cycles (21.6-36.7%). Testing 3.0 s^-1 keeps "
                "identical A1-A3 topology and full Step 98 C++ parity."
            ),
            parameter_patch={
                "cast_overrides": {
                    "contralateral_relaxation_s_1": 3.0,
                }
            },
            structural_changes={},
            assays=("crawl", "touch_v5"),
            falsification_rule="Reject if normal-cycle stride < 130 um or head-sweep peak < 45 deg.",
            target_gates={
                "crawl_seed1_stride_um": ">= 140.0",
                "crawl_seed1_a2_contraction_pct": ">= 41.0",
                "crawl_seed1_cast_2s_window_frac": "< 0.25",
            },
        ),
        CandidateSpec(
            candidate_id="h_m4_1_a1_relax_scope",
            hypothesis="H-M4-1",
            title="Restrict contralateral cast relaxation to A1/T2-T3 (spare A2-A3)",
            rationale=(
                "Isolates cast-driven side switching to the anterior pivot A1 and "
                "thoracic segments while protecting A2-A3 crawl shortening waves."
            ),
            parameter_patch={
                "cast_overrides": {
                    "contralateral_relaxation_s_1": 4.0,
                }
            },
            structural_changes={
                "contralateral_relaxation_segments": ["A1"],
            },
            assays=("crawl", "touch_v5"),
            falsification_rule="Reject if normal-cycle stride < 130 um or head-sweep peak < 45 deg.",
            target_gates={
                "crawl_seed1_stride_um": ">= 140.0",
                "crawl_seed1_a2_contraction_pct": ">= 41.0",
            },
        ),
        CandidateSpec(
            candidate_id="h_m4_2_sez_a6_adapt28",
            hypothesis="H-M4-2",
            title="SEZ-DN1 A6-only inhibition + shortening adaptation_fraction 2.8, tau 3.5 s",
            rationale=(
                "M2 showed SEZ-DN1->A5 spikes (43->17) caused A5 omissions at 74.895 s "
                "and locked A2 into 5008 ms adaptation cycles (3.35, 4.0 s)."
            ),
            parameter_patch={
                "axial_params": {
                    "sensory_adaptation_fraction": 2.8,
                    "sensory_adaptation_tau_s": 3.5,
                }
            },
            structural_changes={
                "sez_dn1_target_segments": ["A6"],
            },
            assays=("crawl", "touch_v5"),
            falsification_rule="Reject if A3->A2 > 900 ms phase slips persist or touch_v5 seed 0 intra-wave retreat remains.",
            target_gates={
                "crawl_seed1_a3_a2_slip_count": "0",
                "crawl_period_s": "3.75..6.12",
                "touch_v5_seed0_resume_um": "> 20.0",
            },
        ),
        CandidateSpec(
            candidate_id="h_m4_3_hold_shift2_lat03",
            hypothesis="H-M4-3",
            title="TurnHold shift=2, fraction=0.5, current=4e-10 A + swing_lateral_traction=0.3",
            rationale=(
                "M2 turn_touch_diag found 0/25 10 s rear 30 deg follow and 37/43 unwind "
                "dominance from slow shift=1 propagation and 7 uN rear lateral stick."
            ),
            parameter_patch={
                "turn_hold_shift": 2,
                "turn_hold_fraction": 0.5,
                "turn_hold_current_a": 4e-10,
                "mujoco_params": {
                    "swing_lateral_traction_fraction": 0.3,
                },
            },
            structural_changes={},
            assays=("chemotaxis", "crawl"),
            falsification_rule="Reject if >40 deg sweep unwind remains > 50% or 10 s rear follow median < 15 deg.",
            target_gates={
                "sweep_follow_vs_unwind": "follow > unwind",
                "rear_30deg_10s_frac": ">= 0.50",
                "chemotaxis_L1": ">= 9/12",
            },
        ),
        CandidateSpec(
            candidate_id="h_m4_4_steer_tonic09",
            hypothesis="H-M4-4",
            title="Restore brain steering bridge (4e-10 / 1e-10 A) & lower pdm_tonic_fraction to 0.9",
            rationale=(
                "M2 showed steering_current_a=0 dropped 100% of brain L/R contrast and "
                "pdm_tonic_fraction=2.0 silenced casts for 42-80 s at 180 deg."
            ),
            parameter_patch={
                "steering_current_a": 4e-10,
                "pdm_tonic_fraction": 0.9,
                "cast_overrides": {
                    "cast_generator": {
                        "steering_input_current_a": 1e-10,
                    }
                },
            },
            structural_changes={},
            assays=("chemotaxis", "crawl"),
            falsification_rule="If turn frequency rises without L1/NI improvement, H-M4-3 must precede.",
            target_gates={
                "chemotaxis_180_align": ">= 5/6",
                "chemotaxis_L1": ">= 9/12",
                "chemotaxis_NI_1s": "> 0.15",
            },
        ),
        CandidateSpec(
            candidate_id="h_m4_5_pair1_tau28",
            hypothesis="H-M4-5",
            title="Extend pair1_gate_tau_s to 2.8 s (with H-M4-1/H-M4-2 touch_v5 synergy)",
            rationale=(
                "M2 touch_v5 seed 1 failed backup due to premature Pair1 decay triggering "
                "recA1 at 20.888 s and +112.5 um forward burst in [18, 22] s."
            ),
            parameter_patch={
                "axial_params": {
                    "pair1_gate_tau_s": 2.8,
                    "sensory_adaptation_fraction": 2.8,
                    "sensory_adaptation_tau_s": 3.5,
                },
                "cast_overrides": {
                    "contralateral_relaxation_s_1": 3.0,
                },
            },
            structural_changes={},
            assays=("touch_v5", "crawl"),
            falsification_rule="If seed 0 resume <= 20 um or seed 1 backup >= -20 um persists, test mdn_current_a.",
            target_gates={
                "touch_v5_head_touch_backup": ">= 5/6 (pilot)",
                "touch_v5_head_touch_resume": ">= 5/6 (pilot)",
                "touch_v5_spontaneous_backup": "<= 1/6",
            },
        ),
    )


def validate_seeds(
    seeds: Sequence[int],
    *,
    allow_unseen_seeds: bool = False,
    pilot_pass_probability: float | None = None,
    prereg_doc_path: Path | None = None,
) -> tuple[int, ...]:
    """Enforce training-seed-only governance (0..5) unless pre-registration gate is met."""
    if not seeds:
        raise ValueError("seeds must be non-empty")
    seen: list[int] = []
    for raw in seeds:
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise ValueError(f"seed must be an integer, got {raw!r}")
        if raw < 0:
            raise ValueError(f"seed must be non-negative, got {raw}")
        if raw not in seen:
            seen.append(raw)
    unseen = [s for s in seen if s not in ALLOWED_PILOT_SEEDS]
    if unseen:
        if not allow_unseen_seeds:
            raise ValueError(
                f"unseen seeds {unseen} are locked; only training seeds 0..5 are permitted "
                "until pilot pass probability >= 0.80 and pre-registration is recorded"
            )
        if pilot_pass_probability is None or pilot_pass_probability < 0.80:
            raise ValueError(
                "cannot unlock unseen seeds with pilot_pass_probability < 0.80"
            )
        if prereg_doc_path is None or not prereg_doc_path.exists():
            raise ValueError(
                "cannot unlock unseen seeds without an existing pre-registration document"
            )
    return tuple(seen)


def validate_output_dir(out_dir: Path) -> Path:
    """Ensure candidate outputs stay under data/local/ and never touch Step 98/M1/M2 artifacts."""
    resolved = out_dir.resolve()
    local_root = (ROOT / "data/local").resolve()
    if local_root not in resolved.parents:
        raise ValueError(f"output directory must be below {local_root}, got {resolved}")
    rel_parts = resolved.relative_to(local_root).parts
    if any(part in PROTECTED_LOCAL_NAMES for part in rel_parts):
        raise ValueError(
            f"refusing output path {resolved} colliding with protected artifact namespace"
        )
    return resolved


def validate_candidate_params(params: Mapping[str, Any]) -> None:
    """Validate causal integrity and numerical sanity of merged organism parameters."""
    flat = _flatten_dict(params)
    bad_keys = [k for k in flat if k.split(".")[-1] in PROHIBITED_KEYS and flat[k] is not False]
    if bad_keys:
        raise ValueError(f"prohibited behavioral/directional key(s): {bad_keys}")

    if params.get("body_engine") != "mujoco":
        raise ValueError("M4 unified config requires body_engine == 'mujoco'")
    if params.get("cast_body") is not True:
        raise ValueError("M4 unified config requires cast_body == True")
    if params.get("turn_hold_model") != "lif":
        raise ValueError("causal contract forbids register turn_hold; require 'lif'")
    if not (params.get("posterior_calibration") and params.get("t1_wave_only")):
        raise ValueError("M4 calibrated body requires posterior_calibration and t1_wave_only")

    axial = params.get("axial_params") or {}
    if float(axial.get("shortening_sensor_bilateral_min", 0.0)) != 1.0:
        raise ValueError("shortening_sensor_bilateral_min must remain 1.0")

    positive_checks = (
        ("duration_s", params.get("duration_s")),
        ("orn_max_hz", params.get("orn_max_hz")),
        ("forward_current_a", params.get("forward_current_a")),
        ("mdn_current_a", params.get("mdn_current_a")),
        ("sez_current_a", params.get("sez_current_a")),
        ("sez_inhibition_a", params.get("sez_inhibition_a")),
        ("pdm_tonic_tau_s", params.get("pdm_tonic_tau_s")),
        ("turn_hold_current_a", params.get("turn_hold_current_a")),
        ("bg_hz", params.get("bg_hz")),
        ("bg_mv", params.get("bg_mv")),
        ("pdm_input_gain", params.get("pdm_input_gain")),
        ("transducer_hz", params.get("transducer_hz")),
    )
    for name, val in positive_checks:
        fval = float(val) if val is not None else 0.0
        if not isfinite(fval) or fval <= 0.0:
            raise ValueError(f"{name} must be finite and positive, got {val!r}")

    nonneg_checks = (
        ("steering_current_a", params.get("steering_current_a", 0.0)),
        ("steering_crossed_inhibition_a", params.get("steering_crossed_inhibition_a", 0.0)),
        ("gvli_current_a", params.get("gvli_current_a", 0.0)),
        ("pdm_tonic_fraction", params.get("pdm_tonic_fraction", 0.0)),
    )
    for name, val in nonneg_checks:
        fval = float(val)
        if not isfinite(fval) or fval < 0.0:
            raise ValueError(f"{name} must be finite and non-negative, got {val!r}")

    baseline = float(params.get("baseline", -1.0))
    if not isfinite(baseline) or not 0.0 <= baseline <= 1.0:
        raise ValueError(f"baseline must be in [0, 1], got {baseline!r}")

    shift = int(params.get("turn_hold_shift", 0))
    frac = float(params.get("turn_hold_fraction", 0.0))
    if shift < 1 or shift >= 9:
        raise ValueError(f"turn_hold_shift must be in 1..8, got {shift}")
    if not isfinite(frac) or not 0.0 < frac <= 1.0:
        raise ValueError(f"turn_hold_fraction must be in (0, 1], got {frac}")

    for k, v in axial.items():
        fv = float(v)
        if not isfinite(fv) or fv <= 0.0:
            raise ValueError(f"axial_params.{k} must be finite and positive, got {v!r}")

    mj = params.get("mujoco_params") or {}
    for k, v in mj.items():
        fv = float(v)
        if not isfinite(fv) or fv < 0.0:
            raise ValueError(f"mujoco_params.{k} must be finite and non-negative, got {v!r}")
    if "swing_lateral_traction_fraction" in mj and mj["swing_lateral_traction_fraction"] is not None:
        slat = float(mj["swing_lateral_traction_fraction"])
        if not 0.0 <= slat <= 1.0:
            raise ValueError("swing_lateral_traction_fraction must be in [0, 1]")


def check_exporter_compatibility(
    params: Mapping[str, Any],
    structural_changes: Mapping[str, Any] | None = None,
) -> list[ExporterIssue]:
    """Audit candidate settings against export_mobile_*.py and native/ C++ assumptions."""
    issues: list[ExporterIssue] = []
    struct = dict(structural_changes or {})

    # 1. export_mobile_cast.py + native/mobile_cast.{hpp,cpp}
    if int(params.get("turn_hold_shift", 1)) != 1:
        issues.append(
            ExporterIssue(
                component="cast_hold",
                severity="blocker",
                parameter="turn_hold_shift",
                reason=(
                    f"export_mobile_cast.py rejects h.shift != 1 (got {params.get('turn_hold_shift')}); "
                    "native/mobile_cast.cpp hardcodes hold.neuron_count == 45 and origin_[src+2]"
                ),
                sync_targets=(
                    "tools/export_mobile_cast.py",
                    "native/mobile_cast.hpp",
                    "native/mobile_cast.cpp",
                ),
            )
        )
    if tuple(params.get("thoracic_homolog", ())) != ("T1", "T2", "T3"):
        issues.append(
            ExporterIssue(
                component="cast_hold",
                severity="blocker",
                parameter="thoracic_homolog",
                reason="export_mobile_cast.py and MobileMuscles require ('T1', 'T2', 'T3')",
                sync_targets=("tools/export_mobile_cast.py", "native/mobile_muscles.cpp"),
            )
        )

    cast_overrides = params.get("cast_overrides") or {}
    cast_gen = cast_overrides.get("cast_generator") or {}
    if int(cast_overrides.get("premotor_levels", 1)) != 1:
        issues.append(
            ExporterIssue(
                component="cast_hold",
                severity="blocker",
                parameter="cast_overrides.premotor_levels",
                reason="export_mobile_cast.py rejects c.premotor_levels != 1; MobileCast expects 10 steer neurons",
                sync_targets=("tools/export_mobile_cast.py", "native/mobile_cast.cpp"),
            )
        )
    tonic_tau = float(cast_gen.get("tonic_tau_s", 0.0))
    tonic_frac = float(cast_gen.get("tonic_fraction", 0.0))
    tonic_init = float(cast_gen.get("tonic_init_gate", 0.0))
    if not isfinite(tonic_tau) or tonic_tau < 0.0:
        issues.append(
            ExporterIssue(
                component="cast_hold",
                severity="blocker",
                parameter="cast_overrides.cast_generator.tonic_tau_s",
                reason="cast_generator.tonic_tau_s must be finite and non-negative",
                sync_targets=(
                    "tools/export_mobile_cast.py",
                    "native/mobile_cast.hpp",
                    "native/mobile_cast.cpp",
                ),
            )
        )
    if tonic_tau > 0.0 and (not isfinite(tonic_frac) or tonic_frac < 0.0 or not isfinite(tonic_init) or tonic_init < 0.0):
        issues.append(
            ExporterIssue(
                component="cast_hold",
                severity="blocker",
                parameter="cast_overrides.cast_generator.tonic_fraction",
                reason="cast_generator.tonic_fraction and tonic_init_gate must be finite and non-negative when tonic_tau_s > 0",
                sync_targets=(
                    "tools/export_mobile_cast.py",
                    "native/mobile_cast.hpp",
                    "native/mobile_cast.cpp",
                ),
            )
        )
    if float(cast_gen.get("background_hz", 200.0)) <= 0.0 or not cast_gen.get("background_balanced", True):
        issues.append(
            ExporterIssue(
                component="cast_hold",
                severity="blocker",
                parameter="cast_overrides.cast_generator.background_hz",
                reason="MobileCast requires background_hz in (0, 10000) and balanced Poisson background",
                sync_targets=("tools/export_mobile_cast.py", "native/mobile_cast.cpp"),
            )
        )
    if "contralateral_relaxation_segments" in struct and tuple(struct["contralateral_relaxation_segments"]) != ("A1", "A2", "A3"):
        issues.append(
            ExporterIssue(
                component="cast_hold",
                severity="blocker",
                parameter="structural.contralateral_relaxation_segments",
                reason=(
                    "BilateralSteeringCircuit & native/mobile_cast.cpp apply contralateral_relaxation_s_1 "
                    "uniformly across all 3 steering segments (A1-A3); changing scope needs Python+C++ edit"
                ),
                sync_targets=(
                    "src/oraclarva/steering.py",
                    "tools/export_mobile_cast.py",
                    "native/mobile_cast.cpp",
                    "native/mobile_muscles.cpp",
                ),
            )
        )

    # 2. export_mobile_body.py + native/mobile_mujoco.{hpp,cpp}
    mj = params.get("mujoco_params") or {}
    if mj.get("swing_lateral_traction_fraction") is not None:
        issues.append(
            ExporterIssue(
                component="mujoco_body",
                severity="blocker",
                parameter="mujoco_params.swing_lateral_traction_fraction",
                reason=(
                    "export_mobile_body.py rejects swing_lateral_traction_fraction is not None; "
                    "native/mobile_mujoco.cpp uses a single contact scalar for ax_ and lat_ drag"
                ),
                sync_targets=(
                    "tools/export_mobile_body.py",
                    "native/mobile_mujoco.hpp",
                    "native/mobile_mujoco.cpp",
                ),
            )
        )
    for unsupported in ("hydrostatic_scale", "mouth_hook_lateral_anchor_scale"):
        if float(mj.get(unsupported, 0.0)) != 0.0:
            issues.append(
                ExporterIssue(
                    component="mujoco_body",
                    severity="blocker",
                    parameter=f"mujoco_params.{unsupported}",
                    reason=f"export_mobile_body.py and MobileMujoco do not support {unsupported} != 0",
                    sync_targets=("tools/export_mobile_body.py", "native/mobile_mujoco.cpp"),
                )
            )
    if float(mj.get("mouth_hook_anchor_scale", 1.0)) != 1.0:
        issues.append(
            ExporterIssue(
                component="mujoco_body",
                severity="blocker",
                parameter="mujoco_params.mouth_hook_anchor_scale",
                reason="export_mobile_body.py and MobileMujoco do not support mouth_hook_anchor_scale != 1",
                sync_targets=("tools/export_mobile_body.py", "native/mobile_mujoco.cpp"),
            )
        )

    # 3. export_mobile_axial.py + export_mobile_muscles.py + native/mobile_{axial,muscles,feedback}
    if float(params.get("gvli_current_a", 0.0)) > 0.0:
        issues.append(
            ExporterIssue(
                component="axial_muscles",
                severity="blocker",
                parameter="gvli_current_a",
                reason="Enabling GVLI adds 4 axial neurons (344 -> 348), violating MobileMuscles/MobileCast 344 check",
                sync_targets=("native/mobile_muscles.cpp", "native/mobile_cast.cpp"),
            )
        )
    if float(params.get("sez_current_a", 0.0)) <= 0.0:
        issues.append(
            ExporterIssue(
                component="axial_muscles",
                severity="blocker",
                parameter="sez_current_a",
                reason="export_mobile_axial.py requires descending:SEZ-DN1 bridge enabled (344 axial neurons)",
                sync_targets=("tools/export_mobile_axial.py", "native/mobile_muscles.cpp"),
            )
        )
    if "sez_dn1_target_segments" in struct and tuple(struct["sez_dn1_target_segments"]) != ("A6", "A5"):
        issues.append(
            ExporterIssue(
                component="axial_graph",
                severity="warning",
                parameter="structural.sez_dn1_target_segments",
                reason=(
                    "SEZ_DN1_TARGET_SEGMENTS is hardcoded ('A6', 'A5') in src/oraclarva/axial.py; "
                    "once parameterized and re-exported to axial graph, MobileAxial/MobileMuscles need 0 C++ edits"
                ),
                sync_targets=("src/oraclarva/axial.py",),
            )
        )

    # 4. export_mobile_brain.py
    transducer_kw = params.get("transducer_kw") or {}
    if transducer_kw.get("log_c0") is not None:
        issues.append(
            ExporterIssue(
                component="brain_orn",
                severity="blocker",
                parameter="transducer_kw.log_c0",
                reason="export_mobile_brain.py rejects log_c0 is not None (only linear Step 98 ORN supported)",
                sync_targets=("tools/export_mobile_brain.py", "native/mobile_brain.cpp"),
            )
        )

    return issues


def _cli_args_from_params(params: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Map merged parameters onto actual run_brain_*.py CLI flags; return (flags, non_cli_keys)."""
    flags = [
        "--body-engine", str(params["body_engine"]),
        "--orn-max-hz", str(params["orn_max_hz"]),
        "--steering-current-a", str(params["steering_current_a"]),
        "--forward-current-a", str(params["forward_current_a"]),
        "--mdn-current-a", str(params["mdn_current_a"]),
        "--steering-crossed-inhibition-a", str(params.get("steering_crossed_inhibition_a", 0.0)),
        "--sez-current-a", str(params.get("sez_current_a", 0.0)),
        "--sez-inhibition-a", str(params.get("sez_inhibition_a", 4e-9)),
        "--pdm-tonic-tau-s", str(params.get("pdm_tonic_tau_s", 0.0)),
        "--pdm-tonic-fraction", str(params.get("pdm_tonic_fraction", 0.0)),
        "--pdm-input-gain", str(params.get("pdm_input_gain", 1.0)),
        "--bg-hz", str(params.get("bg_hz", 100.0)),
        "--bg-mv", str(params.get("bg_mv", 6.0)),
        "--turn-hold-current-a", str(params.get("turn_hold_current_a", 0.0)),
        "--turn-hold-shift", str(params.get("turn_hold_shift", 2)),
        "--turn-hold-fraction", str(params.get("turn_hold_fraction", 1.0)),
        "--turn-hold-model", str(params.get("turn_hold_model", "lif")),
    ]
    if params.get("cast_body"):
        flags.append("--cast-body")
    if params.get("posterior_calibration"):
        flags.append("--posterior-calibration")
    if params.get("t1_wave_only"):
        flags.append("--t1-wave-only")
    if params.get("thoracic_homolog"):
        flags.extend(["--thoracic-homolog", *(str(s) for s in params["thoracic_homolog"])])
    if params.get("thoracic_forward_wave"):
        flags.append("--thoracic-forward-wave")
    if params.get("transducer_hz") is not None:
        flags.extend(["--transducer-hz", str(params["transducer_hz"])])
    tkw = params.get("transducer_kw") or {}
    if tkw.get("beta") is not None:
        flags.extend(["--transducer-beta", str(tkw["beta"])])
    if tkw.get("tau_s") is not None:
        flags.extend(["--transducer-tau-s", str(tkw["tau_s"])])
    if tkw.get("inhibition_scale") is not None:
        flags.extend(["--transducer-inhibition", str(tkw["inhibition_scale"])])

    cast_ov = params.get("cast_overrides") or {}
    cast_gen = cast_ov.get("cast_generator") or {}
    if cast_gen.get("gate_current_a") is not None:
        flags.extend(["--gate-current-a", str(cast_gen["gate_current_a"])])
    if cast_gen.get("steering_input_current_a") is not None:
        flags.extend(["--cast-steering-input-a", str(cast_gen["steering_input_current_a"])])
    if cast_gen.get("background_hz") is not None:
        flags.extend(["--cast-background-hz", str(cast_gen["background_hz"])])
    if cast_gen.get("background_current_a") is not None:
        flags.extend(["--cast-background-current-a", str(cast_gen["background_current_a"])])
    if cast_gen.get("background_balanced"):
        flags.append("--cast-background-balanced")
    # Crucial Step 98 distinction: research_step98.json omits tonic_tau_s on cast_generator,
    # whereas run_brain_odor_navigation.body_params() inherits pdm_tonic_fraction unless 0.
    if float(cast_gen.get("tonic_tau_s", 0.0)) > 0.0:
        flags.extend(["--cast-tonic-tau-s", str(cast_gen["tonic_tau_s"])])
        flags.extend(["--cast-tonic-fraction", str(cast_gen.get("tonic_fraction", 0.0))])
    else:
        flags.extend(["--cast-tonic-fraction", "0.0"])

    for k, v in sorted((params.get("axial_params") or {}).items()):
        flags.extend(["--axial-param", f"{k}={v}"])
    for k, v in sorted((params.get("mujoco_params") or {}).items()):
        if v is not None:
            flags.extend(["--mujoco-param", f"{k}={v}"])

    non_cli: list[str] = []
    supported_cast_ov = {"cast_generator"}
    for k in sorted(cast_ov):
        if k not in supported_cast_ov:
            non_cli.append(f"cast_overrides.{k}")
    supported_cast_gen = {
        "gate_current_a",
        "steering_input_current_a",
        "background_hz",
        "background_current_a",
        "background_balanced",
        "tonic_tau_s",
        "tonic_fraction",
        "tonic_init_gate",
    }
    for k in sorted(cast_gen):
        if k not in supported_cast_gen:
            non_cli.append(f"cast_overrides.cast_generator.{k}")
    return flags, non_cli


def _assay_commands(
    candidate_id: str,
    params: Mapping[str, Any],
    params_path: Path,
    out_dir: Path,
    fit_path: str,
    assays: Sequence[str],
    seeds: Sequence[int],
    workers: int,
) -> list[dict[str, Any]]:
    """Build deterministic CLI job specs for M4 screening (never executed in --dry-run)."""
    cmds: list[dict[str, Any]] = []
    cli_flags, non_cli_keys = _cli_args_from_params(params)
    base_flags = ["--fit", fit_path, *cli_flags, "--workers", str(workers)]
    for assay in assays:
        if assay == "crawl":
            cmds.append(
                {
                    "assay": "crawl",
                    "seeds": list(seeds),
                    "env": DETERMINISTIC_ENV,
                    "parameters_json": str(params_path),
                    "non_cli_keys": non_cli_keys,
                    "out": str(out_dir / f"{candidate_id}_crawl.json"),
                    "command": [
                        ".venv/bin/python",
                        "tools/run_brain_crawl.py",
                        *base_flags,
                        "--baseline", str(params["baseline"]),
                        "--duration-s", "120.0",
                        "--seeds", *(str(s) for s in seeds),
                        "--out", str(out_dir / f"{candidate_id}_crawl.json"),
                    ],
                }
            )
        elif assay == "chemotaxis":
            pilot_seeds = [s for s in seeds if s in (0, 1, 2, 3)] or list(seeds)
            cmds.append(
                {
                    "assay": "chemotaxis_step39",
                    "seeds": pilot_seeds,
                    "env": DETERMINISTIC_ENV,
                    "parameters_json": str(params_path),
                    "non_cli_keys": non_cli_keys,
                    "out": str(out_dir / f"{candidate_id}_chemo.json"),
                    "command": [
                        ".venv/bin/python",
                        "tools/run_brain_chemotaxis.py",
                        *base_flags,
                        "--baseline", str(params["baseline"]),
                        "--duration-s", "120.0",
                        "--gradient", "100.0",
                        "--turn-gap-s", "2.0",
                        "--bearings", "0", "90", "180", "270",
                        "--seeds", *(str(s) for s in pilot_seeds),
                        "--out", str(out_dir / f"{candidate_id}_chemo.json"),
                    ],
                }
            )
        elif assay == "touch_v5":
            cmds.append(
                {
                    "assay": "touch_v5",
                    "seeds": list(seeds),
                    "env": DETERMINISTIC_ENV,
                    "parameters_json": str(params_path),
                    "non_cli_keys": non_cli_keys,
                    "out": str(out_dir / f"{candidate_id}_touch.json"),
                    "command": [
                        ".venv/bin/python",
                        "tools/run_brain_touch_mujoco.py",
                        *base_flags,
                        "--duration-s", "40.0",
                        "--touch-at", "12.0",
                        "--touch-s", "0.5",
                        "--backup-window-s", "10.0",
                        "--resume-window-s", "15.0",
                        "--seeds", *(str(s) for s in seeds),
                        "--out", str(out_dir / f"{candidate_id}_touch.json"),
                    ],
                }
            )
        else:
            raise ValueError(f"unknown assay {assay!r}")
    return cmds


def build_plan(
    *,
    hypotheses: Sequence[str] | None = None,
    candidate_ids: Sequence[str] | None = None,
    seeds: Sequence[int] = (0, 1, 2, 3, 4, 5),
    out_dir: Path = DEFAULT_OUT_DIR,
    workers: int = 2,
    allow_unseen_seeds: bool = False,
    pilot_pass_probability: float | None = None,
    prereg_doc_path: Path | None = None,
) -> dict[str, Any]:
    """Build and validate the offline M4 screening plan without running any simulator."""
    if workers < 1 or workers > 6:
        raise ValueError(f"workers must be in 1..6 (SPEC concurrency cap), got {workers}")
    validated_seeds = validate_seeds(
        seeds,
        allow_unseen_seeds=allow_unseen_seeds,
        pilot_pass_probability=pilot_pass_probability,
        prereg_doc_path=prereg_doc_path,
    )
    resolved_out = validate_output_dir(out_dir)
    ref = research_baseline.baseline()
    base_params = ref["parameters"]

    # Sanity-check frozen baseline itself
    validate_candidate_params(base_params)
    baseline_issues = check_exporter_compatibility(base_params)

    selected = list(default_candidates())
    if hypotheses:
        h_set = set(hypotheses)
        selected = [c for c in selected if c.hypothesis in h_set]
    if candidate_ids:
        id_set = set(candidate_ids)
        selected = [c for c in selected if c.candidate_id in id_set]
    if not selected:
        raise ValueError("no matching M4 candidates selected")

    planned: list[dict[str, Any]] = []
    for cand in selected:
        merged = _deep_merge(base_params, cand.parameter_patch)
        validate_candidate_params(merged)
        diff_keys = research_baseline.compare(merged)
        flat_base = _flatten_dict(base_params)
        flat_cand = _flatten_dict(merged)
        diff_values = {
            key: {
                "baseline": flat_base.get(key, "<missing>"),
                "candidate": flat_cand.get(key, "<missing>"),
            }
            for key in diff_keys
        }
        issues = check_exporter_compatibility(merged, cand.structural_changes)
        has_blocker = any(issue.severity == "blocker" for issue in issues)
        cand_dir = resolved_out / cand.candidate_id
        params_path = cand_dir / "parameters.json"
        planned.append(
            {
                "candidate_id": cand.candidate_id,
                "hypothesis": cand.hypothesis,
                "title": cand.title,
                "rationale": cand.rationale,
                "python_ready": not cand.structural_changes,
                "cpp_parity_ready": not has_blocker,
                "baseline_diff_keys": diff_keys,
                "baseline_diff_values": diff_values,
                "structural_changes": dict(cand.structural_changes),
                "exporter_issues": [asdict(i) for i in issues],
                "falsification_rule": cand.falsification_rule,
                "target_gates": dict(cand.target_gates),
                "merged_parameters": merged,
                "parameters_path": str(params_path),
                "jobs": _assay_commands(
                    cand.candidate_id,
                    merged,
                    params_path,
                    cand_dir,
                    ref["fit"],
                    cand.assays,
                    validated_seeds,
                    workers,
                ),
            }
        )

    return {
        "schema_version": 1,
        "mode": "dry_run_offline_plan",
        "simulations_executed": 0,
        "baseline_manifest": str(research_baseline.MANIFEST),
        "baseline_fit_sha256": ref["fit_sha256"],
        "baseline_cpp_parity_ready": not any(i.severity == "blocker" for i in baseline_issues),
        "seeds": list(validated_seeds),
        "unseen_seeds_locked": not allow_unseen_seeds,
        "workers_cap": workers,
        "output_dir": str(resolved_out),
        "candidates": planned,
    }


def write_plan(plan: Mapping[str, Any], *, write_candidate_configs: bool = False) -> Path:
    out_dir = Path(plan["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = out_dir / "m4_screen_plan.json"
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    if write_candidate_configs:
        for cand in plan["candidates"]:
            p = Path(cand["parameters_path"])
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(
                json.dumps(
                    {
                        "candidate_id": cand["candidate_id"],
                        "hypothesis": cand["hypothesis"],
                        "fit_sha256": plan["baseline_fit_sha256"],
                        "baseline_diff_keys": cand["baseline_diff_keys"],
                        "structural_changes": cand["structural_changes"],
                        "parameters": cand["merged_parameters"],
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
    return plan_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=True,
        help="Validate configs, diff vs Step 98, check C++ exporter parity, and emit job plan with 0 simulations (default).",
    )
    parser.add_argument("--hypotheses", nargs="+", choices=[f"H-M4-{i}" for i in range(1, 6)])
    parser.add_argument("--candidates", nargs="+")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--write-plan", action="store_true", help="Write m4_screen_plan.json and candidate parameter JSONs under --out-dir.")
    args = parser.parse_args(argv)
    plan = build_plan(
        hypotheses=args.hypotheses,
        candidate_ids=args.candidates,
        seeds=args.seeds,
        out_dir=args.out_dir,
        workers=args.workers,
    )
    if args.write_plan:
        write_plan(plan, write_candidate_configs=True)
    summary = {
        "mode": plan["mode"],
        "simulations_executed": plan["simulations_executed"],
        "seeds": plan["seeds"],
        "unseen_seeds_locked": plan["unseen_seeds_locked"],
        "baseline_cpp_parity_ready": plan["baseline_cpp_parity_ready"],
        "candidates": [
            {
                "candidate_id": c["candidate_id"],
                "hypothesis": c["hypothesis"],
                "python_ready": c["python_ready"],
                "cpp_parity_ready": c["cpp_parity_ready"],
                "baseline_diff_keys": c["baseline_diff_keys"],
                "exporter_blockers": [
                    i["parameter"] for i in c["exporter_issues"] if i["severity"] == "blocker"
                ],
                "job_count": len(c["jobs"]),
            }
            for c in plan["candidates"]
        ],
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
