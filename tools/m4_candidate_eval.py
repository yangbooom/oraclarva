#!/usr/bin/env python3
"""Unified single-config M4 candidate evaluation orchestrator (Tracks A, B, D).

Evaluates a single candidate configuration (base Step 98 + JSON patch) across
all behavioral & connectome-specificity stages on training seeds 0-5, logs
``oraclarva.research_baseline.compare()`` diffs and ``verify_fit()`` status
into ``<candidate_dir>/manifest.json``, and enforces the unseen-seed governance
and max-6-worker concurrency rules.

Usage (dry-run, 0 simulations):
    PYTHONHASHSEED=0 PYTHONPATH=tools:src OPENBLAS_NUM_THREADS=1 \\
      .venv/bin/python tools/m4_candidate_eval.py \\
      --candidate-id dryrun_test --stage all --dry-run
"""
from __future__ import annotations

from dataclasses import asdict
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tarfile
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

import m4_sensorimotor_screen as m4_screen  # noqa: E402
from oraclarva import research_baseline  # noqa: E402

_ALLOWED_PATCH_META_KEYS = frozenset({"fit", "learning", "description", "parameters"})
_ALLOWED_TRANSDUCER_KW_KEYS = frozenset({"beta", "tau_s", "inhibition_scale", "log_c0"})
_ALLOWED_CAST_OVERRIDE_KEYS = frozenset(
    {
        "cast_generator",
        "active_curvature_gain",
        "contralateral_relaxation_s_1",
        "contralateral_relaxation_tau_s",
        "premotor_levels",
        "premotor_level_weight_ratio",
        "lateral_slip_tau_s",
        "lateral_free_head_nodes",
        "resist_backward_slip",
    }
)
_ALLOWED_CAST_GENERATOR_KEYS = frozenset(
    {
        "gate_tau_s",
        "gate_current_a",
        "adaptation_tau_s",
        "adaptation_current_a",
        "mutual_inhibition_a",
        "output_current_a",
        "crossed_relay_inhibition_a",
        "steering_input_current_a",
        "background_hz",
        "background_current_a",
        "background_balanced",
        "background_seed",
        "tonic_tau_s",
        "tonic_fraction",
        "tonic_init_gate",
    }
)

CANDIDATES_ROOT = ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1/candidates"
TRAINING_SEEDS = tuple(range(6))
MAX_WORKERS = 6
STAGES = ("brain-only", "crawl", "touch", "chemo", "preference", "retention", "track-d")


def _deep_merge(base: dict[str, Any], patch: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in patch.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _flatten_diffs(left: Any, right: Any, prefix: str = "") -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []
    if isinstance(left, dict) and isinstance(right, dict):
        for k in sorted(left.keys() | right.keys()):
            name = f"{prefix}{k}"
            if k not in left:
                diffs.append({"key": name, "step98": "<MISSING>", "candidate": right[k]})
            elif k not in right:
                diffs.append({"key": name, "step98": left[k], "candidate": "<REMOVED>"})
            elif isinstance(left[k], dict) and isinstance(right[k], dict):
                diffs.extend(_flatten_diffs(left[k], right[k], f"{name}."))
            elif json.dumps(left[k], sort_keys=True) != json.dumps(right[k], sort_keys=True):
                diffs.append({"key": name, "step98": left[k], "candidate": right[k]})
    return diffs


def load_patch(config_arg: str | None) -> dict[str, Any]:
    if not config_arg:
        return {}
    path = Path(config_arg)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    if config_arg.lstrip().startswith("{"):
        return json.loads(config_arg)
    raise FileNotFoundError(f"Config patch file not found: {config_arg}")


def validate_workers(workers: int) -> int:
    if not 1 <= int(workers) <= MAX_WORKERS:
        raise ValueError(f"--workers must be in [1, {MAX_WORKERS}], got {workers}")
    return int(workers)


def validate_seeds(
    seeds: list[int],
    *,
    allow_unseen_preregistered: bool,
    prereg_doc: Path | None,
    candidate_id: str,
) -> list[int]:
    if not seeds:
        raise ValueError("At least one seed is required")
    if len(seeds) != len(set(seeds)):
        raise ValueError(f"Duplicate seeds are not allowed: {seeds}")
    if any(s < 0 for s in seeds):
        raise ValueError(f"Seeds must be non-negative: {seeds}")
    unseen = [s for s in seeds if s > 5]
    if unseen:
        if not allow_unseen_preregistered:
            raise PermissionError(
                f"HARD BLOCK: Unseen seeds {unseen} (> 5) are locked until pilot >= 80% pass probability "
                "and pre-registration is recorded in docs/. Pass --allow-unseen-preregistered with "
                "--preregistration-doc after pre-registration."
            )
        if prereg_doc is None:
            raise PermissionError(
                "HARD BLOCK: --allow-unseen-preregistered requires --preregistration-doc pointing to docs/..."
            )
        doc_path = prereg_doc if prereg_doc.is_absolute() else (ROOT / prereg_doc)
        if not doc_path.exists():
            raise FileNotFoundError(f"Pre-registration doc not found: {doc_path}")
        try:
            doc_path.resolve().relative_to((ROOT / "docs").resolve())
        except ValueError as exc:
            raise PermissionError(f"Pre-registration doc must live inside docs/: {doc_path}") from exc
        text = doc_path.read_text(encoding="utf-8")
        if candidate_id not in text:
            raise PermissionError(
                f"Pre-registration check failed: candidate_id {candidate_id!r} not found in {doc_path}"
            )
        missing_seeds = [s for s in unseen if str(s) not in text]
        if missing_seeds:
            raise PermissionError(
                f"Pre-registration check failed: unseen seeds {missing_seeds} not listed in {doc_path}"
            )
        if not any(tok in text for tok in ("사전 등록", "사전등록", "pre-regist", "preregist")):
            raise PermissionError(
                f"Pre-registration check failed: no explicit pre-registration marker found in {doc_path}"
            )
    return list(seeds)


def _validate_patch_schema(patch: dict[str, Any], base_params: dict[str, Any]) -> dict[str, Any]:
    if "parameters" in patch:
        unknown_meta = sorted(set(patch) - _ALLOWED_PATCH_META_KEYS)
        if unknown_meta:
            raise ValueError(f"Unknown top-level config key(s): {unknown_meta}")
        if not isinstance(patch["parameters"], dict):
            raise ValueError("'parameters' in config patch must be a JSON object")
        param_patch = patch["parameters"]
    else:
        param_patch = {k: v for k, v in patch.items() if k not in ("fit", "learning", "description")}

    unknown_top = sorted(set(param_patch) - set(base_params))
    if unknown_top:
        raise ValueError(f"Unknown top-level parameter key(s): {unknown_top}")

    tkw = param_patch.get("transducer_kw")
    if isinstance(tkw, dict):
        unknown_tkw = sorted(set(tkw) - _ALLOWED_TRANSDUCER_KW_KEYS)
        if unknown_tkw:
            raise ValueError(f"Unknown transducer_kw key(s): {unknown_tkw}")

    cast_ov = param_patch.get("cast_overrides")
    if isinstance(cast_ov, dict):
        unknown_cov = sorted(set(cast_ov) - _ALLOWED_CAST_OVERRIDE_KEYS)
        if unknown_cov:
            raise ValueError(f"Unknown cast_overrides key(s): {unknown_cov}")
        cast_gen = cast_ov.get("cast_generator")
        if isinstance(cast_gen, dict):
            unknown_cgen = sorted(set(cast_gen) - _ALLOWED_CAST_GENERATOR_KEYS)
            if unknown_cgen:
                raise ValueError(f"Unknown cast_overrides.cast_generator key(s): {unknown_cgen}")

    return param_patch


def resolve_candidate_config(
    patch: dict[str, Any], *, allow_custom_fit: bool = False, strict: bool = False
) -> dict[str, Any]:
    """Merge patch onto Step 98 baseline and verify fit + parameter diffs."""
    base = research_baseline.baseline()
    fit_rel = patch.get("fit", base["fit"])
    fit_path = Path(fit_rel) if Path(fit_rel).is_absolute() else (ROOT / fit_rel)
    if not fit_path.exists():
        raise FileNotFoundError(f"Fit file not found: {fit_path}")

    fit_sha256 = hashlib.sha256(fit_path.read_bytes()).hexdigest()
    fit_verified_step98 = False
    try:
        research_baseline.verify_fit(fit_path)
        fit_verified_step98 = True
    except ValueError:
        if not allow_custom_fit:
            raise

    param_patch = _validate_patch_schema(patch, base["parameters"])
    params = _deep_merge(base["parameters"], param_patch)

    exporter_issues = m4_screen.check_exporter_compatibility(params)
    cpp_parity_ready = not any(issue.severity == "blocker" for issue in exporter_issues)
    if strict:
        m4_screen.validate_candidate_params(params)
        if not cpp_parity_ready:
            blockers = [f"{i.parameter}: {i.reason}" for i in exporter_issues if i.severity == "blocker"]
            raise ValueError("Candidate is not cpp_parity_ready: " + "; ".join(blockers))

    # Learning hyperparameters (default to Step 98 Track B / D reference)
    learning_default = {
        "eta": 0.002,
        "da_threshold": 8.0,
        "odor_a": ["42a", "42b", "24a"],
        "odor_b": ["74a", "85c", "22c"],
    }
    learning = _deep_merge(learning_default, patch.get("learning", {}))

    compare_diff_keys = research_baseline.compare(params)
    detailed_diffs = _flatten_diffs(base["parameters"], params)
    return {
        "fit": str(fit_rel),
        "fit_path": str(fit_path),
        "fit_sha256": fit_sha256,
        "fit_verified_step98": fit_verified_step98,
        "cpp_parity_ready": cpp_parity_ready,
        "exporter_issues": [asdict(i) for i in exporter_issues],
        "parameters": params,
        "learning": learning,
        "research_baseline_compare": compare_diff_keys,
        "parameter_diffs": detailed_diffs,
    }


def build_stage_jobs(
    stages: list[str],
    seeds: list[int],
    cfg: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Generate deterministic job descriptors for each requested evaluation stage."""
    p = cfg["parameters"]
    learning = cfg["learning"]
    plan: dict[str, list[dict[str, Any]]] = {}

    if "brain-only" in stages:
        plan["brain-only"] = [
            {
                "seed": s,
                "condition": cond_name,
                "eta": learning["eta"],
                "da_threshold": learning["da_threshold"],
            }
            for cond_name in ("paired", "fictive_punishment", "unpaired", "learning_off")
            for s in seeds
        ]

    if "crawl" in stages:
        plan["crawl"] = [
            {"seed": s, "baseline": p["baseline"], "duration_s": p["duration_s"]}
            for s in seeds
        ]

    if "touch" in stages:
        plan["touch"] = [
            {
                "seed": s,
                "condition": cond_name,
                "duration_s": 40.0,
                "touch_at": 12.0,
                "touch_s": 0.5,
                "touch_hz": 150.0,
                "backup_window_s": 10.0,
                "resume_window_s": 15.0,
            }
            for s in seeds
            for cond_name in ("spontaneous", "head_touch", "head_touch_mdn_lesion")
        ]

    if "chemo" in stages:
        chemo_jobs = [
            {
                "seed": s,
                "bearing_deg": b,
                "gate_off": False,
                "duration_s": p["duration_s"],
                "gradient": 100.0,
                "turn_gap_s": 2.0,
            }
            for s in seeds
            for b in (0.0, 90.0, 180.0, 270.0)
        ]
        # Paired gate_off controls on seeds 0-1 (or first 2 seeds) for P1 gate
        gate_seeds = [s for s in seeds if s in (0, 1)] or seeds[:2]
        gate_jobs = [
            {
                "seed": s,
                "bearing_deg": b,
                "gate_off": True,
                "duration_s": p["duration_s"],
                "gradient": 100.0,
                "turn_gap_s": 2.0,
            }
            for s in gate_seeds
            for b in (90.0, 180.0, 270.0, 0.0)
        ]
        plan["chemo"] = chemo_jobs + gate_jobs

    if "preference" in stages:
        # Full 4-contrast reciprocal panel (reward & fictive_punishment x AB/BA x A+/B+ x odor A/B x +-5000/m)
        # + learning_off integrity control (no weight change, exact 0 um contrast)
        pref_jobs = [
            {
                "seed": s,
                "training": training,
                "order": order,
                "group": group,
                "probe_odor": odor,
                "gradient_y_per_m": gy,
                "duration_s": 20.0,
            }
            for training in ("paired", "fictive_punishment")
            for s in seeds
            for order in ("AB", "BA")
            for group in ("A+", "B+")
            for odor in ("A", "B")
            for gy in (-5000.0, 5000.0)
        ]
        off_jobs = [
            {
                "seed": s,
                "training": "learning_off",
                "order": "AB",
                "group": group,
                "probe_odor": odor,
                "gradient_y_per_m": gy,
                "duration_s": 20.0,
            }
            for s in seeds
            for group in ("A+", "B+")
            for odor in ("A", "B")
            for gy in (-5000.0, 5000.0)
        ]
        plan["preference"] = pref_jobs + off_jobs

    if "retention" in stages:
        # Sequential memory stages (initial -> 20 s retained -> omission(AB/BA)/rest -> retrained/no_sugar)
        init_jobs = [
            {
                "seed": s,
                "initial_order": order,
                "omission_order": None,
                "group": group,
                "stage": "initial",
                "probe_odor": odor,
                "gradient_y_per_m": gy,
                "duration_s": 20.0,
            }
            for s in seeds
            for order in ("AB", "BA")
            for group in ("A+", "B+")
            for odor in ("A", "B")
            for gy in (-5000.0, 5000.0)
        ]
        seq_jobs = [
            {
                "seed": s,
                "initial_order": order,
                "omission_order": om,
                "group": group,
                "stage": stage,
                "probe_odor": odor,
                "gradient_y_per_m": gy,
                "duration_s": 20.0,
            }
            for s in seeds
            for order in ("AB", "BA")
            for group in ("A+", "B+")
            for om in ("AB", "BA", "rest")
            for stage in ("omission_arm", "retrained", "no_sugar")
            if not (om == "rest" and stage == "omission_arm")
            for odor in ("A", "B")
            for gy in (-5000.0, 5000.0)
        ]
        plan["retention"] = init_jobs + seq_jobs

    if "track-d" in stages:
        crawl_arms = ("intact", "shuffle1", "shuffle2", "shuffle3", "cut:PDM-DN", "lesion:PDM-DN")
        plan["track-d"] = [
            {"subassay": "crawl", "arm": arm, "seed": s, "duration_s": p["duration_s"]}
            for arm in crawl_arms
            for s in seeds
        ] + [
            {
                "subassay": "memory",
                "arm": arm,
                "condition": cond_name,
                "seed": s,
                "duration_s": 20.0,
                "gradient": 5000.0,
            }
            for arm in ("intact", "shuffle1", "shuffle2", "shuffle3")
            for cond_name in ("paired", "unpaired", "learning_off")
            for s in seeds
        ]

    return plan


def _ret_run_seed(args_tuple: tuple[int, dict[str, Any]]) -> dict[str, Any]:
    s, cfg = args_tuple
    import fit_l1em_celltype_scales as fit  # noqa: E402
    from oraclarva.brain_body import BrainContext  # noqa: E402
    from oraclarva.brain_sim import BrainStepper, Plasticity, simulate  # noqa: E402
    from oraclarva.steering import PlanarLinearField  # noqa: E402
    import run_brain_odor_navigation as nav  # noqa: E402
    import run_l1em_conditioning as cond  # noqa: E402

    p = cfg["parameters"]
    lcfg = cfg["learning"]
    ctx = BrainContext.load(cfg["fit_path"], p["bg_hz"], p["bg_mv"], {"PDM-DN": p["pdm_input_gain"]})
    cond._setup(
        cfg["fit_path"], lcfg["eta"], p["bg_hz"], p["bg_mv"], lcfg["da_threshold"],
        None, tuple(lcfg["odor_a"]), tuple(lcfg["odor_b"]),
    )
    st_mod = cond._S
    steer = nav.steering_groups(ctx)
    with tarfile.open(fit.SNAPSHOT) as archive:
        raw = json.load(archive.extractfile("annotations_for_skeletons.json"))
    base = ctx.state["base"]
    left = set(base.ids(fit._members(raw, "mw left")).tolist())
    right = set(base.ids(fit._members(raw, "mw right")).tolist())
    receptors = {
        0: (np.array([i for i in st_mod["odor_a"] if i in left]), np.array([i for i in st_mod["odor_a"] if i in right])),
        1: (np.array([i for i in st_mod["odor_b"] if i in left]), np.array([i for i in st_mod["odor_b"] if i in right])),
    }
    net = ctx.network(s)
    kc, mbon, dan = st_mod["kc"], st_mod["mbon"], st_mod["dan"]
    links = net.contacts[dan][:, mbon].toarray()
    modulation = links / np.maximum(links.sum(axis=1, keepdims=True), 1.0)

    def odor_rates(letter: str) -> dict[int, float]:
        return {int(i): 150.0 for i in sorted(st_mod["odor_" + letter.lower()])}

    sugar_all = sorted(st_mod["sugar"])

    def sugar_sched(order: str, reward: str | None, rest: bool = False) -> dict[str, Any]:
        o0 = {int(i): 0.0 if rest else 150.0 for i in odor_rates(order[0])}
        o1 = {int(i): 0.0 if rest else 150.0 for i in odor_rates(order[1])}
        s0 = {int(i): 150.0 if (not rest and reward == order[0] + "+") else 0.0 for i in sugar_all}
        s1 = {int(i): 150.0 if (not rest and reward == order[1] + "+") else 0.0 for i in sugar_all}
        return dict(
            poisson_inputs=o0,
            stim_window_ms=(0.0, 2000.0),
            extra_inputs=((s0, (0.0, 2000.0)), (s1, (7000.0, 9000.0)), (o1, (7000.0, 9000.0))),
        )

    def probe_km(km_weights: np.ndarray, p_obj: Plasticity, stripped_net, a_idx: int, gy: float) -> float:
        p_obj.km[:] = km_weights
        baked = p_obj.bake(stripped_net)
        accel_bundle = cfg.get("native_accel_bundle")
        if accel_bundle:
            from export_mobile_accel import run_planar_probe  # noqa: E402

            left_orn, right_orn = receptors[a_idx]
            res = run_planar_probe(
                Path(accel_bundle),
                s,
                baked,
                ctx.background_hz,
                ctx.background_mv,
                left_orn,
                right_orn,
                steer,
                ctx.groups,
                p,
                baseline=p["baseline"],
                gy=gy,
                duration_s=20.0,
            )
            return float(res["displacement_y_um"])
        larva, bridges = nav.make_larva({**p, "seed": s})
        loop = nav.BrainLoop(ctx, s, steer, p["orn_max_hz"], bridges, p.get("transducer_hz"), p.get("transducer_kw"))
        loop.brain = BrainStepper(baked, seed=s, background_hz=ctx.background_hz, background_weight_mv=ctx.background_mv)
        loop.left_orn, loop.right_orn = receptors[a_idx]
        res = larva.run(
            PlanarLinearField(baseline=p["baseline"], gradient_y_per_m=gy),
            posterior_touch=False,
            duration_s=20.0,
            record_trajectory_interval_s=None,
            descending_spike_source=loop.descending,
            steering_spike_source=loop.steering,
        )
        return float(res.displacement_y_um)

    include_stages = bool(cfg.get("retention_include_stages", False))
    # Shape: (order 2, omission_arm 2 [AB, BA], group 2 [A+, B+], term 2 [retrained, no_sugar], grad 2, odor 2)
    term_panel = np.empty((2, 2, 2, 2, 2, 2))
    rest_panel = np.empty((2, 2, 2, 2, 2))  # (order, group, term, grad, odor)
    init_panel = np.empty((2, 2, 2, 2)) if include_stages else None  # (order, group, grad, odor)
    ext_panel = np.empty((2, 2, 2, 2, 2)) if include_stages else None  # (order, omission_arm, group, grad, odor)
    for i, order in enumerate(("AB", "BA")):
        for b, group in enumerate(("A+", "B+")):
            p_obj = Plasticity(kc, mbon, dan, modulation, eta=lcfg["eta"], da_threshold=lcfg["da_threshold"], learn=True)
            stripped = p_obj.attach(net)
            for c in range(3):
                simulate(stripped, 10000.0, seed=s * 100 + c, plasticity=p_obj,
                         background_hz=ctx.background_hz, background_weight_mv=ctx.background_mv, **sugar_sched(order, group))
            if include_stages:
                trained_km = p_obj.km.copy()
                for a_idx in (0, 1):
                    for j, gy in enumerate((-5000.0, 5000.0)):
                        init_panel[i, b, j, a_idx] = probe_km(trained_km, p_obj, stripped, a_idx, gy)
                p_obj.km[:] = trained_km
            simulate(stripped, 20000.0, seed=s * 100 + 30, plasticity=p_obj,
                     background_hz=ctx.background_hz, background_weight_mv=ctx.background_mv)
            retained = p_obj.km.copy()
            for u, arm in enumerate(("AB", "BA", "rest")):
                p_obj.km[:] = retained
                for c in range(3):
                    simulate(stripped, 10000.0, seed=s * 100 + 31 + c, plasticity=p_obj,
                             background_hz=ctx.background_hz, background_weight_mv=ctx.background_mv,
                             **sugar_sched(order if arm == "rest" else arm, None, rest=(arm == "rest")))
                post_om = p_obj.km.copy()
                if include_stages and u < 2:
                    for a_idx in (0, 1):
                        for j, gy in enumerate((-5000.0, 5000.0)):
                            ext_panel[i, u, b, j, a_idx] = probe_km(post_om, p_obj, stripped, a_idx, gy)
                for m, reward in enumerate((group, None)):
                    p_obj.km[:] = post_om
                    for c in range(3):
                        simulate(stripped, 10000.0, seed=s * 100 + 34 + c, plasticity=p_obj,
                                 background_hz=ctx.background_hz, background_weight_mv=ctx.background_mv,
                                 **sugar_sched(order, reward))
                    final_km = p_obj.km.copy()
                    for a_idx in (0, 1):
                        for j, gy in enumerate((-5000.0, 5000.0)):
                            val = probe_km(final_km, p_obj, stripped, a_idx, gy)
                            if u < 2:
                                term_panel[i, u, b, m, j, a_idx] = val
                            else:
                                rest_panel[i, b, m, j, a_idx] = val
    out: dict[str, Any] = {"seed": s, "term_panel": term_panel, "rest_panel": rest_panel}
    if include_stages:
        out["init_panel"] = init_panel
        out["ext_panel"] = ext_panel
    return out


def _score_retention_stages(
    init_panel: np.ndarray,
    ext_panel: np.ndarray,
    rest_panel: np.ndarray,
    term_panel: np.ndarray,
) -> dict[str, Any]:
    """Compute Track B stage metrics matching tools/score_retention_motion.py:25-44."""
    n_seeds = int(term_panel.shape[0])
    g_init = init_panel[..., 1, :] - init_panel[..., 0, :]
    initial = ((g_init[:, :, 0, :] - g_init[:, :, 1, :]) * np.array([1.0, -1.0])).mean(axis=1)

    control = np.empty_like(term_panel)
    control[:, :, :, :, 0, :, :] = ext_panel
    control[:, :, :, :, 1, :, :] = rest_panel[:, :, None, :, 0, :, :]

    def _pref(x: np.ndarray) -> np.ndarray:
        g = x[..., 1, :] - x[..., 0, :]
        return ((g[:, :, :, 0] - g[:, :, :, 1]) * np.array([1.0, -1.0])).mean((1, 2))

    ext, rest = _pref(control).transpose(1, 0, 2)
    retrained, omitted = _pref(term_panel).transpose(1, 0, 2)
    shrink = np.abs(initial) - np.abs(ext)
    gain = retrained - ext
    e = (shrink > 0).sum(0)
    r = ((gain > 0) & (retrained > 0)).sum(0)
    req = 5 if n_seeds == 6 else max(1, math.ceil(5 * n_seeds / 6))
    passed = (
        ((initial > 0).sum(0) >= req)
        & (initial.mean(0) > 0)
        & (e >= req)
        & (shrink.mean(0) > 0)
        & (r >= req)
        & (gain.mean(0) > 0)
        & (retrained.mean(0) > 0)
    )
    values = dict(
        initial=initial,
        unrewarded=ext,
        rest_retrained=rest,
        retrained=retrained,
        no_sugar=omitted,
        shrink=shrink,
        gain=gain,
    )
    return {
        "seed": {k: np.round(v, 3).tolist() for k, v in values.items()},
        "mean": {k: np.round(v.mean(0), 3).tolist() for k, v in values.items()},
        "extinction": e.tolist(),
        "reacquisition": r.tolist(),
        "supported": passed.tolist(),
    }


def _run_retention_stage(
    out_dir: Path, cfg: dict[str, Any], seeds: list[int], workers: int
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    stage_cfg = {**cfg, "retention_include_stages": True}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        seed_outs = list(pool.map(_ret_run_seed, [(s, stage_cfg) for s in seeds]))
    seed_outs.sort(key=lambda r: r["seed"])
    term = np.stack([r["term_panel"] for r in seed_outs])  # (n_seeds, 2, 2, 2, 2, 2, 2)
    rest = np.stack([r["rest_panel"] for r in seed_outs])
    init_panel = np.stack([r["init_panel"] for r in seed_outs])
    ext_panel = np.stack([r["ext_panel"] for r in seed_outs])
    gradient = term[..., 1, :] - term[..., 0, :]
    gain = gradient[..., 0, :] - gradient[..., 1, :]
    d = gain[..., 0, :] - gain[..., 1, :]
    d[..., 1] *= -1
    v = d.mean((1, 2))
    both = int((v > 0).all(1).sum())
    n_seeds = len(seeds)
    req = 5 if n_seeds == 6 else max(1, math.ceil(5 * n_seeds / 6))
    term_supported = bool(n_seeds >= 6 and both >= req and (v.mean(0) > 0).all())
    stages_block = _score_retention_stages(init_panel, ext_panel, rest, term)
    summary = {
        "n_seeds": n_seeds,
        "retrained_minus_no_sugar_mean": np.round(v.mean(0), 3).tolist(),
        "retrained_minus_no_sugar_seed": np.round(v, 3).tolist(),
        "positive_by_odor": (v > 0).sum(0).tolist(),
        "both_odors_positive": both,
        "supported": term_supported,
        "stages_supported": bool(all(stages_block["supported"])),
    }
    memory_stages = {
        "n_seeds": n_seeds,
        "center": {
            "mean": np.round(v.mean(0), 3).tolist(),
            "seed": np.round(v, 3).tolist(),
            "positive": (v > 0).sum(0).tolist(),
            "both": both,
            "supported": term_supported,
        },
        "stages": stages_block,
    }
    np.savez_compressed(
        out_dir / "retention_panels.npz",
        term=term,
        rest=rest,
        initial=init_panel,
        unrewarded=ext_panel,
    )
    (out_dir / "retention.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (out_dir / "memory_stages.json").write_text(json.dumps(memory_stages, indent=2) + "\n", encoding="utf-8")
    return summary


_TD_STATE: dict[str, Any] = {}


def _track_d_setup(cfg: dict[str, Any]) -> None:
    import run_brain_crawl as crawl  # noqa: E402
    import run_brain_odor_navigation as nav  # noqa: E402
    import track_d_controls as td  # noqa: E402
    from oraclarva.brain_body import BrainContext  # noqa: E402

    p = cfg["parameters"]
    lcfg = cfg["learning"]
    td.ETA, td.THRESHOLD = lcfg["eta"], lcfg["da_threshold"]
    ctx = BrainContext.load(cfg["fit_path"], p["bg_hz"], p["bg_mv"], {"PDM-DN": p["pdm_input_gain"]})
    td.cond._setup(
        cfg["fit_path"],
        lcfg["eta"],
        p["bg_hz"],
        p["bg_mv"],
        lcfg["da_threshold"],
        None,
        tuple(lcfg["odor_a"]),
        tuple(lcfg["odor_b"]),
    )
    with tarfile.open(ctx.fit.SNAPSHOT) as archive:
        raw = json.load(archive.extractfile("annotations_for_skeletons.json"))
    base = ctx.state["base"]
    side = np.zeros(len(base.skids), dtype=int)
    for bit, label in enumerate(("mw left", "mw right")):
        side[base.ids(ctx.fit._members(raw, label))] |= 1 << bit
    labels = 4 * ctx.state["cls"] + side
    base_steer = nav.steering_groups(ctx)
    arm_ctxs = {
        arm: (td.shuffled_context(ctx, labels, arm) if arm in td.SHUFFLES else ctx)
        for arm in ("intact", *td.SHUFFLES)
    }
    arm_steers = {arm: nav.steering_groups(arm_ctx) for arm, arm_ctx in arm_ctxs.items()}
    state = td.cond._S
    odor_sides = {
        odor: [np.sort(state["odor_" + odor.lower()][(labels[state["odor_" + odor.lower()]] % 4) == bit]) for bit in (1, 2)]
        for odor in ("A", "B")
    }
    _TD_STATE.clear()
    _TD_STATE.update(
        cfg=cfg,
        p=p,
        ctx=ctx,
        labels=labels,
        base_steer=base_steer,
        arm_ctxs=arm_ctxs,
        arm_steers=arm_steers,
        odor_sides=odor_sides,
        state=state,
        crawl=crawl,
        nav=nav,
        td=td,
    )


def _track_d_crawl_one(job: tuple[str, int]) -> tuple[str, int, dict[str, Any]]:
    arm, s = job
    td = _TD_STATE["td"]
    crawl = _TD_STATE["crawl"]
    p = _TD_STATE["p"]
    trial_ctx, steer, _ = td.controlled_context(
        _TD_STATE["ctx"], arm, s, _TD_STATE["labels"], _TD_STATE["base_steer"]
    )
    crawl._C.update(ctx=trial_ctx, steer=steer)
    row = crawl.run_one((s, dict(p, trace_dir=None)))
    return arm, s, row


def _track_d_mem_one(
    job: tuple[str, str, int, str],
) -> tuple[str, str, int, str, int, dict[tuple[str, str, int], float]]:
    from oraclarva.brain_sim import BrainStepper  # noqa: E402
    from oraclarva.steering import PlanarLinearField  # noqa: E402

    arm, c_name, s, group = job
    td = _TD_STATE["td"]
    nav = _TD_STATE["nav"]
    p = _TD_STATE["p"]
    arm_ctx = _TD_STATE["arm_ctxs"][arm]
    steer = _TD_STATE["arm_steers"][arm]
    state = _TD_STATE["state"]
    odor_sides = _TD_STATE["odor_sides"]

    net = arm_ctx.network(s)
    trained, changed = td.train_memory(net, arm_ctx, state, s, group, c_name)
    accel_bundle = _TD_STATE["cfg"].get("native_accel_bundle")
    values: dict[tuple[str, str, int], float] = {}
    for odor in ("A", "B"):
        sides = odor_sides[odor]
        for sign in (-1, 1):
            if accel_bundle:
                from export_mobile_accel import run_planar_probe  # noqa: E402

                res = run_planar_probe(
                    Path(accel_bundle),
                    s,
                    trained,
                    arm_ctx.background_hz,
                    arm_ctx.background_mv,
                    sides[0],
                    sides[1],
                    steer,
                    arm_ctx.groups,
                    p,
                    baseline=p["baseline"],
                    gy=sign * 5000.0,
                    duration_s=20.0,
                )
                values[group, odor, sign] = float(res["displacement_y_um"])
            else:
                larva, bridges = nav.make_larva(dict(p, seed=s))
                loop = nav.BrainLoop(
                    arm_ctx,
                    s,
                    steer,
                    p["orn_max_hz"],
                    bridges,
                    p.get("transducer_hz"),
                    p.get("transducer_kw"),
                )
                loop.brain = BrainStepper(
                    trained,
                    seed=s,
                    background_hz=arm_ctx.background_hz,
                    background_weight_mv=arm_ctx.background_mv,
                )
                loop.left_orn, loop.right_orn = sides
                res = larva.run(
                    PlanarLinearField(baseline=p["baseline"], gradient_y_per_m=sign * 5000.0),
                    posterior_touch=False,
                    duration_s=20.0,
                    record_trajectory_interval_s=None,
                    descending_spike_source=loop.descending,
                    steering_spike_source=loop.steering,
                )
                values[group, odor, sign] = float(res.displacement_y_um)
    return arm, c_name, s, group, changed, values


def _run_track_d_stage(
    out_dir: Path, cfg: dict[str, Any], seeds: list[int], workers: int
) -> dict[str, Any]:
    import track_d_controls as td  # noqa: E402

    workers = validate_workers(workers)
    out_dir.mkdir(parents=True, exist_ok=True)
    crawl_arms = ("intact", "shuffle1", "shuffle2", "shuffle3", "cut:PDM-DN", "lesion:PDM-DN")
    mem_arms = ("intact", "shuffle1", "shuffle2", "shuffle3")

    crawl_jobs = [(arm, s) for arm in crawl_arms for s in seeds]
    mem_jobs = [
        (arm, c_name, s, group)
        for arm in mem_arms
        for c_name in td.MEMORY_CONDITIONS
        for s in seeds
        for group in ("A+", "B+")
    ]

    crawl_by_key: dict[tuple[str, int], dict[str, Any]] = {}
    mem_by_key: dict[tuple[str, str, int, str], tuple[int, dict[tuple[str, str, int], float]]] = {}
    partial = out_dir / "track_d.json.partial.jsonl"
    with ProcessPoolExecutor(max_workers=workers, initializer=_track_d_setup, initargs=(cfg,)) as pool:
        crawl_futs = {pool.submit(_track_d_crawl_one, j): ("crawl", j) for j in crawl_jobs}
        mem_futs = {pool.submit(_track_d_mem_one, j): ("memory", j) for j in mem_jobs}
        all_futs = {**crawl_futs, **mem_futs}
        with partial.open("w", encoding="utf-8") as stream:
            for fut in as_completed(all_futs):
                kind, job = all_futs[fut]
                if kind == "crawl":
                    arm, s, row = fut.result()
                    crawl_by_key[arm, s] = row
                    stream.write(json.dumps({"subassay": "crawl", "arm": arm, "seed": s}) + "\n")
                else:
                    arm, c_name, s, group, changed, values = fut.result()
                    mem_by_key[arm, c_name, s, group] = (changed, values)
                    stream.write(
                        json.dumps(
                            {
                                "subassay": "memory",
                                "arm": arm,
                                "condition": c_name,
                                "seed": s,
                                "group": group,
                                "changed_weights": changed,
                            }
                        )
                        + "\n"
                    )
                stream.flush()

    crawl_results: dict[str, list[dict[str, Any]]] = {
        arm: [crawl_by_key[arm, s] for s in seeds] for arm in crawl_arms
    }
    mem_results: dict[str, list[dict[str, Any]]] = {}
    for arm in mem_arms:
        arm_rows = []
        for c_name in td.MEMORY_CONDITIONS:
            for s in seeds:
                chg_a, vals_a = mem_by_key[arm, c_name, s, "A+"]
                chg_b, vals_b = mem_by_key[arm, c_name, s, "B+"]
                values = {**vals_a, **vals_b}
                changes = {"A+": chg_a, "B+": chg_b}
                arm_rows.append(
                    dict(seed=s, condition=c_name, changed_weights=changes, score=td.memory_score(values))
                )
        mem_results[arm] = arm_rows

    crawl_gates = {arm: td.pilot(rows) for arm, rows in crawl_results.items()}
    mem_gates = {arm: td.memory_panel(rows, seeds=seeds) for arm, rows in mem_results.items()} if len(seeds) >= 6 else {}
    summary = {
        "crawl_gates": crawl_gates,
        "crawl_specific": bool(crawl_gates["intact"]["passed"] and not any(crawl_gates[a]["passed"] for a in td.SHUFFLES)),
        "memory_panels": mem_gates,
        "memory_specific": bool(mem_gates and mem_gates["intact"]["passed"] and not any(mem_gates[a]["passed"] for a in td.SHUFFLES)),
    }
    (out_dir / "track_d.json").write_text(json.dumps({"summary": summary, "crawl": crawl_results, "memory": mem_results}, indent=2) + "\n", encoding="utf-8")
    return summary

def _run_brain_only_stage(out_dir: Path, jobs: list[dict[str, Any]], cfg: dict[str, Any], workers: int) -> dict[str, Any]:
    import run_l1em_conditioning as cond  # noqa: E402

    p = cfg["parameters"]
    lcfg = cfg["learning"]
    out_dir.mkdir(parents=True, exist_ok=True)
    job_tuples = [(j["seed"], j["condition"]) for j in jobs]
    initargs = (
        cfg["fit_path"],
        lcfg["eta"],
        p["bg_hz"],
        p["bg_mv"],
        lcfg["da_threshold"],
        None,
        tuple(lcfg["odor_a"]),
        tuple(lcfg["odor_b"]),
    )
    with ProcessPoolExecutor(max_workers=workers, initializer=cond._setup, initargs=initargs) as pool:
        rows = list(pool.map(cond.run_seed, job_tuples))
    summary = {}
    for c in sorted({j["condition"] for j in jobs}):
        li = np.array([r["LI"] for r in rows if r["condition"] == c])
        summary[c] = {
            "LI_mean": round(float(li.mean()), 4),
            "LI_positive": int((li > 0).sum()),
            "LI_negative": int((li < 0).sum()),
            "n": int(li.size),
        }
    report = {"summary": summary, "runs": rows}
    (out_dir / "brain_only.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return summary


def _run_crawl_stage(out_dir: Path, jobs: list[dict[str, Any]], cfg: dict[str, Any], workers: int) -> dict[str, Any]:
    import run_brain_crawl as crawl  # noqa: E402
    import run_brain_odor_navigation as nav  # noqa: E402

    p = cfg["parameters"]
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_dir = out_dir / "crawl_traces"
    trace_dir.mkdir(parents=True, exist_ok=True)
    run_params = dict(p, trace_dir=str(trace_dir))
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=crawl._setup,
        initargs=(cfg["fit_path"], p["bg_hz"], p["bg_mv"], p["pdm_input_gain"]),
    ) as pool:
        rows = nav.run_jobs(pool, crawl.run_one, [(j["seed"], run_params) for j in jobs], out_dir / "crawl.json")
    summary = crawl.summarize(rows)
    (out_dir / "crawl.json").write_text(json.dumps({"summary": summary, "runs": rows}, indent=2) + "\n", encoding="utf-8")
    return summary


def _run_touch_stage(out_dir: Path, jobs: list[dict[str, Any]], cfg: dict[str, Any], workers: int) -> dict[str, Any]:
    import run_brain_odor_navigation as nav  # noqa: E402
    import run_brain_touch_mujoco as touch  # noqa: E402

    p = cfg["parameters"]
    out_dir.mkdir(parents=True, exist_ok=True)
    task_list = [
        (
            j["seed"],
            j["condition"],
            dict(
                p,
                duration_s=j["duration_s"],
                touch_at=j["touch_at"],
                touch_s=j["touch_s"],
                touch_hz=j["touch_hz"],
                backup_window_s=j["backup_window_s"],
                resume_window_s=j["resume_window_s"],
            ),
        )
        for j in jobs
    ]
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=touch._setup,
        initargs=(cfg["fit_path"], p["bg_hz"], p["bg_mv"], p["pdm_input_gain"]),
    ) as pool:
        rows = nav.run_jobs(pool, touch.run_one, task_list, out_dir / "touch.json")
    summary = touch.summarize(rows)
    (out_dir / "touch.json").write_text(json.dumps({"summary": summary, "runs": rows}, indent=2) + "\n", encoding="utf-8")
    return summary


def _run_chemo_stage(out_dir: Path, jobs: list[dict[str, Any]], cfg: dict[str, Any], workers: int) -> dict[str, Any]:
    import run_brain_chemotaxis as chemo  # noqa: E402
    import run_brain_odor_navigation as nav  # noqa: E402

    p = cfg["parameters"]
    out_dir.mkdir(parents=True, exist_ok=True)
    task_list = []
    for j in jobs:
        jp = copy.deepcopy(p)
        if j["gate_off"]:
            jp.setdefault("cast_overrides", {}).setdefault("cast_generator", {})["gate_current_a"] = 0.0
        jp.update(duration_s=j["duration_s"], gradient=j["gradient"], turn_gap_s=j["turn_gap_s"])
        task_list.append((j["seed"], j["bearing_deg"], jp))

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=chemo._setup,
        initargs=(cfg["fit_path"], p["bg_hz"], p["bg_mv"], p["pdm_input_gain"]),
    ) as pool:
        raw_rows = nav.run_jobs(pool, chemo.run_one, task_list, out_dir / "chemo.json")

    tagged = [dict(r, gate_off=j["gate_off"]) for j, r in zip(jobs, raw_rows)]
    active = [r for r in tagged if not r["gate_off"]]
    gate_off = [r for r in tagged if r["gate_off"]]
    by_sb = {(r["seed"], r["start_bearing_deg"]): r for r in active}
    gate_sb = {(r["seed"], r["start_bearing_deg"]): r for r in gate_off}
    active_seeds = sorted({int(r["seed"]) for r in active})
    eval_seeds = [s for s in (0, 1, 2, 3) if s in active_seeds] or active_seeds[:4]
    p1_seeds = [s for s in (0, 1) if s in active_seeds] or sorted({k[0] for k in gate_sb})[:2]
    s03 = [r for r in active if r["seed"] in eval_seeds]
    angled_s03 = [r for r in s03 if r["start_bearing_deg"] != 0.0]
    p1_keys = [k for k in by_sb if k in gate_sb and k[1] != 0.0 and k[0] in p1_seeds]
    summary = {
        "H1_ni_1s_mean_s03": round(float(np.mean([r["navigation_index_1s"] for r in s03])), 4) if s03 else None,
        "P1_vs_gate_off": [
            int(sum(by_sb[k]["navigation_index_1s"] > gate_sb[k]["navigation_index_1s"] for k in p1_keys)),
            len(p1_keys),
        ],
        "L1_lt45_s03_angled": [
            int(sum(r["late_abs_bearing_deg"] < 45.0 for r in angled_s03)),
            len(angled_s03),
        ],
        "bearing_180_lt45_all": [
            int(sum(r["late_abs_bearing_deg"] < 45.0 for r in active if r["start_bearing_deg"] == 180.0)),
            sum(1 for r in active if r["start_bearing_deg"] == 180.0),
        ],
        "by_bearing": chemo.summarize(active),
    }
    (out_dir / "chemo.json").write_text(json.dumps({"summary": summary, "runs": tagged}, indent=2) + "\n", encoding="utf-8")
    return summary


_PREF_STATE: dict[str, Any] = {}
_PREF_TRAIN_CACHE: dict[tuple[str, int, str, str], tuple[Any, int]] = {}


def _pref_setup(cfg: dict[str, Any]) -> None:
    import fit_l1em_celltype_scales as fit  # noqa: E402
    from oraclarva.brain_body import BrainContext  # noqa: E402
    import run_brain_odor_navigation as nav  # noqa: E402
    import run_l1em_conditioning as cond  # noqa: E402

    _PREF_TRAIN_CACHE.clear()
    p = cfg["parameters"]
    lcfg = cfg["learning"]
    ctx = BrainContext.load(cfg["fit_path"], p["bg_hz"], p["bg_mv"], {"PDM-DN": p["pdm_input_gain"]})
    cond._setup(
        cfg["fit_path"],
        lcfg["eta"],
        p["bg_hz"],
        p["bg_mv"],
        lcfg["da_threshold"],
        None,
        tuple(lcfg["odor_a"]),
        tuple(lcfg["odor_b"]),
    )
    with tarfile.open(fit.SNAPSHOT) as archive:
        raw = json.load(archive.extractfile("annotations_for_skeletons.json"))
    base = ctx.state["base"]
    left = set(base.ids(fit._members(raw, "mw left")).tolist())
    right = set(base.ids(fit._members(raw, "mw right")).tolist())
    a_ids = cond._S["odor_a"]
    b_ids = cond._S["odor_b"]
    _PREF_STATE.update(
        ctx=ctx,
        cond=cond,
        nav=nav,
        steer=nav.steering_groups(ctx),
        receptors={
            "A": (
                np.array([i for i in a_ids if i in left], dtype=np.int64),
                np.array([i for i in a_ids if i in right], dtype=np.int64),
            ),
            "B": (
                np.array([i for i in b_ids if i in left], dtype=np.int64),
                np.array([i for i in b_ids if i in right], dtype=np.int64),
            ),
        },
        cfg=cfg,
    )


def _pref_train_one(training: str, s: int, order: str, group: str) -> tuple[Any, int]:
    """Train (and cache) the frozen KC->MBON weights for a (training, seed, order, group) tuple."""
    key = (training, int(s), order, group)
    cached = _PREF_TRAIN_CACHE.get(key)
    if cached is not None:
        return cached

    from oraclarva.brain_sim import Plasticity, simulate  # noqa: E402

    st_mod = _PREF_STATE["cond"]._S
    ctx = _PREF_STATE["ctx"]
    lcfg = _PREF_STATE["cfg"]["learning"]

    net = ctx.network(s)
    kc, mbon, dan = st_mod["kc"], st_mod["mbon"], st_mod["dan"]
    links = net.contacts[dan][:, mbon].toarray()
    modulation = links / np.maximum(links.sum(axis=1, keepdims=True), 1.0)
    plastic = Plasticity(
        kc,
        mbon,
        dan,
        modulation,
        eta=lcfg["eta"],
        da_threshold=lcfg["da_threshold"],
        learn=training != "learning_off",
    )
    stripped = plastic.attach(net)
    reinforcer = st_mod["punish"] if training == "fictive_punishment" else st_mod["sugar"]
    reinf_rates = {int(i): 150.0 for i in sorted(reinforcer)}
    odor_a = {int(i): 150.0 for i in sorted(st_mod["odor_a"])}
    odor_b = {int(i): 150.0 for i in sorted(st_mod["odor_b"])}
    first_odor = odor_a if order[0] == "A" else odor_b
    second_odor = odor_b if order[0] == "A" else odor_a
    reinf_in_first = group[0] == order[0]
    reinf_window = (0.0, 2000.0) if reinf_in_first else (7000.0, 9000.0)

    for cycle in range(3):
        simulate(
            stripped,
            10000.0,
            first_odor,
            (0.0, 2000.0),
            seed=s * 100 + cycle,
            plasticity=plastic,
            extra_inputs=((reinf_rates, reinf_window), (second_odor, (7000.0, 9000.0))),
            background_hz=ctx.background_hz,
            background_weight_mv=ctx.background_mv,
        )
    plastic.learn = False
    trained = plastic.bake(stripped)
    changed_weights = int((trained.weights != net.weights).nnz)
    _PREF_TRAIN_CACHE[key] = (trained, changed_weights)
    return trained, changed_weights


def _pref_probe_one(trained: Any, changed_weights: int, job: dict[str, Any]) -> dict[str, Any]:
    ctx = _PREF_STATE["ctx"]
    nav = _PREF_STATE["nav"]
    cfg = _PREF_STATE["cfg"]
    p = cfg["parameters"]
    s = job["seed"]

    accel_bundle = cfg.get("native_accel_bundle")
    if accel_bundle:
        from export_mobile_accel import run_planar_probe  # noqa: E402

        left_orn, right_orn = _PREF_STATE["receptors"][job["probe_odor"]]
        res = run_planar_probe(
            Path(accel_bundle),
            s,
            trained,
            ctx.background_hz,
            ctx.background_mv,
            left_orn,
            right_orn,
            _PREF_STATE["steer"],
            ctx.groups,
            p,
            baseline=p["baseline"],
            gy=job["gradient_y_per_m"],
            duration_s=job["duration_s"],
        )
        return {
            **job,
            "displacement_y_um": float(res["displacement_y_um"]),
            "changed_weights": changed_weights,
            "pdm_dn_spikes": int(res["pdm_dn_spikes"]),
            "steering_dn_left": int(res["steering_dn_left"]),
            "steering_dn_right": int(res["steering_dn_right"]),
        }

    from oraclarva.brain_sim import BrainStepper  # noqa: E402
    from oraclarva.steering import PlanarLinearField  # noqa: E402

    larva, bridges = nav.make_larva({**p, "seed": s})
    loop = nav.BrainLoop(
        ctx,
        s,
        _PREF_STATE["steer"],
        p["orn_max_hz"],
        bridges,
        p.get("transducer_hz"),
        p.get("transducer_kw"),
    )
    loop.brain = BrainStepper(
        trained, seed=s, background_hz=ctx.background_hz, background_weight_mv=ctx.background_mv
    )
    loop.left_orn, loop.right_orn = _PREF_STATE["receptors"][job["probe_odor"]]
    field = PlanarLinearField(baseline=p["baseline"], gradient_y_per_m=job["gradient_y_per_m"])
    result = larva.run(
        field,
        posterior_touch=False,
        duration_s=job["duration_s"],
        record_trajectory_interval_s=None,
        descending_spike_source=loop.descending,
        steering_spike_source=loop.steering,
    )
    return {
        **job,
        "displacement_y_um": float(result.displacement_y_um),
        "changed_weights": changed_weights,
        "pdm_dn_spikes": int(loop.totals.get("gate", 0)),
        "steering_dn_left": int(loop.totals["left"]),
        "steering_dn_right": int(loop.totals["right"]),
    }


def _pref_run_one(job: dict[str, Any]) -> dict[str, Any]:
    trained, changed_weights = _pref_train_one(
        job["training"], job["seed"], job["order"], job["group"]
    )
    return _pref_probe_one(trained, changed_weights, job)


def _pref_run_group(group_jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    first = group_jobs[0]
    trained, changed_weights = _pref_train_one(
        first["training"], first["seed"], first["order"], first["group"]
    )
    return [_pref_probe_one(trained, changed_weights, job) for job in group_jobs]


def _run_preference_stage(
    out_dir: Path, jobs: list[dict[str, Any]], cfg: dict[str, Any], seeds: list[int], workers: int
) -> dict[str, Any]:
    from gradient_gap import contrast, summary as gap_summary  # noqa: E402

    workers = validate_workers(workers)
    out_dir.mkdir(parents=True, exist_ok=True)
    grouped_indices: dict[tuple[str, int, str, str], list[int]] = {}
    for idx, j in enumerate(jobs):
        key = (j["training"], int(j["seed"]), j["order"], j["group"])
        grouped_indices.setdefault(key, []).append(idx)
    grouped_jobs = [[jobs[i] for i in idxs] for idxs in grouped_indices.values()]

    rows: list[dict[str, Any] | None] = [None] * len(jobs)
    with ProcessPoolExecutor(max_workers=workers, initializer=_pref_setup, initargs=(cfg,)) as pool:
        for idxs, group_rows in zip(grouped_indices.values(), pool.map(_pref_run_group, grouped_jobs)):
            for idx, r in zip(idxs, group_rows):
                rows[idx] = r
    ordered_rows: list[dict[str, Any]] = [r for r in rows if r is not None]

    if len(seeds) == 6:
        seed_to_idx = {s: idx for idx, s in enumerate(seeds)}
        panel = np.full((2, 6, 2, 2, 2, 2), np.nan)
        for r in ordered_rows:
            if r["training"] == "learning_off":
                continue
            m = 0 if r["training"] == "paired" else 1
            i = 0 if r["order"] == "AB" else 1
            b = 0 if r["group"] == "A+" else 1
            a = 0 if r["probe_odor"] == "A" else 1
            j = 0 if r["gradient_y_per_m"] < 0 else 1
            panel[m, seed_to_idx[r["seed"]], i, b, a, j] = r["displacement_y_um"]
        scored = gap_summary(contrast(panel))
    else:
        scored = {"note": "Full 6-seed 4-contrast summary requires 6 seeds"}

    off_rows = [r for r in ordered_rows if r["training"] == "learning_off"]
    off_changed = max((r["changed_weights"] for r in off_rows), default=0)
    report = {"scored_4contrast": scored, "learning_off_max_changed_weights": off_changed, "runs": ordered_rows}
    (out_dir / "preference.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return {"scored_4contrast": scored, "learning_off_max_changed_weights": off_changed}


def _validate_native_accel(cfg: dict[str, Any]) -> None:
    p = cfg["parameters"]
    if p.get("transducer_hz") is None:
        raise ValueError("--native-accel requires OrnTransducer (transducer_hz != None)")
    if (p.get("transducer_kw") or {}).get("log_c0") is not None:
        raise ValueError("--native-accel supports only the linear OrnTransducer (log_c0 is None)")


def _prepare_native_accel(out_dir: Path, cfg: dict[str, Any], seeds: list[int]) -> Path:
    from export_mobile_accel import build_native_accel, export_static_bundle  # noqa: E402

    _validate_native_accel(cfg)
    build_native_accel()
    return export_static_bundle(out_dir / "_native_bundle", cfg["parameters"], seeds)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-id", required=True, help="Unique candidate output folder under candidates/")
    parser.add_argument("--config", default=None, help="JSON patch path or inline JSON string over Step 98")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(TRAINING_SEEDS))
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument(
        "--stage",
        nargs="+",
        choices=(*STAGES, "all"),
        default=["all"],
        help="Evaluation stages to plan or run",
    )
    parser.add_argument("--dry-run", action="store_true", help="Plan and validate only (0 simulations)")
    parser.add_argument(
        "--native-accel",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use 0.0 um-parity C++ KTVSBM acceleration for 20s preference/retention/track-d probes",
    )
    parser.add_argument(
        "--allow-unseen-preregistered",
        action="store_true",
        help="Unlock seeds > 5 ONLY when verified against --preregistration-doc in docs/",
    )
    parser.add_argument(
        "--preregistration-doc",
        type=Path,
        default=None,
        help="Path inside docs/ containing pre-registration for unseen seeds",
    )
    parser.add_argument(
        "--allow-custom-fit",
        action="store_true",
        help="Allow non-Step-98 fit JSON (still records verify_fit() status and SHA-256)",
    )
    parser.add_argument(
        "--allow-non-cpp-parity",
        action="store_true",
        help="Allow non-cpp_parity_ready parameters (for diagnostic ablation only)",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=CANDIDATES_ROOT,
        help="Root directory for candidate outputs",
    )
    args = parser.parse_args(argv)

    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("PYTHONHASHSEED=0 is required for deterministic evaluation")

    workers = validate_workers(args.workers)
    seeds = validate_seeds(
        args.seeds,
        allow_unseen_preregistered=args.allow_unseen_preregistered,
        prereg_doc=args.preregistration_doc,
        candidate_id=args.candidate_id,
    )
    stages = list(STAGES) if "all" in args.stage else list(dict.fromkeys(args.stage))
    patch = load_patch(args.config)
    cfg = resolve_candidate_config(
        patch,
        allow_custom_fit=args.allow_custom_fit,
        strict=not args.allow_non_cpp_parity,
    )
    accel_stages = ("preference", "retention", "track-d")
    if args.native_accel and any(st in stages for st in accel_stages):
        _validate_native_accel(cfg)
    jobs_by_stage = build_stage_jobs(stages, seeds, cfg)

    candidate_dir = args.out_root / args.candidate_id
    candidate_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = candidate_dir / "manifest.json"
    stage_seeds: dict[str, list[int]] = {}
    accum_stages: list[str] = list(stages)
    if not args.dry_run and manifest_path.is_file():
        try:
            prev_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if isinstance(prev_manifest, dict) and not prev_manifest.get("dry_run"):
                prev_stage_seeds = prev_manifest.get("stage_seeds")
                if isinstance(prev_stage_seeds, dict):
                    stage_seeds.update({str(k): [int(x) for x in v] for k, v in prev_stage_seeds.items()})
                elif isinstance(prev_manifest.get("stages"), list) and isinstance(prev_manifest.get("seeds"), list):
                    for pst in prev_manifest["stages"]:
                        stage_seeds[str(pst)] = [int(x) for x in prev_manifest["seeds"]]
                prev_stages = [str(x) for x in prev_manifest.get("stages", [])]
                accum_stages = list(dict.fromkeys([*prev_stages, *stages]))
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            pass
    for st in stages:
        stage_seeds[st] = list(seeds)
    core_seeds = sorted({s for st, ss in stage_seeds.items() if st != "touch" for s in ss})
    top_seeds = core_seeds if core_seeds else list(seeds)
    manifest = {
        "candidate_id": args.candidate_id,
        "dry_run": bool(args.dry_run),
        "native_accel": bool(args.native_accel),
        "seeds": top_seeds,
        "unseen_seeds_used": [s for s in top_seeds if s > 5],
        "stage_seeds": stage_seeds,
        "workers": workers,
        "stages": accum_stages,
        "fit": cfg["fit"],
        "fit_sha256": cfg["fit_sha256"],
        "fit_verified_step98": cfg["fit_verified_step98"],
        "cpp_parity_ready": cfg["cpp_parity_ready"],
        "exporter_issues": cfg["exporter_issues"],
        "research_baseline_compare": cfg["research_baseline_compare"],
        "parameter_diffs": cfg["parameter_diffs"],
        "learning": cfg["learning"],
        "parameters": cfg["parameters"],
        "job_counts": {k: len(v) for k, v in jobs_by_stage.items()},
        "total_jobs": sum(len(v) for v in jobs_by_stage.values()),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if args.dry_run:
        print(
            json.dumps(
                {
                    "status": "dry_run_ok",
                    "manifest": str(manifest_path),
                    "native_accel": bool(args.native_accel),
                    "fit_verified_step98": cfg["fit_verified_step98"],
                    "cpp_parity_ready": cfg["cpp_parity_ready"],
                    "research_baseline_compare": cfg["research_baseline_compare"],
                    "parameter_diffs": cfg["parameter_diffs"],
                    "job_counts": manifest["job_counts"],
                    "total_jobs": manifest["total_jobs"],
                },
                indent=2,
            )
        )
        return 0

    if args.native_accel and any(st in stages for st in accel_stages):
        cfg["native_accel_bundle"] = str(_prepare_native_accel(candidate_dir, cfg, seeds))

    summary_path = candidate_dir / "summary.json"
    results: dict[str, Any] = {}
    if summary_path.is_file():
        try:
            prev_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(prev_summary, dict):
                results.update(prev_summary)
        except (json.JSONDecodeError, OSError):
            pass
    if "brain-only" in stages:
        results["brain-only"] = _run_brain_only_stage(candidate_dir, jobs_by_stage["brain-only"], cfg, workers)
    if "crawl" in stages:
        results["crawl"] = _run_crawl_stage(candidate_dir, jobs_by_stage["crawl"], cfg, workers)
    if "touch" in stages:
        results["touch"] = _run_touch_stage(candidate_dir, jobs_by_stage["touch"], cfg, workers)
    if "chemo" in stages:
        results["chemo"] = _run_chemo_stage(candidate_dir, jobs_by_stage["chemo"], cfg, workers)
    if "preference" in stages:
        results["preference"] = _run_preference_stage(
            candidate_dir, jobs_by_stage["preference"], cfg, seeds, workers
        )
    if "retention" in stages:
        results["retention"] = _run_retention_stage(candidate_dir, cfg, seeds, workers)
    if "track-d" in stages:
        results["track-d"] = _run_track_d_stage(candidate_dir, cfg, seeds, workers)

    summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "completed", "summary": str(summary_path), "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
