#!/usr/bin/env python3
"""Offline M5 North Star verification gate and Step 98 baseline audit.

Strictly offline: reads archived or candidate JSON/NPZ artifacts without importing
or advancing MuJoCo or any C++ simulator.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STEP98_MANIFEST = ROOT / "data/validation/research_step98.json"
EXPECTED_STEP98_FIT_SHA256 = "e2e6a1d5bfa67529fd2a51561fb01141d22a071ed5ae662afb22f5f8a1954779"
SEGS = ("A6", "A5", "A4", "A3", "A2", "A1")
SHUFFLES = ("shuffle1", "shuffle2", "shuffle3")
PILOT_SEEDS = set(range(6))


def _load_research_baseline():
    path = ROOT / "src/oraclarva/research_baseline.py"
    spec = importlib.util.spec_from_file_location("oraclarva_research_baseline", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _differences(left: dict[str, Any], right: dict[str, Any], prefix: str = "") -> list[str]:
    diffs: list[str] = []
    for key in sorted(left.keys() | right.keys()):
        name = prefix + key
        if key not in left or key not in right:
            diffs.append(name)
        elif isinstance(left[key], dict) and isinstance(right[key], dict):
            diffs.extend(_differences(left[key], right[key], name + "."))
        elif json.dumps(left[key], sort_keys=True) != json.dumps(right[key], sort_keys=True):
            diffs.append(name)
    return diffs


def audit_step98_baseline(
    manifest_path: Path = STEP98_MANIFEST,
    *,
    root: Path = ROOT,
    candidate_params: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify frozen Step 98 baseline immutability and diff candidate configs."""
    if not manifest_path.is_file():
        return {
            "immutable": False,
            "reason": f"missing manifest: {manifest_path}",
            "manifest_sha256": None,
            "fit_sha256": None,
            "fit_file_verified": False,
            "param_diffs": {},
            "single_config_ok": False,
        }

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = sha256_file(manifest_path)
    fit_sha = manifest.get("fit_sha256")
    status_ok = manifest.get("status") == "experimental"
    fit_sha_ok = fit_sha == EXPECTED_STEP98_FIT_SHA256

    fit_rel = manifest.get("fit")
    fit_file_verified = False
    fit_file_ok = True
    if fit_rel:
        fit_path = Path(fit_rel) if Path(fit_rel).is_absolute() else root / fit_rel
        if fit_path.is_file():
            actual_fit_sha = sha256_file(fit_path)
            fit_file_verified = True
            fit_file_ok = actual_fit_sha == EXPECTED_STEP98_FIT_SHA256

    rb = _load_research_baseline()
    baseline_params = manifest.get("parameters", {})
    param_diffs: dict[str, list[str]] = {}
    config_signatures: set[str] = set()
    if candidate_params:
        for label, params in sorted(candidate_params.items()):
            # Strip explicitly allowed per-protocol keys before comparing.
            allowed = {"duration_s", "baseline", "gradient", "touch_onset_s", "seed", "condition", "trace_dir"}
            stripped = {k: v for k, v in params.items() if k not in allowed}
            base_stripped = {k: v for k, v in baseline_params.items() if k not in allowed}
            if manifest_path == STEP98_MANIFEST:
                diffs = rb.compare(
                    params,
                    protocol_keys=tuple(k for k in ("duration_s", "baseline", "gradient", "touch_onset_s", "seed", "condition") if k in params),
                )
            else:
                diffs = _differences(base_stripped, stripped)
            param_diffs[label] = diffs
            config_signatures.add(json.dumps(stripped, sort_keys=True))

    single_config_ok = len(config_signatures) <= 1
    immutable = bool(status_ok and fit_sha_ok and fit_file_ok)
    return {
        "immutable": immutable,
        "status": manifest.get("status"),
        "manifest_sha256": manifest_sha,
        "fit_sha256": fit_sha,
        "expected_fit_sha256": EXPECTED_STEP98_FIT_SHA256,
        "fit_file_verified": fit_file_verified,
        "fit_file_ok": fit_file_ok,
        "param_diffs": param_diffs,
        "single_config_ok": single_config_ok,
    }


def audit_track_a(crawl_data: dict[str, Any] | list[dict[str, Any]] | None, *, mode: str = "pilot") -> dict[str, Any]:
    """Evaluate Track A locomotion (crawl_v98 / Greaney L1 kinematics)."""
    if mode not in ("pilot", "final"):
        raise ValueError(f"Unknown mode: {mode}")
    contraction_lo = 41.0 if mode == "pilot" else 39.0
    contraction_hi = 54.0
    if crawl_data is None:
        return {
            "present": False,
            "mode": mode,
            "n": 0,
            "seeds": [],
            "stride_in_band": 0,
            "stride_required": 5,
            "stride_pass": False,
            "stride_median_um": None,
            "period_in_band": 0,
            "period_pass": False,
            "period_range_s": None,
            "contraction_pilot_in_band": 0,
            "contraction_pilot_pass": False,
            "contraction_final_in_band": 0,
            "contraction_final_pass": False,
            "contraction_band_pct": [contraction_lo, contraction_hi],
            "contraction_range_pct": None,
            "passed": False,
            "per_seed": [],
        }
    runs = crawl_data["runs"] if isinstance(crawl_data, dict) else crawl_data
    n = len(runs)

    strides_ok = 0
    periods_ok = 0
    pilot_contraction_ok = 0
    final_contraction_ok = 0
    stride_vals: list[float] = []
    period_vals: list[float] = []
    min_contractions: list[float] = []
    max_contractions: list[float] = []
    seeds: list[int] = []
    per_seed: list[dict[str, Any]] = []

    for r in runs:
        seed = r.get("seed")
        if seed is not None:
            seeds.append(int(seed))
        c = r.get("all_cycles")
        if not c:
            per_seed.append({"seed": seed, "cycles": 0, "stride_ok": False, "period_ok": False, "contraction_ok": False})
            continue
        stride = float(c["stride_um"])
        period = float(c["period_s"])
        cp = c["contraction_percent"]
        seg_vals = [float(cp[s]) for s in SEGS]
        s_ok = 140.0 <= stride <= 179.0
        p_ok = 3.75 <= period <= 6.12
        cp_pilot_ok = all(41.0 <= v <= 54.0 for v in seg_vals)
        cp_final_ok = all(39.0 <= v <= 54.0 for v in seg_vals)
        strides_ok += int(s_ok)
        periods_ok += int(p_ok)
        pilot_contraction_ok += int(cp_pilot_ok)
        final_contraction_ok += int(cp_final_ok)
        stride_vals.append(stride)
        period_vals.append(period)
        min_contractions.append(min(seg_vals))
        max_contractions.append(max(seg_vals))
        per_seed.append({
            "seed": seed,
            "cycles": int(c.get("cycles", 0)),
            "stride_um": stride,
            "period_s": period,
            "contraction_min_pct": min(seg_vals),
            "contraction_max_pct": max(seg_vals),
            "stride_ok": s_ok,
            "period_ok": p_ok,
            "contraction_pilot_ok": cp_pilot_ok,
            "contraction_final_ok": cp_final_ok,
        })

    required_strides = 5 if n == 6 else (max(1, math.ceil(5 * n / 6)) if n > 0 else 5)
    stride_pass = n >= 6 and strides_ok >= required_strides
    period_pass = n >= 6 and periods_ok == n
    contraction_pilot_pass = n >= 6 and pilot_contraction_ok == n
    contraction_final_pass = n >= 6 and final_contraction_ok == n
    active_contraction_pass = contraction_pilot_pass if mode == "pilot" else contraction_final_pass
    passed = bool(stride_pass and period_pass and active_contraction_pass)

    return {
        "mode": mode,
        "n": n,
        "seeds": sorted(seeds),
        "stride_in_band": strides_ok,
        "stride_required": required_strides,
        "stride_pass": stride_pass,
        "stride_median_um": float(np.median(stride_vals)) if stride_vals else None,
        "period_in_band": periods_ok,
        "period_pass": period_pass,
        "period_range_s": [min(period_vals), max(period_vals)] if period_vals else None,
        "contraction_pilot_in_band": pilot_contraction_ok,
        "contraction_pilot_pass": contraction_pilot_pass,
        "contraction_final_in_band": final_contraction_ok,
        "contraction_final_pass": contraction_final_pass,
        "contraction_band_pct": [contraction_lo, contraction_hi],
        "contraction_range_pct": [min(min_contractions), max(max_contractions)] if min_contractions else None,
        "passed": passed,
        "per_seed": per_seed,
    }


def _summarize_touch_runs(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[int]]:
    summary: dict[str, Any] = {}
    seeds: set[int] = set()
    for cond in ("spontaneous", "head_touch", "head_touch_mdn_lesion"):
        rs = [r for r in rows if r.get("condition") == cond]
        if not rs:
            continue
        for r in rs:
            if "seed" in r:
                seeds.add(int(r["seed"]))
        backups = sum(
            bool(r["backup"]) if "backup" in r else float(r["backup_displacement_um"]) < -20.0
            for r in rs
        )
        resumes = sum(
            bool(r["forward_resumes"])
            if "forward_resumes" in r
            else (float(r["backup_displacement_um"]) < -20.0 and float(r["resume_displacement_um"]) > 20.0)
            for r in rs
        )
        summary[cond] = {
            "n": len(rs),
            "backup_runs": int(backups),
            "forward_resumes_runs": int(resumes),
        }
    return summary, sorted(seeds)


def audit_track_b_touch(touch_data: dict[str, Any] | list[dict[str, Any]], *, mode: str = "pilot") -> dict[str, Any]:
    """Evaluate Track B Touch (touch_v5): 6-seed pilot (non-binding) + 10-seed final."""
    if mode not in ("pilot", "final"):
        raise ValueError(f"Unknown mode: {mode}")
    seeds: list[int] = []
    if isinstance(touch_data, list):
        summary, seeds = _summarize_touch_runs(touch_data)
    elif "runs" in touch_data and isinstance(touch_data["runs"], list):
        summary, seeds = _summarize_touch_runs(touch_data["runs"])
    else:
        summary = touch_data
        if "seeds" in touch_data:
            seeds = sorted(int(s) for s in touch_data["seeds"])

    ht = summary.get("head_touch", {})
    sp = summary.get("spontaneous", {})
    mdn = summary.get("head_touch_mdn_lesion", {})

    n_ht = int(ht.get("n", 0))
    n_sp = int(sp.get("n", 0))
    n_mdn = int(mdn.get("n", 0))
    complete_counts = {n_ht, n_sp, n_mdn}

    ht_backup = int(ht.get("backup_runs", 0))
    ht_resume = int(ht.get("forward_resumes_runs", 0))
    sp_backup = int(sp.get("backup_runs", 0))
    mdn_backup = int(mdn.get("backup_runs", 0))

    has_all_conditions = bool(ht and sp and mdn)
    is_final_n = has_all_conditions and min(n_ht, n_sp, n_mdn) >= 10
    is_pilot_n = has_all_conditions and complete_counts == {6}

    if is_final_n:
        min_req = math.ceil(0.5 * min(n_ht, n_sp, n_mdn))
        max_fp = math.floor(0.2 * min(n_ht, n_sp, n_mdn))
        final_passed = bool(
            ht_backup >= min_req
            and ht_resume >= min_req
            and sp_backup <= max_fp
            and mdn_backup <= max_fp
        )
    else:
        final_passed = False

    # 6-seed pilot is strictly non-binding for final pass, but reports proportional 50%/20% signal.
    pilot_ratio_ok = bool(
        is_pilot_n
        and ht_backup >= 3
        and ht_resume >= 3
        and sp_backup <= 1
        and mdn_backup <= 1
    )

    binding = bool(mode == "final")
    passed = final_passed if binding else pilot_ratio_ok

    return {
        "mode": mode,
        "binding": binding,
        "seeds": seeds,
        "n_by_condition": {"head_touch": n_ht, "spontaneous": n_sp, "head_touch_mdn_lesion": n_mdn},
        "head_touch_backup": ht_backup,
        "head_touch_resume": ht_resume,
        "spontaneous_backup": sp_backup,
        "mdn_lesion_backup": mdn_backup,
        "pilot_ratio_ok": pilot_ratio_ok,
        "final_passed": final_passed,
        "passed": passed,
    }


def _is_chemo_gate_off(row: dict[str, Any]) -> bool:
    if "kind" in row:
        return row["kind"] == "gate_off"
    return bool(row.get("gate_off", False))


def audit_track_b_chemo(chemo_data: dict[str, Any], *, mode: str = "pilot") -> dict[str, Any]:
    """Evaluate Track B Chemotaxis (step 39): H1 > 0.15, P1 >= 5/6, L1 >= 9/12; seeds 4-5 separate."""
    seeds_seen: list[int] = []
    if "runs" in chemo_data:
        chemo_rows = [r for r in chemo_data["runs"] if not _is_chemo_gate_off(r)]
        gate_rows = chemo_data.get("gate_off") or [r for r in chemo_data["runs"] if _is_chemo_gate_off(r)]
        all_chemo_seeds = sorted({int(r["seed"]) for r in chemo_rows})
        seeds_seen = sorted({int(r["seed"]) for r in chemo_rows} | {int(r["seed"]) for r in gate_rows})
        if all(s <= 5 for s in all_chemo_seeds):
            main_seeds = {0, 1, 2, 3}
            p1_seeds = {0, 1}
            extra_seeds = {s for s in all_chemo_seeds if s >= 4}
        else:
            main_seeds = set(all_chemo_seeds[:4])
            p1_seeds = set(all_chemo_seeds[:2])
            extra_seeds = set(all_chemo_seeds[4:])

        chem_map = {
            (int(r["seed"]), float(r["start_bearing_deg"])): r
            for r in chemo_rows
            if int(r["seed"]) in main_seeds
        }
        gate_map = {
            (int(r["seed"]), float(r["start_bearing_deg"])): r
            for r in gate_rows
            if int(r["seed"]) in p1_seeds
        }
        paired_keys = [k for k in chem_map if k in gate_map and k[1] != 0.0]
        angled_rows = [r for (_, b), r in chem_map.items() if b != 0.0]
        h1 = float(np.mean([r["navigation_index_1s"] for r in chem_map.values()])) if chem_map else None
        p1 = sum(chem_map[k]["navigation_index_1s"] > gate_map[k]["navigation_index_1s"] for k in paired_keys)
        l1 = sum(float(r["late_abs_bearing_deg"]) < 45.0 for r in angled_rows)
        n = len(chem_map)
        pairs = len(paired_keys)
        angled = len(angled_rows)

        extra_rows = [r for r in chemo_rows if int(r["seed"]) in extra_seeds]
    elif "step39_gates" in chemo_data:
        sg = chemo_data["step39_gates"]
        h1 = sg.get("H1_ni_1s_mean")
        n = int(sg.get("H1_n", 0))
        p1 = int(sg.get("P1_gate_beats_off", 0))
        pairs = int(sg.get("P1_pairs", 0))
        l1 = int(sg.get("L1_late_bearing_lt45", 0))
        angled = int(sg.get("L1_angled", 0))
        extra_rows = chemo_data.get("chemo_extra", [])
        seeds_seen = sorted({0, 1, 2, 3} | {int(r["seed"]) for r in extra_rows if "seed" in r})
    else:
        c = chemo_data.get("chemo", chemo_data)
        h1 = c.get("h1")
        n = int(c.get("n", 0))
        p1 = int(c.get("p1", 0))
        pairs = int(c.get("pairs", 0))
        l1 = int(c.get("l1", 0))
        angled = int(c.get("angled", 0))
        extra_rows = chemo_data.get("chemo_extra", [])
        seeds_seen = sorted({0, 1, 2, 3} | {int(r["seed"]) for r in extra_rows if "seed" in r})

    complete = (n == 16 and pairs == 6 and angled == 12 and h1 is not None)
    h1_pass = bool(h1 is not None and h1 > 0.15)
    p1_pass = bool(pairs == 6 and p1 >= 5)
    l1_pass = bool(angled == 12 and l1 >= 9)
    passed = bool(complete and h1_pass and p1_pass and l1_pass)

    extra_summary = None
    if extra_rows:
        extra_angled = [r for r in extra_rows if float(r.get("start_bearing_deg", 0.0)) != 0.0]
        extra_summary = {
            "n": len(extra_rows),
            "seeds": sorted({int(r["seed"]) for r in extra_rows}),
            "h1": float(np.mean([r["navigation_index_1s"] for r in extra_rows])),
            "l1": sum(float(r["late_abs_bearing_deg"]) < 45.0 for r in extra_angled),
            "angled": len(extra_angled),
        }

    return {
        "mode": mode,
        "seeds": seeds_seen,
        "n": n,
        "h1": h1,
        "h1_pass": h1_pass,
        "p1": p1,
        "pairs": pairs,
        "p1_pass": p1_pass,
        "l1": l1,
        "angled": angled,
        "l1_pass": l1_pass,
        "complete": complete,
        "passed": passed,
        "extra_seeds_separate": extra_summary,
    }


def _contrast_from_panel(panel: np.ndarray) -> np.ndarray:
    """Exact replica of tools/gradient_gap.py::contrast without importing MuJoCo."""
    if panel.shape != (2, 6, 2, 2, 2, 2) or not np.isfinite(panel).all():
        raise ValueError("expected complete 192-trial panel (2, 6, 2, 2, 2, 2)")
    result = np.zeros((2, 6, 2))
    for m, s, i, b, a, j in np.ndindex(panel.shape):
        sign = (-1 if m else 1) * (1 if a == b else -1) * (1 if j else -1)
        result[m, s, a] += sign * panel[m, s, i, b, a, j] / 2.0
    return result


def _extract_learning_off(off_data: Any) -> dict[str, Any]:
    if off_data is None:
        return {"present": False, "exact_zero_contrast": False, "zero_changed_weights": False, "weights_checked": False, "n": 0}

    contrasts: list[float] = []
    changed_weights: list[int] = []
    seeds: list[int] = []

    if isinstance(off_data, dict) and "seeds" in off_data:
        for s, row in sorted(off_data["seeds"].items(), key=lambda kv: int(kv[0])):
            seeds.append(int(s))
            contrasts.append(float(row["m4_um"]))
            if "changed_weights" in row:
                cw = row["changed_weights"]
                if isinstance(cw, dict):
                    changed_weights.extend(int(v) for v in cw.values())
                else:
                    changed_weights.append(int(cw))
    elif isinstance(off_data, dict) and "runs" in off_data:
        for r in off_data["runs"]:
            if "seed" in r:
                seeds.append(int(r["seed"]))
            if "score" in r and isinstance(r["score"], dict):
                contrasts.extend([float(r["score"]["A"]), float(r["score"]["B"])])
            elif "m4_um" in r:
                contrasts.append(float(r["m4_um"]))
            if "changed_weights" in r:
                cw = r["changed_weights"]
                if isinstance(cw, dict):
                    changed_weights.extend(int(v) for v in cw.values())
                else:
                    changed_weights.append(int(cw))
    elif isinstance(off_data, list):
        for r in off_data:
            if "seed" in r:
                seeds.append(int(r["seed"]))
            if "score" in r and isinstance(r["score"], dict):
                contrasts.extend([float(r["score"]["A"]), float(r["score"]["B"])])
            elif "m4_um" in r:
                contrasts.append(float(r["m4_um"]))
            if "changed_weights" in r:
                cw = r["changed_weights"]
                if isinstance(cw, dict):
                    changed_weights.extend(int(v) for v in cw.values())
                else:
                    changed_weights.append(int(cw))

    n_seeds = len(set(seeds)) if seeds else len(contrasts)
    exact_zero = len(contrasts) >= 6 and all(v == 0.0 for v in contrasts)
    weights_checked = len(changed_weights) > 0
    zero_weights = weights_checked and all(w == 0 for w in changed_weights)
    return {
        "present": True,
        "n_seeds": n_seeds,
        "seeds": sorted(set(seeds)),
        "exact_zero_contrast": exact_zero,
        "zero_changed_weights": zero_weights,
        "weights_checked": weights_checked,
        "max_abs_contrast_um": max((abs(v) for v in contrasts), default=None),
        "max_changed_weights": max(changed_weights, default=None),
    }


def audit_track_b_preference(
    pref_data: dict[str, Any] | np.ndarray | None,
    *,
    learning_off_data: Any = None,
    require_weight_check: bool = True,
) -> dict[str, Any]:
    """Evaluate Track B Learned Preference (gradient_gap 4-contrast + learning_off)."""
    if pref_data is None:
        off = _extract_learning_off(learning_off_data)
        return {
            "present": False,
            "joint": 0,
            "means_um": [[0.0, 0.0], [0.0, 0.0]],
            "positive_counts": [[0, 0], [0, 0]],
            "reward_both": 0,
            "reward_ok": False,
            "punishment_both": 0,
            "punishment_ok": False,
            "four_contrast_supported": False,
            "learning_off": off,
            "learning_off_ok": False,
            "passed": False,
        }
    if isinstance(pref_data, np.ndarray):
        v = _contrast_from_panel(pref_data)
    elif isinstance(pref_data, dict) and "center" in pref_data and "paired" in pref_data["center"]:
        v = np.asarray(pref_data["center"]["paired"]["seed"], dtype=float)
    elif isinstance(pref_data, dict) and "scored_4contrast" in pref_data:
        s4 = pref_data["scored_4contrast"]
        if isinstance(s4, dict) and "seed" in s4:
            v = np.asarray(s4["seed"], dtype=float)
        else:
            off = _extract_learning_off(learning_off_data)
            return {
                "present": True,
                "incomplete": True,
                "joint": 0,
                "means_um": [[0.0, 0.0], [0.0, 0.0]],
                "positive_counts": [[0, 0], [0, 0]],
                "reward_both": 0,
                "reward_ok": False,
                "punishment_both": 0,
                "punishment_ok": False,
                "four_contrast_supported": False,
                "learning_off": off,
                "learning_off_ok": False,
                "passed": False,
            }
    elif isinstance(pref_data, dict) and "arms" in pref_data:
        v = np.asarray([arm["seed"] for arm in pref_data["arms"]], dtype=float)
    elif isinstance(pref_data, dict) and "seed" in pref_data:
        v = np.asarray(pref_data["seed"], dtype=float)
    else:
        raise ValueError("Unsupported learned preference payload")

    if v.shape != (2, 6, 2) or not np.isfinite(v).all():
        raise ValueError(f"Expected (2, 6, 2) finite contrast array, got {v.shape}")

    means = v.mean(axis=1)  # (2, 2): [reward/punishment, odor A/B]
    pos_counts = (v > 0).sum(axis=1)  # (2, 2)
    reward_both = int((v[0] > 0).all(axis=1).sum())
    punish_both = int((v[1] > 0).all(axis=1).sum())  # already sign-inverted in contrast()
    joint = int((v > 0).all(axis=(0, 2)).sum())
    four_contrast_supported = bool(joint >= 5 and (means > 0).all())

    reward_ok = bool(reward_both >= 5 and (means[0] > 0).all())
    punishment_ok = bool(punish_both >= 5 and (means[1] > 0).all())

    off = _extract_learning_off(learning_off_data)
    off_ok = bool(off["exact_zero_contrast"] and (off["zero_changed_weights"] if require_weight_check else (off["zero_changed_weights"] or not off["weights_checked"])))

    passed = bool(four_contrast_supported and reward_ok and punishment_ok and off_ok)
    return {
        "joint": joint,
        "means_um": means.tolist(),
        "positive_counts": pos_counts.tolist(),
        "reward_both": reward_both,
        "reward_ok": reward_ok,
        "punishment_both": punish_both,
        "punishment_ok": punishment_ok,
        "four_contrast_supported": four_contrast_supported,
        "learning_off": off,
        "learning_off_ok": off_ok,
        "passed": passed,
    }


def audit_track_b_memory(
    motion_score: dict[str, Any] | None,
    *,
    neural_score: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate Track B Memory Stages (score_retention_motion + score_matched_retention)."""
    if motion_score is None:
        return {
            "present": False,
            "terminal_both": 0,
            "terminal_mean_um": [0.0, 0.0],
            "terminal_positive": [0, 0],
            "terminal_passed": False,
            "stages": None,
            "neural": None,
            "passed": False,
        }
    if "retrained_minus_no_sugar_mean" in motion_score and "both" not in motion_score and "center" not in motion_score:
        both = int(motion_score["both_odors_positive"])
        mean_vals = [float(x) for x in motion_score["retrained_minus_no_sugar_mean"]]
        positive_vals = [int(x) for x in motion_score.get("positive_by_odor", [0, 0])]
        n_seeds = int(motion_score.get("n_seeds", 6))
        req = 5 if n_seeds == 6 else max(1, math.ceil(5 * n_seeds / 6))
        terminal_passed = bool(n_seeds >= 6 and both >= req and all(m > 0.0 for m in mean_vals))
        center: dict[str, Any] = {"both": both, "mean": mean_vals, "positive": positive_vals}
    else:
        center = motion_score.get("center", motion_score)
        both = int(center["both"])
        mean_vals = [float(x) for x in center["mean"]]
        terminal_passed = bool(both >= 5 and all(m > 0.0 for m in mean_vals))

    stages = motion_score.get("stages")
    stages_detail: dict[str, Any] | None = None
    stages_passed = False
    if stages is not None:
        seed_d = stages["seed"]
        mean_d = stages["mean"]
        init_arr = np.asarray(seed_d["initial"], dtype=float)
        init_pos = [int((init_arr[:, i] > 0).sum()) for i in range(2)]
        init_ok = all(p >= 5 for p in init_pos) and all(float(m) > 0.0 for m in mean_d["initial"])

        ext_counts = [int(x) for x in stages["extinction"]]
        ext_ok = all(c >= 5 for c in ext_counts) and all(float(m) > 0.0 for m in mean_d["shrink"])

        reacq_counts = [int(x) for x in stages["reacquisition"]]
        reacq_ok = (
            all(c >= 5 for c in reacq_counts)
            and all(float(m) > 0.0 for m in mean_d["gain"])
            and all(float(m) > 0.0 for m in mean_d["retrained"])
        )
        stages_passed = bool(init_ok and ext_ok and reacq_ok and all(stages.get("supported", [False, False])))
        stages_detail = {
            "initial_positive": init_pos,
            "initial_mean": [float(m) for m in mean_d["initial"]],
            "initial_ok": init_ok,
            "extinction_counts": ext_counts,
            "shrink_mean": [float(m) for m in mean_d["shrink"]],
            "extinction_ok": ext_ok,
            "reacquisition_counts": reacq_counts,
            "gain_mean": [float(m) for m in mean_d["gain"]],
            "retrained_mean": [float(m) for m in mean_d["retrained"]],
            "relearning_ok": reacq_ok,
            "supported": list(stages.get("supported", [False, False])),
            "passed": stages_passed,
        }

    neural_detail: dict[str, Any] | None = None
    neural_passed = True
    if neural_score is not None:
        comb = neural_score["combined"]["both"]
        tests = comb["tests"]
        sugar = comb["sugar"]
        required_tests = ("trained", "retained", "vs_retained", "vs_rest", "reacquired", "gain")
        test_results = {k: bool(tests[k]["passed"]) for k in required_tests}
        off_vals = neural_score.get("learning_off")
        neural_off_ok = True if off_vals is None else all(float(x) == 0.0 for x in off_vals)
        neural_passed = bool(all(test_results.values()) and sugar["passed"] and neural_off_ok)
        neural_detail = {
            "combined_tests": test_results,
            "combined_sugar_passed": bool(sugar["passed"]),
            "combined_sugar_positive": int(sugar["positive"]),
            "combined_sugar_mean": float(sugar["mean"]),
            "learning_off_ok": neural_off_ok,
            "passed": neural_passed,
        }

    passed = bool(terminal_passed and stages_passed and neural_passed)
    return {
        "terminal_both": both,
        "terminal_mean_um": mean_vals,
        "terminal_positive": [int(x) for x in center.get("positive", [0, 0])],
        "terminal_passed": terminal_passed,
        "stages": stages_detail,
        "neural": neural_detail,
        "passed": passed,
    }


def _extract_pacing_metrics(pacing: dict[str, Any]) -> dict[str, Any]:
    if "wall_s_per_sim_s" in pacing and "ms_per_tick" in pacing:
        wall_per_sim = float(pacing["wall_s_per_sim_s"])
        ms_per_tick = float(pacing["ms_per_tick"])
        missed = int(pacing.get("missed_slots", pacing.get("dropped_slots", 0)))
        device_verified = bool(pacing.get("device_verified", False))
    elif "wall_s_per_sim_s" in pacing and "over_batch_budget" in pacing:
        wall_per_sim = float(pacing["wall_s_per_sim_s"])
        ms_per_tick = float(pacing.get("ms_per_tick", wall_per_sim))
        missed = int(pacing.get("missed_slots", pacing.get("over_batch_budget", 0)))
        device_verified = bool(pacing.get("device_verified", False))
    elif "wall_ns" in pacing and "duration_ms" in pacing and "latency_ns" in pacing:
        dur_ms = float(pacing["duration_ms"])
        wall_per_sim = float(pacing["wall_ns"]) / (dur_ms * 1e6) if dur_ms > 0 else float("inf")
        ms_per_tick = wall_per_sim
        batch_ns = float(pacing.get("batch_ms", 10)) * 1e6
        missed = int(pacing.get("missed_slots", sum(1 for v in pacing["latency_ns"] if float(v) > batch_ns)))
        device_verified = bool(pacing.get("device_verified", False))
    elif "wall_seconds" in pacing and "ticks" in pacing:
        ticks = int(pacing["ticks"])
        sim_s = ticks / 1000.0
        wall_per_sim = float(pacing["wall_seconds"]) / sim_s if sim_s > 0 else float("inf")
        if "adapter_ns" in pacing and "jni" in pacing["adapter_ns"]:
            ms_per_tick = (float(pacing["adapter_ns"]["jni"]) / 1e6) / ticks
        elif "wall_ns" in pacing and "display" in pacing["wall_ns"]:
            ms_per_tick = (float(pacing["wall_ns"]["display"]) / 1e6) / ticks
        else:
            ms_per_tick = wall_per_sim
        missed = int(pacing.get("missed_slots", 0))
        device_verified = bool(pacing.get("device_verified", False))
    elif "summary" in pacing and "advance" in pacing["summary"]:
        s = pacing["summary"]
        warmup = int(pacing.get("warmup_ms", 2000))
        total_samples = len(pacing.get("measurements", {}).get("advance", [])) or 20000
        steady_ticks = max(1, total_samples - warmup)
        adv_ms = float(s["advance"]["total_ms"])
        ms_per_tick = adv_ms / steady_ticks
        wall_per_sim = 1.0 / float(s["jni_realtime"]) if s.get("jni_realtime") else ms_per_tick
        missed = int(pacing.get("missed_slots", 0))
        device_verified = bool(pacing.get("device_verified", False))
    else:
        raise ValueError("Unsupported Track C pacing payload")

    return {
        "wall_s_per_sim_s": wall_per_sim,
        "ms_per_tick": ms_per_tick,
        "missed_slots": missed,
        "device_verified": device_verified,
        "realtime_ok": bool(wall_per_sim <= 1.0 and ms_per_tick <= 0.600 and missed == 0),
    }


def audit_track_c(
    pacing_reports: list[dict[str, Any]] | dict[str, Any],
    parity_reports: list[dict[str, Any]] | dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Evaluate Track C mobile real-time budget & 120 s 0-um / exact-event parity."""
    pacing_list = pacing_reports if isinstance(pacing_reports, list) else [pacing_reports]
    if not pacing_list:
        realtime_summary = {
            "runs": [],
            "worst_wall_s_per_sim_s": None,
            "worst_ms_per_tick": None,
            "max_missed_slots": None,
            "device_verified": False,
            "realtime_ok": False,
        }
    else:
        parsed = [_extract_pacing_metrics(p) for p in pacing_list]
        realtime_summary = {
            "runs": parsed,
            "worst_wall_s_per_sim_s": max(r["wall_s_per_sim_s"] for r in parsed),
            "worst_ms_per_tick": max(r["ms_per_tick"] for r in parsed),
            "max_missed_slots": max(r["missed_slots"] for r in parsed),
            "device_verified": any(r["device_verified"] for r in parsed),
            "realtime_ok": all(r["realtime_ok"] for r in parsed),
        }

    if isinstance(parity_reports, dict):
        items = list(parity_reports.items())
    else:
        items = list(enumerate(parity_reports))

    exact_count = 0
    max_errors: list[float] = []
    parity_details: list[dict[str, Any]] = []
    for key, p in items:
        steps = int(p.get("steps", 0))
        max_err = float(p.get("max_error_um", float("inf")))
        pose_ms = p.get("first_pose_ms")
        event_ms = p.get("first_event_ms")
        mismatched = p.get("mismatched_channels") or {}
        exact = bool(
            p.get("exact") is True
            and steps == 120000
            and max_err == 0.0
            and pose_ms is None
            and event_ms is None
            and len(mismatched) == 0
        )
        exact_count += int(exact)
        if math.isfinite(max_err):
            max_errors.append(max_err)
        parity_details.append({"id": key, "steps": steps, "max_error_um": max_err, "exact": exact})

    parity_ok = bool(len(items) == 6 and exact_count == 6)
    passed = bool(realtime_summary["realtime_ok"] and parity_ok)
    return {
        "realtime": realtime_summary,
        "parity": {
            "checked": len(items),
            "exact_count": exact_count,
            "max_error_um": max(max_errors, default=None),
            "parity_ok": parity_ok,
            "details": parity_details,
        },
        "device_verified": realtime_summary["device_verified"],
        "passed": passed,
    }


def audit_track_d(
    *,
    intact_crawl: dict[str, Any] | None = None,
    shuffle_crawls: dict[str, dict[str, Any]] | None = None,
    memory_panels: dict[str, Any] | None = None,
    section9: dict[str, Any] | None = None,
    mode: str = "pilot",
) -> dict[str, Any]:
    """Evaluate Track D connectome specificity (crawl + memory) and §9 tracking."""
    # 1. Crawl specificity
    intact_res = audit_track_a(intact_crawl, mode=mode) if intact_crawl is not None else {"passed": False, "n": 0}
    shuffle_crawls = shuffle_crawls or {}
    shuffle_res: dict[str, Any] = {}
    all_shuffles_present_and_fail = True
    for arm in SHUFFLES:
        if arm not in shuffle_crawls or shuffle_crawls[arm] is None:
            shuffle_res[arm] = {"present": False, "n": 0, "passed": None}
            all_shuffles_present_and_fail = False
        else:
            r = audit_track_a(shuffle_crawls[arm], mode=mode)
            complete = r["n"] >= 6
            shuffle_res[arm] = {"present": True, "n": r["n"], "complete": complete, "passed": r["passed"]}
            if not complete or r["passed"]:
                all_shuffles_present_and_fail = False

    crawl_specificity_passed = bool(intact_res["passed"] and all_shuffles_present_and_fail)

    # 2. Memory specificity (576 trials across intact + shuffle1..3)
    panels_dict = (memory_panels or {}).get("panels", memory_panels or {})
    mem_arm_status: dict[str, Any] = {}
    intact_mem_ok = False
    all_shuffle_mem_fail = True
    learning_off_zero = True

    for arm in ("intact", *SHUFFLES):
        p = panels_dict.get(arm)
        if not p:
            mem_arm_status[arm] = {"present": False, "passed": False}
            if arm == "intact":
                intact_mem_ok = False
            else:
                all_shuffle_mem_fail = False
            continue

        paired = [float(x) for x in p["paired"]]
        gaps = [float(x) for x in p["paired_minus_unpaired"]]
        n_arm_seeds = len(paired)
        req_pos = 5 if n_arm_seeds == 6 else max(1, math.ceil(5 * n_arm_seeds / 6))
        off_vals = p.get("learning_off")
        off_cw = p.get("learning_off_changed_weights")
        arm_off_ok = True
        if off_vals is not None:
            arm_off_ok = len(off_vals) == n_arm_seeds and all(float(x) == 0.0 for x in off_vals)
        if off_cw is not None:
            arm_off_ok = arm_off_ok and all(int(w) == 0 for w in off_cw)
        learning_off_zero = learning_off_zero and arm_off_ok

        arm_passed = (
            n_arm_seeds >= 6
            and len(gaps) == n_arm_seeds
            and sum(x > 0.0 for x in paired) >= req_pos
            and sum(paired) > 0.0
            and sum(x > 0.0 for x in gaps) >= req_pos
            and sum(gaps) > 0.0
            and arm_off_ok
        )
        mem_arm_status[arm] = {
            "present": True,
            "paired_positive": sum(x > 0.0 for x in paired),
            "paired_mean": float(np.mean(paired)),
            "gap_positive": sum(x > 0.0 for x in gaps),
            "gap_mean": float(np.mean(gaps)),
            "learning_off_ok": arm_off_ok,
            "passed": arm_passed,
        }
        if arm == "intact":
            intact_mem_ok = arm_passed
        elif arm_passed:
            all_shuffle_mem_fail = False

    learning_specificity_passed = bool(intact_mem_ok and all_shuffle_mem_fail and learning_off_zero)

    # 3. Section 9 tracking
    s9 = section9 or {}
    freq = s9.get("forward_wave_freq_hz")
    no_prog = bool(s9.get("no_explicit_wave_programming", False))
    opto = s9.get("optogenetic_match_pct")
    chemo_ratio = s9.get("chemotaxis_time_ratio_vs_real")
    s9_checks = {
        "forward_wave_0_5_to_1_5_hz_emergent": bool(freq is not None and 0.5 <= float(freq) <= 1.5 and no_prog),
        "optogenetic_match_gt_80_pct": bool(opto is not None and float(opto) > 80.0),
        "chemotaxis_time_le_2x_real": bool(chemo_ratio is not None and float(chemo_ratio) <= 2.0),
        "circuit_signatures_verified": bool(s9.get("circuit_signatures_verified", False)),
        "multi_behavior_and_3_predictions": bool(s9.get("multi_behavior_and_3_predictions", False)),
    }

    return {
        "crawl_specificity": {
            "intact_passed": bool(intact_res["passed"]),
            "shuffles": shuffle_res,
            "passed": crawl_specificity_passed,
        },
        "learning_specificity": {
            "arms": mem_arm_status,
            "learning_off_zero": learning_off_zero,
            "passed": learning_specificity_passed,
        },
        "section9": {
            "items": s9_checks,
            "fulfilled": sum(s9_checks.values()),
            "total": len(s9_checks),
        },
        "passed": bool(crawl_specificity_passed and learning_specificity_passed),
    }


def check_unseen_seed_lock(
    observed_seeds: set[int] | list[int],
    *,
    mode: str,
    pilot_readiness: float,
    track_d_passed: bool,
    preregistered: bool,
) -> dict[str, Any]:
    """Enforce unseen-seed governance: seeds > 5 stay locked until >= 80% pilot & preregistration."""
    seeds = sorted({int(s) for s in observed_seeds})
    unseen = [s for s in seeds if s > 5]
    has_unseen = len(unseen) > 0
    pilot_gate_met = pilot_readiness >= 0.80 and track_d_passed

    if mode == "pilot":
        lock_ok = not has_unseen
        reason = "unseen seeds (>5) prohibited in pilot mode" if has_unseen else "training seeds 0-5 only"
    else:
        if has_unseen:
            lock_ok = bool(pilot_gate_met and preregistered)
            reason = (
                "unseen seeds unlocked with >=80% pilot gate, Track D pass, and preregistration"
                if lock_ok
                else "unseen seeds (>5) used without >=80% pilot gate + Track D pass + preregistration"
            )
        else:
            lock_ok = True
            reason = "no unseen seeds (>5) observed yet"

    return {
        "observed_seeds": seeds,
        "unseen_seeds": unseen,
        "preregistered": bool(preregistered),
        "pilot_gate_met_for_unlock": bool(pilot_gate_met),
        "lock_ok": lock_ok,
        "reason": reason,
    }


def evaluate_all(
    *,
    mode: str = "pilot",
    manifest_path: Path = STEP98_MANIFEST,
    root: Path = ROOT,
    candidate_params: dict[str, dict[str, Any]] | None = None,
    track_a_data: dict[str, Any] | list[dict[str, Any]] | None,
    touch_data: dict[str, Any] | list[dict[str, Any]],
    chemo_data: dict[str, Any],
    pref_data: dict[str, Any] | np.ndarray | None,
    learning_off_data: Any = None,
    require_weight_check: bool = True,
    memory_motion_data: dict[str, Any] | None,
    memory_neural_data: dict[str, Any] | None = None,
    track_c_pacing: list[dict[str, Any]] | dict[str, Any],
    track_c_parity: list[dict[str, Any]] | dict[int, dict[str, Any]],
    track_d_intact_crawl: dict[str, Any] | list[dict[str, Any]] | None = None,
    track_d_shuffles_crawl: dict[str, dict[str, Any]] | None = None,
    track_d_memory_panels: dict[str, Any] | None = None,
    section9: dict[str, Any] | None = None,
    preregistered: bool = False,
    extra_observed_seeds: set[int] | list[int] | None = None,
    single_config_extra_ok: bool = True,
) -> dict[str, Any]:
    """Compute full deterministic North Star audit across Tracks A, B, C, D and governance."""
    baseline_res = audit_step98_baseline(manifest_path, root=root, candidate_params=candidate_params)
    baseline_res["single_config_ok"] = bool(baseline_res["single_config_ok"] and single_config_extra_ok)
    ta = audit_track_a(track_a_data, mode=mode)
    tb_touch = audit_track_b_touch(touch_data, mode=mode)
    tb_chemo = audit_track_b_chemo(chemo_data, mode=mode)
    tb_pref = audit_track_b_preference(
        pref_data, learning_off_data=learning_off_data, require_weight_check=require_weight_check
    )
    tb_mem = audit_track_b_memory(memory_motion_data, neural_score=memory_neural_data)
    tc = audit_track_c(track_c_pacing, track_c_parity)
    td = audit_track_d(
        intact_crawl=track_a_data if track_a_data is not None else track_d_intact_crawl,
        shuffle_crawls=track_d_shuffles_crawl,
        memory_panels=track_d_memory_panels,
        section9=section9,
        mode=mode,
    )

    gate_map = {
        "track_a_crawl": ta["passed"],
        "track_b_touch": tb_touch["passed"],
        "track_b_chemo": tb_chemo["passed"],
        "track_b_preference": tb_pref["passed"],
        "track_b_memory": tb_mem["passed"],
        "track_c_realtime": tc["realtime"]["realtime_ok"],
        "track_c_parity": tc["parity"]["parity_ok"],
        "track_d_crawl_specificity": td["crawl_specificity"]["passed"],
        "track_d_learning_specificity": td["learning_specificity"]["passed"],
    }
    passed_count = sum(bool(v) for v in gate_map.values())
    total_gates = len(gate_map)
    pilot_readiness = passed_count / total_gates

    observed_seeds: set[int] = set(ta["seeds"]) | set(tb_touch["seeds"]) | set(tb_chemo["seeds"])
    if learning_off_data is not None:
        observed_seeds |= set(tb_pref["learning_off"].get("seeds", []))
    if isinstance(pref_data, dict) and isinstance(pref_data.get("runs"), list):
        observed_seeds |= {int(r["seed"]) for r in pref_data["runs"] if "seed" in r}
    if track_d_shuffles_crawl:
        for arm_data in track_d_shuffles_crawl.values():
            runs = arm_data.get("runs", []) if isinstance(arm_data, dict) else arm_data
            observed_seeds |= {int(r["seed"]) for r in runs if isinstance(r, dict) and "seed" in r}
    if isinstance(track_d_memory_panels, dict):
        panels = track_d_memory_panels.get("panels", track_d_memory_panels)
        if isinstance(panels, dict):
            for arm_block in panels.values():
                if isinstance(arm_block, dict) and "seeds" in arm_block:
                    observed_seeds |= {int(s) for s in arm_block["seeds"]}
    if isinstance(track_c_parity, dict):
        observed_seeds |= {int(k) for k in track_c_parity if int(k) > 5}
    if extra_observed_seeds:
        observed_seeds |= {int(s) for s in extra_observed_seeds}

    lock = check_unseen_seed_lock(
        observed_seeds,
        mode=mode,
        pilot_readiness=pilot_readiness,
        track_d_passed=td["passed"],
        preregistered=preregistered,
    )

    pilot_pass_gate = bool(
        pilot_readiness >= 0.80
        and td["passed"]
        and baseline_res["immutable"]
        and baseline_res["single_config_ok"]
        and lock["lock_ok"]
    )
    final_pass_gate = bool(
        mode == "final"
        and all(gate_map.values())
        and tb_touch["binding"]
        and tb_touch["final_passed"]
        and baseline_res["immutable"]
        and baseline_res["single_config_ok"]
        and lock["lock_ok"]
    )

    return {
        "mode": mode,
        "step98_baseline": baseline_res,
        "track_a": ta,
        "track_b": {
            "touch": tb_touch,
            "chemo": tb_chemo,
            "preference": tb_pref,
            "memory": tb_mem,
        },
        "track_c": tc,
        "track_d": td,
        "gates": gate_map,
        "pilot_passed_gates": passed_count,
        "pilot_total_gates": total_gates,
        "pilot_readiness": pilot_readiness,
        "pilot_pass_gate": pilot_pass_gate,
        "final_pass_gate": final_pass_gate,
        "unseen_seed_lock": lock,
    }


def _load_equal_memory_panels(root_dir: Path) -> dict[str, Any]:
    """Read raw equal_memory98-style arm/{paired,unpaired,learning_off}/{0..5}.json without sim."""
    panels: dict[str, Any] = {}
    for arm in ("intact", *SHUFFLES):
        arm_dir = root_dir / arm
        if not arm_dir.is_dir():
            continue
        cond_scores: dict[str, list[float]] = {}
        off_cw: list[int] = []
        complete = True
        for cond in ("paired", "unpaired", "learning_off"):
            vals: list[float] = []
            for s in range(6):
                p = arm_dir / cond / f"{s}.json"
                if not p.is_file():
                    complete = False
                    break
                data = json.loads(p.read_text(encoding="utf-8"))
                vals.append(float(data["score"]["reciprocal_um"]))
                if cond == "learning_off":
                    cw = data.get("changed_weights", {})
                    off_cw.extend(int(v) for v in cw.values())
            if not complete:
                break
            cond_scores[cond] = vals
        if complete:
            paired = cond_scores["paired"]
            unpaired = cond_scores["unpaired"]
            gaps = [p - u for p, u in zip(paired, unpaired)]
            off = cond_scores["learning_off"]
            passed = (
                sum(x > 0.0 for x in paired) >= 5
                and sum(paired) > 0.0
                and sum(x > 0.0 for x in gaps) >= 5
                and sum(gaps) > 0.0
                and all(x == 0.0 for x in off)
                and all(w == 0 for w in off_cw)
            )
            panels[arm] = {
                "paired": paired,
                "paired_minus_unpaired": gaps,
                "learning_off": off,
                "learning_off_changed_weights": off_cw,
                "passed": passed,
            }
    return {"panels": panels}


def load_step98_archived(*, mode: str = "pilot") -> dict[str, Any]:
    """Load archived Step 98 summaries from disk (0 simulations)."""
    mj = ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1"
    crawl = json.loads((mj / "crawl_v98.json").read_text(encoding="utf-8"))
    tb = json.loads((mj / "track_b98/summary.json").read_text(encoding="utf-8"))
    pref = json.loads((mj / "matched_retention98/valence10/motion/score.json").read_text(encoding="utf-8"))

    # Combine learning_off from track_b98 + equal_memory98/intact/learning_off changed_weights
    off_data = json.loads(json.dumps(tb["learning"]["learning_off"]))
    eq_off_dir = mj / "equal_memory98/intact/learning_off"
    if eq_off_dir.is_dir():
        for s_str, row in off_data["seeds"].items():
            p = eq_off_dir / f"{s_str}.json"
            if p.is_file():
                row["changed_weights"] = json.loads(p.read_text(encoding="utf-8")).get("changed_weights", {})

    mem_motion = json.loads((mj / "matched_retention98/motion/score.json").read_text(encoding="utf-8"))
    mem_neural = json.loads((mj / "matched_retention98/neural.json").read_text(encoding="utf-8"))

    pacing_paths = [
        ROOT / "data/local/conditioning98/m3_phase2/baseline-sync.json",
        ROOT / "data/local/conditioning98/m3_phase2/baseline-indexed-latency.json",
    ]
    pacing = [json.loads(p.read_text(encoding="utf-8")) for p in pacing_paths if p.is_file()]

    parity: dict[int, dict[str, Any]] = {}
    for s in range(6):
        vp = ROOT / f"data/local/research98/validation{s}.json"
        if vp.is_file():
            parity[s] = json.loads(vp.read_text(encoding="utf-8"))

    shuffles_crawl: dict[str, dict[str, Any]] = {}
    for arm in SHUFFLES:
        runs = []
        for s in range(6):
            rp = mj / "track_d/crawl" / arm / f"seed{s}/result.json"
            if rp.is_file():
                runs.append(json.loads(rp.read_text(encoding="utf-8"))["run"])
        if runs:
            shuffles_crawl[arm] = {"runs": runs}

    eq_panels = _load_equal_memory_panels(mj / "equal_memory98")
    if not eq_panels["panels"] and (ROOT / "data/local/research98/memory_panel.json").is_file():
        eq_panels = json.loads((ROOT / "data/local/research98/memory_panel.json").read_text(encoding="utf-8"))

    return evaluate_all(
        mode=mode,
        manifest_path=STEP98_MANIFEST,
        root=ROOT,
        candidate_params={"crawl_v98": crawl["parameters"]},
        track_a_data=crawl,
        touch_data=tb["touch"],
        chemo_data={"chemo": tb["chemo"], "chemo_extra": tb.get("chemo_extra", [])},
        pref_data=pref,
        learning_off_data=off_data,
        require_weight_check=True,
        memory_motion_data=mem_motion,
        memory_neural_data=mem_neural,
        track_c_pacing=pacing,
        track_c_parity=parity,
        track_d_shuffles_crawl=shuffles_crawl,
        track_d_memory_panels=eq_panels,
        section9=None,
        preregistered=False,
    )


def _read_crawl_dir_or_file(path: Path) -> dict[str, Any] | None:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    if path.is_dir():
        runs = []
        for rp in sorted(path.glob("seed*/result.json")):
            runs.append(json.loads(rp.read_text(encoding="utf-8"))["run"])
        if runs:
            return {"runs": runs}
    return None


def _learning_off_from_pref_runs(runs: list[dict[str, Any]]) -> dict[str, Any] | None:
    off_rows = [r for r in runs if r.get("training") == "learning_off"]
    if not off_rows:
        return None
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for r in off_rows:
        by_seed.setdefault(int(r["seed"]), []).append(r)
    formatted: list[dict[str, Any]] = []
    expected_keys = {(g, o, k) for g in ("A+", "B+") for o in ("A", "B") for k in (-1, 1)}
    for s in sorted(by_seed):
        cells = {
            (r["group"], r["probe_odor"], 1 if float(r["gradient_y_per_m"]) > 0 else -1): float(r["displacement_y_um"])
            for r in by_seed[s]
        }
        max_cw = max(int(r.get("changed_weights", 0)) for r in by_seed[s])
        if set(cells) != expected_keys:
            formatted.append({"seed": s, "m4_um": float("nan"), "changed_weights": max_cw})
        else:
            m4_a = (cells["A+", "A", 1] - cells["A+", "A", -1]) - (cells["B+", "A", 1] - cells["B+", "A", -1])
            m4_b = (cells["B+", "B", 1] - cells["B+", "B", -1]) - (cells["A+", "B", 1] - cells["A+", "B", -1])
            raw_diff = max(abs(cells["A+", o, k] - cells["B+", o, k]) for o in ("A", "B") for k in (-1, 1))
            formatted.append({
                "seed": s,
                "score": {"A": m4_a if raw_diff == 0.0 else raw_diff, "B": m4_b if raw_diff == 0.0 else raw_diff},
                "changed_weights": max_cw,
            })
    return {"runs": formatted}


def _memory_panels_from_track_d_json(mem_dict: dict[str, Any]) -> dict[str, Any]:
    panels: dict[str, Any] = {}
    for arm in ("intact", *SHUFFLES):
        rows = mem_dict.get(arm)
        if not isinstance(rows, list) or not rows:
            continue
        seeds_in_arm = sorted({int(r["seed"]) for r in rows})
        by_sc = {(int(r["seed"]), r["condition"]): r for r in rows}
        if len(seeds_in_arm) < 6 or not all(
            (s, c) in by_sc for s in seeds_in_arm for c in ("paired", "unpaired", "learning_off")
        ):
            continue
        paired = [float(by_sc[s, "paired"]["score"]["reciprocal_um"]) for s in seeds_in_arm]
        unpaired = [float(by_sc[s, "unpaired"]["score"]["reciprocal_um"]) for s in seeds_in_arm]
        gaps = [p - u for p, u in zip(paired, unpaired)]
        off = [float(by_sc[s, "learning_off"]["score"]["reciprocal_um"]) for s in seeds_in_arm]
        off_cw = [
            int(v)
            for s in seeds_in_arm
            for v in (by_sc[s, "learning_off"].get("changed_weights") or {}).values()
        ]
        panels[arm] = {
            "seeds": seeds_in_arm,
            "paired": paired,
            "paired_minus_unpaired": gaps,
            "learning_off": off,
            "learning_off_changed_weights": off_cw,
        }
    return {"panels": panels}


def _adapt_sensorimotor_summary(summary_doc: dict[str, Any]) -> dict[str, Any]:
    """Adapt m4_sensorimotor_run.py summary.json blocks when dedicated stage JSONs are absent."""
    adapted: dict[str, Any] = {}
    c_block = summary_doc.get("crawl")
    if isinstance(c_block, dict) and isinstance(c_block.get("per_seed"), list):
        adapted["crawl"] = {
            "runs": [
                {
                    "seed": r["seed"],
                    "all_cycles": {
                        "cycles": r["cycles"],
                        "period_s": r["period_s"],
                        "stride_um": r["stride_um"],
                        "contraction_percent": r["contraction_percent"],
                    }
                    if r.get("cycles")
                    else None,
                }
                for r in c_block["per_seed"]
            ]
        }
    t_block = summary_doc.get("touch_v5")
    if isinstance(t_block, dict) and isinstance(t_block.get("summary"), dict):
        touch_payload = dict(t_block["summary"])
        per_seed = t_block.get("per_seed", {})
        seeds: set[int] = set()
        if isinstance(per_seed, dict):
            for rows in per_seed.values():
                if isinstance(rows, list):
                    seeds |= {int(r["seed"]) for r in rows if "seed" in r}
        if seeds:
            touch_payload["seeds"] = sorted(seeds)
        adapted["touch"] = touch_payload
    ch_block = summary_doc.get("chemotaxis")
    if isinstance(ch_block, dict) and "step39_gates" in ch_block:
        adapted["chemo"] = {"step39_gates": ch_block["step39_gates"]}
    return adapted


def load_candidate_dir(candidate_dir: Path, *, mode: str = "pilot", preregistered: bool = False) -> dict[str, Any]:
    """Load a candidate directory of Track A/B/C/D evaluation artifacts (0 simulations)."""
    if not candidate_dir.is_dir():
        raise FileNotFoundError(f"Candidate directory not found: {candidate_dir}")

    def read_first(*relpaths: str) -> Any:
        for rel in relpaths:
            p = candidate_dir / rel
            if p.is_file():
                return json.loads(p.read_text(encoding="utf-8"))
        return None

    manifest_doc = read_first("manifest.json")
    cand_cfg_doc = read_first("candidate_config.json")
    tb_summary = read_first("track_b_summary.json", "summary.json")
    sm_adapted = _adapt_sensorimotor_summary(tb_summary) if isinstance(tb_summary, dict) else {}

    crawl = read_first("crawl.json", "track_a/crawl.json", "crawl_v98.json") or sm_adapted.get("crawl")

    touch = read_first("touch.json", "track_b/touch.json")
    if touch is None and tb_summary and "touch" in tb_summary:
        touch = tb_summary["touch"]
    if touch is None:
        touch = sm_adapted.get("touch")

    chemo = read_first("chemo.json", "track_b/chemo.json")
    if chemo is None and tb_summary and "chemo" in tb_summary:
        chemo = {"chemo": tb_summary["chemo"], "chemo_extra": tb_summary.get("chemo_extra", [])}
    if chemo is None:
        chemo = sm_adapted.get("chemo")

    pref = read_first("gradient_gap.json", "preference.json", "motion/score.json", "track_b/preference.json")
    if pref is None and (candidate_dir / "center.npy").is_file():
        pref = np.load(candidate_dir / "center.npy")

    off_data = read_first("learning_off.json", "track_b/learning_off.json")
    if off_data is None and tb_summary and "learning" in tb_summary and "learning_off" in tb_summary["learning"]:
        off_data = tb_summary["learning"]["learning_off"]
    if off_data is None and isinstance(pref, dict) and isinstance(pref.get("runs"), list):
        off_data = _learning_off_from_pref_runs(pref["runs"])

    mem_motion = read_first(
        "retention_motion.json",
        "memory_stages.json",
        "track_b/memory_stages.json",
        "matched_retention/motion/score.json",
        "retention.json",
    )
    mem_neural = read_first("neural_stages.json", "neural.json", "track_b/neural.json")

    pacing = read_first("track_c_pacing.json", "pacing.json", "track_c/pacing.json")
    if pacing is None:
        pacing = []
        for rel in ("track_c/baseline-sync.json", "track_c/baseline-indexed-latency.json", "android-benchmark.json"):
            p = candidate_dir / rel
            if p.is_file():
                pacing.append(json.loads(p.read_text(encoding="utf-8")))

    parity_raw = read_first("parity.json", "track_c/parity.json")
    if parity_raw is not None:
        parity: Any = {int(k): v for k, v in parity_raw.items()} if isinstance(parity_raw, dict) else parity_raw
    else:
        parity = {}
        for s in range(16):
            for pat in (f"parity/seed{s}.json", f"parity/validation{s}.json", f"validation{s}.json"):
                p = candidate_dir / pat
                if p.is_file():
                    parity[s] = json.loads(p.read_text(encoding="utf-8"))
                    break

    track_d_doc = read_first("track_d.json", "track_d/track_d.json")
    td_intact_crawl: dict[str, Any] | None = None
    shuffles_crawl: dict[str, dict[str, Any]] = {}
    if isinstance(track_d_doc, dict) and isinstance(track_d_doc.get("crawl"), dict):
        intact_rows = track_d_doc["crawl"].get("intact")
        if isinstance(intact_rows, list):
            td_intact_crawl = {"runs": intact_rows}
    for arm in SHUFFLES:
        loaded = _read_crawl_dir_or_file(candidate_dir / "track_d/crawl" / arm) or _read_crawl_dir_or_file(
            candidate_dir / f"track_d_crawl_{arm}.json"
        )
        if loaded is None and isinstance(track_d_doc, dict) and isinstance(track_d_doc.get("crawl"), dict):
            arm_rows = track_d_doc["crawl"].get(arm)
            if isinstance(arm_rows, list):
                loaded = {"runs": arm_rows}
        if loaded is not None:
            shuffles_crawl[arm] = loaded

    mem_panels = read_first("track_d_memory.json", "memory_panel.json", "track_d/memory_panel.json")
    if mem_panels is None and (candidate_dir / "track_d/memory").is_dir():
        mem_panels = _load_equal_memory_panels(candidate_dir / "track_d/memory")
    if mem_panels is None and isinstance(track_d_doc, dict) and isinstance(track_d_doc.get("memory"), dict):
        mem_panels = _memory_panels_from_track_d_json(track_d_doc["memory"])

    section9 = read_first("section9.json", "track_d/section9.json")

    extra_seeds: set[int] = set()
    for doc in (manifest_doc,):
        if isinstance(doc, dict):
            for key in ("seeds", "unseen_seeds_used"):
                if isinstance(doc.get(key), list):
                    extra_seeds |= {int(s) for s in doc[key]}
    if isinstance(td_intact_crawl, dict):
        extra_seeds |= {int(r["seed"]) for r in td_intact_crawl.get("runs", []) if "seed" in r}
    if isinstance(track_d_doc, dict) and isinstance(track_d_doc.get("memory"), dict):
        for arm_rows in track_d_doc["memory"].values():
            if isinstance(arm_rows, list):
                extra_seeds |= {int(r["seed"]) for r in arm_rows if isinstance(r, dict) and "seed" in r}

    candidate_params: dict[str, dict[str, Any]] = {}
    if isinstance(manifest_doc, dict) and isinstance(manifest_doc.get("parameters"), dict):
        candidate_params["manifest"] = manifest_doc["parameters"]
    if isinstance(cand_cfg_doc, dict) and isinstance(cand_cfg_doc.get("parameters"), dict):
        candidate_params["candidate_config"] = cand_cfg_doc["parameters"]
    if isinstance(crawl, dict) and "parameters" in crawl:
        candidate_params["track_a_crawl"] = crawl["parameters"]
    for label, obj in (("track_b_touch", touch), ("track_b_chemo", chemo), ("track_b_pref", pref)):
        if isinstance(obj, dict) and "parameters" in obj:
            candidate_params[label] = obj["parameters"]

    fit_shas: set[str] = set()
    for doc in (manifest_doc, cand_cfg_doc, track_d_doc):
        if isinstance(doc, dict) and doc.get("fit_sha256"):
            fit_shas.add(str(doc["fit_sha256"]))
    if isinstance(cand_cfg_doc, dict) and isinstance(cand_cfg_doc.get("meta"), dict) and cand_cfg_doc["meta"].get("fit_sha256"):
        fit_shas.add(str(cand_cfg_doc["meta"]["fit_sha256"]))
    if isinstance(tb_summary, dict) and isinstance(tb_summary.get("meta"), dict) and tb_summary["meta"].get("fit_sha256"):
        fit_shas.add(str(tb_summary["meta"]["fit_sha256"]))
    single_config_extra_ok = len(fit_shas) <= 1

    prereg_doc = read_first("preregistration.json")
    prereg_doc_valid = bool(
        isinstance(prereg_doc, dict)
        and bool(prereg_doc.get("seeds"))
        and bool(prereg_doc.get("duration_s"))
        and bool(prereg_doc.get("pass_rules"))
    )
    if prereg_doc_valid:
        prereg_seeds = {int(s) for s in prereg_doc["seeds"]}
        core_unseen = {s for s in extra_seeds if s > 5}
        if isinstance(crawl, dict):
            core_unseen |= {int(r["seed"]) for r in crawl.get("runs", []) if isinstance(r, dict) and "seed" in r and int(r["seed"]) > 5}
        if core_unseen and not core_unseen <= prereg_seeds:
            prereg_doc_valid = False
        if "touch_seeds" in prereg_doc and isinstance(touch, dict) and isinstance(touch.get("runs"), list):
            touch_prereg = {int(s) for s in prereg_doc["touch_seeds"]}
            touch_unseen = {int(r["seed"]) for r in touch["runs"] if isinstance(r, dict) and "seed" in r and int(r["seed"]) > 5}
            if touch_unseen and not touch_unseen <= touch_prereg:
                prereg_doc_valid = False
    is_prereg = bool(preregistered or prereg_doc_valid)

    return evaluate_all(
        mode=mode,
        manifest_path=STEP98_MANIFEST,
        root=ROOT,
        candidate_params=candidate_params or None,
        track_a_data=crawl,
        touch_data=touch or {},
        chemo_data=chemo or {},
        pref_data=pref,
        learning_off_data=off_data,
        require_weight_check=True,
        memory_motion_data=mem_motion,
        memory_neural_data=mem_neural,
        track_c_pacing=pacing,
        track_c_parity=parity,
        track_d_intact_crawl=td_intact_crawl,
        track_d_shuffles_crawl=shuffles_crawl,
        track_d_memory_panels=mem_panels,
        section9=section9,
        preregistered=is_prereg,
        extra_observed_seeds=extra_seeds,
        single_config_extra_ok=single_config_extra_ok,
    )


def format_korean_summary(report: dict[str, Any]) -> str:
    """Render concise Korean summary table for docs/STATE.md and verification logs."""
    ta = report["track_a"]
    tb_t = report["track_b"]["touch"]
    tb_c = report["track_b"]["chemo"]
    tb_p = report["track_b"]["preference"]
    tb_m = report["track_b"]["memory"]
    tc = report["track_c"]
    td = report["track_d"]

    a_status = "PASS" if ta["passed"] else "FAIL"
    a_val = (
        f"보폭 {ta['stride_in_band']}/{ta['n']} (중앙 {ta['stride_median_um']:.2f} µm), "
        f"주기 {ta['period_in_band']}/{ta['n']}, "
        f"수축(pilot/final) {ta['contraction_pilot_in_band']}/{ta['contraction_final_in_band']}"
        if ta["stride_median_um"] is not None
        else f"미완료 ({ta['n']}건)"
    )

    t_label = "BINDING" if tb_t["binding"] else "PILOT(비구속)"
    if tb_t["binding"]:
        t_status = "PASS" if tb_t["final_passed"] else "FAIL"
    else:
        t_status = "PILOT(OK)" if tb_t["pilot_ratio_ok"] else "PILOT(FAIL)"
    t_val = (
        f"{t_label} 접촉 후퇴 {tb_t['head_touch_backup']}/{tb_t['n_by_condition']['head_touch']}, "
        f"복귀 {tb_t['head_touch_resume']}/{tb_t['n_by_condition']['head_touch']}, "
        f"자발 {tb_t['spontaneous_backup']}, 절제 {tb_t['mdn_lesion_backup']}"
    )

    c_status = "PASS" if tb_c["passed"] else "FAIL"
    h1_s = f"{tb_c['h1']:.3f}" if tb_c["h1"] is not None else "N/A"
    c_val = f"H1={h1_s}, P1={tb_c['p1']}/{tb_c['pairs']}, L1={tb_c['l1']}/{tb_c['angled']}"

    p_status = "PASS" if tb_p["passed"] else "FAIL"
    p_val = (
        f"4대비 joint={tb_p['joint']}/6, 보상={tb_p['reward_both']}/6, "
        f"처벌={tb_p['punishment_both']}/6, 차단0={'OK' if tb_p['learning_off_ok'] else 'FAIL'}"
    )

    m_status = "PASS" if tb_m["passed"] else "FAIL"
    m_val = (
        f"retrained-no_sugar both={tb_m['terminal_both']}/6, "
        f"단계={'OK' if (tb_m['stages'] and tb_m['stages']['passed']) else 'FAIL'}"
    )

    tc_status = "PASS" if tc["passed"] else "FAIL"
    w_s = tc["realtime"]["worst_wall_s_per_sim_s"]
    ms_t = tc["realtime"]["worst_ms_per_tick"]
    tc_val = (
        f"실시간={'N/A' if w_s is None else f'{w_s:.3f}x'}, "
        f"tick={'N/A' if ms_t is None else f'{ms_t:.3f}ms'}, "
        f"동등성={tc['parity']['exact_count']}/6, 기기={'OK' if tc['device_verified'] else '미검증'}"
    )

    td_status = "PASS" if td["passed"] else "FAIL"
    td_val = (
        f"크롤특이={'OK' if td['crawl_specificity']['passed'] else 'FAIL'}, "
        f"학습특이={'OK' if td['learning_specificity']['passed'] else 'FAIL'}, "
        f"§9={td['section9']['fulfilled']}/{td['section9']['total']}"
    )

    lines = [
        f"## M5 북극성 게이트 감사 ({report['mode'].upper()})",
        "",
        "| 트랙 · 항목 | 판정 | 핵심 수치 |",
        "|---|---|---|",
        f"| A · 운동 (`crawl`) | {a_status} | {a_val} |",
        f"| B · 터치 (`touch_v5`) | {t_status} | {t_val} |",
        f"| B · 화학주성 (`step 39`) | {c_status} | {c_val} |",
        f"| B · 학습 선호 (`gradient_gap`) | {p_status} | {p_val} |",
        f"| B · 기억 단계 (`matched_retention`) | {m_status} | {m_val} |",
        f"| C · 모바일 실시간·동등성 | {tc_status} | {tc_val} |",
        f"| D · 연결체 특이성·§9 | {td_status} | {td_val} |",
        "",
        (
            f"- **파일럿 준비도**: {report['pilot_passed_gates']}/{report['pilot_total_gates']} "
            f"({report['pilot_readiness'] * 100:.1f}%) · `pilot_pass_gate={report['pilot_pass_gate']}` · "
            f"`final_pass_gate={report['final_pass_gate']}`"
        ),
        (
            f"- **Step 98 불변성**: `immutable={report['step98_baseline']['immutable']}` · "
            f"`single_config_ok={report['step98_baseline']['single_config_ok']}` · "
            f"**미사용 시드 잠금**: `lock_ok={report['unseen_seed_lock']['lock_ok']}` "
            f"({report['unseen_seed_lock']['reason']})"
        ),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check-step98", action="store_true", help="Audit archived Step 98 baseline summaries")
    group.add_argument("--candidate", type=Path, help="Audit candidate directory of Track A/B/C/D outputs")
    parser.add_argument("--mode", choices=("pilot", "final"), default="pilot")
    parser.add_argument("--preregistered", action="store_true", help="Unseen-seed pre-registration recorded")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    parser.add_argument("--strict", action="store_true", help="Exit 1 if active mode gate fails")
    args = parser.parse_args(argv)

    if args.check_step98:
        report = load_step98_archived(mode=args.mode)
    else:
        report = load_candidate_dir(args.candidate, mode=args.mode, preregistered=args.preregistered)

    md = format_korean_summary(report)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(md + "\n", encoding="utf-8")

    print(md)
    if args.strict:
        gate_ok = report["pilot_pass_gate"] if args.mode == "pilot" else report["final_pass_gate"]
        return 0 if gate_ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
