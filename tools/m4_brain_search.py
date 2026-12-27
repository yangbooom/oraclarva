#!/usr/bin/env python3
"""M4 Step 1 & 2 Brain-Only 10-Slot Conditioning & Open-Loop Readout Screen.

Runs the exact 10-slot ``valence10`` conditioning protocol on training seeds 0-5
(orders AB/BA; arms omit, sugarA, sugarB, punishA, punishB; plus unpaired and
learning_off controls) and evaluates open-loop readouts:
  1) square150   : 150 Hz bilateral square pulse (1-3 s) over 0.5 baseline
  2) triangular  : 0.5 -> 0.6 -> 0.5 bilateral triangular ramp (1-3 s)
  3) square150_lr: lateralized 150 Hz left / 75 Hz right ORN probe (klinotaxis)
  4) tri_lr      : lateralized 0.5->0.62->0.5 left vs 0.5->0.58->0.5 right

Reports 4-contrast joint/6, per-contrast means, paired-vs-omit & paired-vs-unpaired
specificity, and per-compartment KC->MBON depression (MBE5b/k1, MBE5a/i1, MBE2a/j1).

Strictly capped at --workers <= 2 and seeds <= 5.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
import tarfile
import time
from types import SimpleNamespace
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

import fit_l1em_celltype_scales as fit  # noqa: E402
from oraclarva import research_baseline  # noqa: E402
from oraclarva.brain_body import BrainContext  # noqa: E402
from oraclarva.brain_sim import BrainStepper, Plasticity, simulate  # noqa: E402
import run_brain_odor_navigation as nav  # noqa: E402
import run_l1em_conditioning as cond  # noqa: E402

ARMS = ("omit", "sugarA", "sugarB", "punishA", "punishB")
ORDERS = ("AB", "BA")
NAMES = ("valence", "forward", "PDM-DN", "left", "right", "steer_LR")
MAX_WORKERS = 2
TRAINING_SEEDS = tuple(range(6))

_ENV: dict[str, Any] = {}


def _load_labels(ctx: BrainContext) -> np.ndarray:
    with tarfile.open(ctx.fit.SNAPSHOT) as archive:
        raw = json.load(archive.extractfile("annotations_for_skeletons.json"))
    base = ctx.state["base"]
    side = np.zeros(len(base.skids), dtype=int)
    for bit, label in enumerate(("mw left", "mw right")):
        side[base.ids(ctx.fit._members(raw, label))] |= 1 << bit
    return 4 * ctx.state["cls"] + side


def _setup_worker(
    fit_path: str,
    eta: float,
    da_threshold: float,
    params: dict[str, Any],
    retention_screen: bool = False,
) -> None:
    ctx = BrainContext.load(fit_path, params["bg_hz"], params["bg_mv"], {"PDM-DN": params["pdm_input_gain"]})
    cond._setup(fit_path, eta, params["bg_hz"], params["bg_mv"], da_threshold)
    st = cond._S
    steer = nav.steering_groups(ctx)
    labels = _load_labels(ctx)
    groups = dict(
        app=st["mbon"][st["app_local"]],
        av=st["mbon"][st["av_local"]],
        forward=ctx.groups["dVNC_to_A8_A9"],
        left=steer["left"],
        right=steer["right"],
        **{"PDM-DN": ctx.groups["PDM-DN"]},
    )
    compiled = json.loads(fit.COMPILED.read_text(encoding="utf-8"))
    name_map = {n["skid"]: n["name"] for n in compiled["neurons"]}
    mbon_names = [name_map[st["state"]["base"].skids[i]] for i in st["mbon"]]
    mbon_groups = {
        "MBE5b_k1": np.array([i for i, n in enumerate(mbon_names) if n.startswith("MBE5b ")], dtype=np.int64),
        "MBE5a_i1": np.array([i for i, n in enumerate(mbon_names) if n.startswith("MBE5a ")], dtype=np.int64),
        "MBE2a_j1": np.array([i for i, n in enumerate(mbon_names) if n.startswith("MBE2a ")], dtype=np.int64),
        "app": st["app_local"],
        "av": st["av_local"],
    }
    other_local = np.array(
        [i for i in range(len(st["mbon"])) if i not in set(st["app_local"]) and i not in set(st["av_local"])],
        dtype=np.int64,
    )
    mbon_groups["other"] = other_local

    receptors = {}
    for odor in ("A", "B"):
        ids = st["odor_" + odor.lower()]
        receptors[odor] = tuple(np.sort(ids[labels[ids] % 4 == b]) for b in (1, 2))

    _ENV.update(
        ctx=ctx,
        st=st,
        steer=steer,
        groups=groups,
        mbon_groups=mbon_groups,
        receptors=receptors,
        params=params,
        eta=eta,
        da_threshold=da_threshold,
        retention_screen=bool(retention_screen),
    )


def _schedule_10slot(st: dict[str, Any], order: str, arm: str) -> dict[str, Any]:
    """Exact 10-slot valence10 schedule matching balanced_valence.py."""
    def odor(a: str) -> dict[int, float]:
        return {int(i): 150.0 for i in sorted(st["odor_" + a.lower()])}

    extra = []
    for a, window in zip(order, ((0.0, 2000.0), (7000.0, 9000.0))):
        rates = {
            int(i): 150.0 if arm == kind + a else 0.0
            for kind in ("sugar", "punish")
            for i in sorted(st[kind])
        }
        extra.append((rates, window))
    return dict(
        poisson_inputs=odor(order[0]),
        stim_window_ms=(0.0, 2000.0),
        extra_inputs=(*extra, (odor(order[1]), (7000.0, 9000.0))),
    )


def _schedule_unpaired(st: dict[str, Any], order: str, kind: str) -> dict[str, Any]:
    """Unpaired 10-slot schedule: reinforcer in the 3.5-5.5 s inter-odor gap."""
    def odor(a: str) -> dict[int, float]:
        return {int(i): 150.0 for i in sorted(st["odor_" + a.lower()])}

    gap_rates = {
        int(i): 150.0 if k == kind else 0.0
        for k in ("sugar", "punish")
        for i in sorted(st[k])
    }
    return dict(
        poisson_inputs=odor(order[0]),
        stim_window_ms=(0.0, 2000.0),
        extra_inputs=((gap_rates, (3500.0, 5500.0)), (odor(order[1]), (7000.0, 9000.0))),
    )


def _tri_intensity(ms: int) -> float:
    return 0.5 + 0.0001 * max(0, 1000 - abs(ms - 1999))


def _read_snapshot(
    seed: int,
    network: Any,
    odor: str,
    mode: str,
) -> dict[str, float]:
    """Indexed open-loop readout matching probe_memory_transfer.read_snapshot."""
    ctx = _ENV["ctx"]
    st = _ENV["st"]
    p = _ENV["params"]
    groups = _ENV["groups"]
    sides = _ENV["receptors"][odor]

    loop = nav.BrainLoop(
        ctx,
        seed,
        _ENV["steer"],
        p["orn_max_hz"],
        (),
        p["transducer_hz"],
        p["transducer_kw"],
    )
    loop.brain = BrainStepper(
        network,
        seed=seed,
        background_hz=ctx.background_hz,
        background_weight_mv=ctx.background_mv,
    )
    loop.brain.enable_indexed_retrieval()
    loop.left_orn, loop.right_orn = sides

    if mode == "square150":
        ids = st["odor_" + odor.lower()]
        loop.extra_rates = lambda t: (
            {int(i): 150.0 for i in ids} if 1000 <= round(1000 * t) < 3000 else {}
        )
    elif mode == "square150_lr":
        left_ids, right_ids = sides
        def _lr_rates(t: float) -> dict[int, float]:
            ms = round(1000 * t)
            if 1000 <= ms < 3000:
                r = {int(i): 150.0 for i in left_ids}
                r.update({int(i): 75.0 for i in right_ids})
                return r
            return {}
        loop.extra_rates = _lr_rates

    bins = []
    before = loop.brain.total_counts.copy()
    for step in range(4000):
        if mode in ("blank", "square150", "square150_lr"):
            lvl_l = lvl_r = 0.5
        elif mode == "triangular":
            lvl_l = lvl_r = _tri_intensity(step)
        elif mode == "tri_lr":
            tri = _tri_intensity(step)
            delta = tri - 0.5
            lvl_l = 0.5 + 1.2 * delta
            lvl_r = 0.5 + 0.8 * delta
        else:
            raise ValueError(f"unknown mode {mode}")
        loop.descending(step * 0.001, 0.001, SimpleNamespace(left_intensity=lvl_l, right_intensity=lvl_r))
        if step % 1000 == 999:
            counts = loop.brain.total_counts - before
            bins.append({name: float(counts[ids].mean()) for name, ids in groups.items()})
            before = loop.brain.total_counts.copy()

    vals = {k: (bins[1][k] + bins[2][k]) / 2.0 for k in groups}
    vals["valence"] = vals["app"] - vals["av"]
    vals["steer_LR"] = vals["left"] - vals["right"]
    return {k: vals[k] for k in NAMES}


def _run_seed(seed: int) -> dict[str, Any]:
    ctx = _ENV["ctx"]
    st = _ENV["st"]
    eta = _ENV["eta"]
    da_thr = _ENV["da_threshold"]
    net = ctx.network(seed)

    links = net.contacts[st["dan"]][:, st["mbon"]].toarray()
    mod = links / np.maximum(links.sum(axis=1, keepdims=True), 1.0)
    pl = Plasticity(
        st["kc"], st["mbon"], st["dan"], mod, eta=eta, da_threshold=da_thr, learn=True
    )
    stripped = pl.attach(net)
    km0 = pl.km_initial.copy()

    modes = ("square150", "triangular", "square150_lr", "tri_lr")
    # y[mode][order_i, arm_j, probe_h (A, B, -), name_k]
    y = {m: np.empty((2, 5, 3, len(NAMES)), dtype=float) for m in modes}
    dep = {}  # (order, arm) -> dict of compartment dW (mV)
    blank_naive = _read_snapshot(seed, net, "A", "blank")
    km_trained_sugar: dict[tuple[int, int], np.ndarray] = {}

    for i, order in enumerate(ORDERS):
        for j, arm in enumerate(ARMS):
            pl.km[:] = km0
            pl.learn = True
            sched = _schedule_10slot(st, order, arm)
            for t in range(3):
                simulate(
                    stripped,
                    10000.0,
                    seed=seed * 100 + t,
                    plasticity=pl,
                    background_hz=ctx.background_hz,
                    background_weight_mv=ctx.background_mv,
                    **sched,
                )
            pl.learn = False
            if arm in ("sugarA", "sugarB"):
                km_trained_sugar[i, 0 if arm == "sugarA" else 1] = pl.km.copy()
            dw = km0 - pl.km
            dep[f"{order}_{arm}"] = {
                "total_mv": round(float(dw.sum()), 3),
                **{
                    k: round(float(dw[:, idx].sum()), 3)
                    for k, idx in _ENV["mbon_groups"].items()
                },
            }
            baked = pl.bake(stripped)
            blank = _read_snapshot(seed, baked, "A", "blank")
            for h, probe in enumerate(("A", "B", "-")):
                for m in modes:
                    if probe == "-":
                        r = blank
                    else:
                        r = _read_snapshot(seed, baked, probe, m)
                    y[m][i, j, h] = [r[k] for k in NAMES]

    # Unpaired controls (order AB vs BA with sugar/punish at 3.5-5.5 s)
    # y_unp[mode][kind(0=sugar,1=punish), order(0=AB,1=BA), probe(A,B,-), name]
    y_unp = {m: np.empty((2, 2, 3, len(NAMES)), dtype=float) for m in modes}
    for ki, kind in enumerate(("sugar", "punish")):
        for oi, order in enumerate(ORDERS):
            pl.km[:] = km0
            pl.learn = True
            sched = _schedule_unpaired(st, order, kind)
            for t in range(3):
                simulate(
                    stripped,
                    10000.0,
                    seed=seed * 100 + t,
                    plasticity=pl,
                    background_hz=ctx.background_hz,
                    background_weight_mv=ctx.background_mv,
                    **sched,
                )
            pl.learn = False
            baked = pl.bake(stripped)
            blank = _read_snapshot(seed, baked, "A", "blank")
            for h, probe in enumerate(("A", "B", "-")):
                for m in modes:
                    r = blank if probe == "-" else _read_snapshot(seed, baked, probe, m)
                    y_unp[m][ki, oi, h] = [r[k] for k in NAMES]

    # learning_off check (run sugarA with learn=False, verify 0 dW and 0 contrast)
    pl.km[:] = km0
    pl.learn = False
    sched_off = _schedule_10slot(st, "AB", "sugarA")
    for t in range(3):
        simulate(
            stripped,
            10000.0,
            seed=seed * 100 + t,
            plasticity=pl,
            background_hz=ctx.background_hz,
            background_weight_mv=ctx.background_mv,
            **sched_off,
        )
    off_dw = float(np.abs(km0 - pl.km).max())
    baked_off = pl.bake(stripped)
    off_sq_a = _read_snapshot(seed, baked_off, "A", "square150")
    off_omit_sq_a = {
        k: float(y["square150"][0, 0, 0, idx]) for idx, k in enumerate(NAMES)
    }
    off_max_diff = max(abs(off_sq_a[k] - off_omit_sq_a[k]) for k in NAMES)

    ret_data = None
    if _ENV.get("retention_screen"):
        # 10-slot sequential retention screen: trained -> 20s retained -> omission(AB/BA) -> retrained vs no_sugar
        # shape: (2[train_order], 2[A+/B+], 2[om_order], 3[omission, retrained, no_sugar], 2[A,B], len(NAMES))
        ret_arr = np.empty((2, 2, 2, 3, 2, len(NAMES)), dtype=float)
        for oi, order in enumerate(ORDERS):
            for gi, g_arm in enumerate(("sugarA", "sugarB")):
                pl.km[:] = km_trained_sugar[oi, gi]
                pl.learn = True
                simulate(
                    stripped,
                    20000.0,
                    seed=seed * 100 + 30,
                    plasticity=pl,
                    background_hz=ctx.background_hz,
                    background_weight_mv=ctx.background_mv,
                )
                km_ret = pl.km.copy()
                for om_i, om_order in enumerate(ORDERS):
                    pl.km[:] = km_ret
                    pl.learn = True
                    sched_om = _schedule_10slot(st, om_order, "omit")
                    for c in range(3):
                        simulate(
                            stripped,
                            10000.0,
                            seed=seed * 100 + 31 + c,
                            plasticity=pl,
                            background_hz=ctx.background_hz,
                            background_weight_mv=ctx.background_mv,
                            **sched_om,
                        )
                    km_om = pl.km.copy()
                    pl.learn = False
                    b_om = pl.bake(stripped)
                    bl_om = _read_snapshot(seed, b_om, "A", "blank")
                    for pi, pr in enumerate(("A", "B")):
                        r = _read_snapshot(seed, b_om, pr, "square150")
                        ret_arr[oi, gi, om_i, 0, pi] = [r[k] - bl_om[k] for k in NAMES]
                    for r_idx, r_arm in enumerate((g_arm, "omit"), start=1):
                        pl.km[:] = km_om
                        pl.learn = True
                        sched_r = _schedule_10slot(st, order, r_arm)
                        for c in range(3):
                            simulate(
                                stripped,
                                10000.0,
                                seed=seed * 100 + 34 + c,
                                plasticity=pl,
                                background_hz=ctx.background_hz,
                                background_weight_mv=ctx.background_mv,
                                **sched_r,
                            )
                        pl.learn = False
                        b_r = pl.bake(stripped)
                        bl_r = _read_snapshot(seed, b_r, "A", "blank")
                        for pi, pr in enumerate(("A", "B")):
                            r = _read_snapshot(seed, b_r, pr, "square150")
                            ret_arr[oi, gi, om_i, r_idx, pi] = [r[k] - bl_r[k] for k in NAMES]
        ret_data = ret_arr.tolist()

    return {
        "seed": seed,
        "blank_naive": blank_naive,
        "y": {m: y[m].tolist() for m in modes},
        "y_unpaired": {m: y_unp[m].tolist() for m in modes},
        "retention_square150": ret_data,
        "depression": dep,
        "learning_off_max_dw": off_dw,
        "learning_off_max_hz_diff_vs_omit": off_max_diff,
    }


def _score_4contrast(y_arr: np.ndarray) -> dict[str, Any]:
    """y_arr: (n_seeds, 2[orders], 5[arms], 3[A,B,-], n_names)."""
    v = (y_arr[:, :, :, :2] - y_arr[:, :, :, 2:]).mean(1)  # (n_seeds, 5, 2, n_names)
    paired = v[:, 1:].reshape(y_arr.shape[0], 2, 2, 2, len(NAMES))
    d = (paired[:, :, 0] - paired[:, :, 1]) * np.array([[1, -1], [-1, 1]])[..., None]
    # Also omit-subtracted contrast? Notice omit cancels identically between arm0 and arm1,
    # EXCEPT we also inspect each arm relative to omit:
    omit_diff = v[:, 1:] - v[:, :1]  # (n_seeds, 4 arms, 2 odors, n_names)
    out = {}
    for idx, name in enumerate(NAMES):
        a = d[..., idx]  # (n_seeds, 2, 2)
        out[name] = {
            "means_rewA_rewB_punA_punB": np.round(a.mean(0).ravel(), 4).tolist(),
            "pos_seeds": (a > 0).sum(0).ravel().tolist(),
            "neg_seeds": (a < 0).sum(0).ravel().tolist(),
            "joint_pos": int((a > 0).all((1, 2)).sum()),
            "joint_neg": int((a < 0).all((1, 2)).sum()),
            "seed_values": np.round(a.reshape(y_arr.shape[0], 4), 4).tolist(),
            "arm_minus_omit_means": {
                arm: {
                    "odorA": round(float(omit_diff[:, ai, 0, idx].mean()), 4),
                    "odorB": round(float(omit_diff[:, ai, 1, idx].mean()), 4),
                }
                for ai, arm in enumerate(ARMS[1:])
            },
        }
    return out


def _score_unpaired(y_unp: np.ndarray) -> dict[str, Any]:
    """y_unp: (n_seeds, 2[sugar/punish], 2[AB/BA], 3[A,B,-], n_names).
    In AB, odor A is paired before the 3.5s gap (like A+); in BA, odor B is before gap (like B+).
    """
    v = y_unp[:, :, :, :2] - y_unp[:, :, :, 2:]  # (n_seeds, 2, 2[AB,BA], 2[A,B], n_names)
    d = (v[:, :, 0] - v[:, :, 1]) * np.array([[1, -1], [-1, 1]])[..., None]
    out = {}
    for idx, name in enumerate(NAMES):
        a = d[..., idx]
        out[name] = {
            "means_rewA_rewB_punA_punB": np.round(a.mean(0).ravel(), 4).tolist(),
            "joint_pos": int((a > 0).all((1, 2)).sum()),
            "joint_neg": int((a < 0).all((1, 2)).sum()),
        }
    return out


def _score_retention_screen(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize 10-slot sequential retention screen across seeds 0-5 (square150)."""
    y_sq = np.array([r["y"]["square150"] for r in rows], dtype=float)  # (S, 2, 5, 3, N)
    # Initial sugar contrast: (S, 2[order], 2[A+/B+], 2[A,B], N)
    init_v = y_sq[:, :, 1:3, :2] - y_sq[:, :, 1:3, 2:]
    init_d = (init_v[:, :, 0] - init_v[:, :, 1]) * np.array([1.0, -1.0])[None, None, :, None]
    init_d = init_d.mean(1)  # (S, 2[A,B], N)

    # ret_arr: (S, 2[order], 2[A+/B+], 2[om_order], 3[omission, retrained, no_sugar], 2[A,B], N)
    ret = np.array([r["retention_square150"] for r in rows], dtype=float)
    ret_d = (ret[:, :, 0] - ret[:, :, 1]) * np.array([1.0, -1.0])[None, None, None, None, :, None]
    # Average over training order and omission order -> (S, 3[omission, retrained, no_sugar], 2[A,B], N)
    ret_m = ret_d.mean(axis=(1, 2))

    out: dict[str, Any] = {}
    for metric in ("valence", "PDM-DN", "steer_LR"):
        idx = NAMES.index(metric)
        sgn = -1.0 if metric == "PDM-DN" else 1.0
        init_m = sgn * init_d[:, :, idx]       # (S, 2)
        om_m = sgn * ret_m[:, 0, :, idx]       # (S, 2)
        re_m = sgn * ret_m[:, 1, :, idx]       # (S, 2)
        ns_m = sgn * ret_m[:, 2, :, idx]       # (S, 2)
        ext_m = np.abs(init_m) - np.abs(om_m)
        rel_m = re_m - om_m
        sug_m = re_m - ns_m
        m_out: dict[str, Any] = {}
        for col, tag in ((0, "A"), (1, "B")):
            m_out[tag] = {
                "initial": {"mean": round(float(init_m[:, col].mean()), 4), "pos": int((init_m[:, col] > 0).sum())},
                "extinction": {"mean": round(float(ext_m[:, col].mean()), 4), "pos": int((ext_m[:, col] > 0).sum())},
                "relearning": {"mean": round(float(rel_m[:, col].mean()), 4), "pos": int((rel_m[:, col] > 0).sum()), "retrained_pos": int((re_m[:, col] > 0).sum())},
                "retrained_minus_no_sugar": {"mean": round(float(sug_m[:, col].mean()), 4), "pos": int((sug_m[:, col] > 0).sum()), "seeds": np.round(sug_m[:, col], 4).tolist()},
            }
        m_out["both_retrained_minus_no_sugar_pos"] = int(((sug_m[:, 0] > 0) & (sug_m[:, 1] > 0)).sum())
        m_out["both_initial_pos"] = int(((init_m[:, 0] > 0) & (init_m[:, 1] > 0)).sum())
        m_out["both_extinction_pos"] = int(((ext_m[:, 0] > 0) & (ext_m[:, 1] > 0)).sum())
        m_out["both_relearning_pos"] = int(((rel_m[:, 0] > 0) & (rel_m[:, 1] > 0) & (re_m[:, 0] > 0) & (re_m[:, 1] > 0)).sum())
        out[metric] = m_out
    return out


def evaluate_config(
    fit_path: Path,
    eta: float,
    da_threshold: float,
    workers: int,
    params_override: dict[str, Any] | None = None,
    retention_screen: bool = False,
) -> dict[str, Any]:
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"--workers must be in [1, {MAX_WORKERS}], got {workers}")
    ref = research_baseline.baseline()
    params = dict(ref["parameters"])
    if params_override:
        params.update(params_override)

    t0 = time.time()
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_setup_worker,
        initargs=(str(fit_path), eta, da_threshold, params, retention_screen),
    ) as pool:
        rows = list(pool.map(_run_seed, TRAINING_SEEDS))
    rows.sort(key=lambda r: r["seed"])
    elapsed = round(time.time() - t0, 2)

    modes = tuple(rows[0]["y"].keys())
    scores = {}
    unpaired_scores = {}
    specificity = {}
    for m in modes:
        y_arr = np.array([r["y"][m] for r in rows], dtype=float)
        y_unp = np.array([r["y_unpaired"][m] for r in rows], dtype=float)
        scores[m] = _score_4contrast(y_arr)
        unpaired_scores[m] = _score_unpaired(y_unp)
        # Paired - Unpaired specificity
        v_p = (y_arr[:, :, :, :2] - y_arr[:, :, :, 2:]).mean(1)[:, 1:].reshape(len(rows), 2, 2, 2, len(NAMES))
        d_p = (v_p[:, :, 0] - v_p[:, :, 1]) * np.array([[1, -1], [-1, 1]])[..., None]
        v_u = y_unp[:, :, :, :2] - y_unp[:, :, :, 2:]
        d_u = (v_u[:, :, 0] - v_u[:, :, 1]) * np.array([[1, -1], [-1, 1]])[..., None]
        diff = d_p - d_u
        spec_m = {}
        for idx, name in enumerate(NAMES):
            a = diff[..., idx]
            spec_m[name] = {
                "means_paired_minus_unpaired": np.round(a.mean(0).ravel(), 4).tolist(),
                "joint_pos": int((a > 0).all((1, 2)).sum()),
                "joint_neg": int((a < 0).all((1, 2)).sum()),
            }
        specificity[m] = spec_m

    # Summarize KC->MBON depression averaged across orders (AB, BA) and seeds 0-5
    dep_summary = {}
    for arm in ARMS:
        keys = list(rows[0]["depression"][f"AB_{arm}"].keys())
        dep_summary[arm] = {}
        for k in keys:
            vals = [
                0.5 * (r["depression"][f"AB_{arm}"][k] + r["depression"][f"BA_{arm}"][k])
                for r in rows
            ]
            dep_summary[arm][k] = {
                "mean_mv": round(float(np.mean(vals)), 3),
                "min_mv": round(float(np.min(vals)), 3),
                "max_mv": round(float(np.max(vals)), 3),
                "nonzero_seeds": int(sum(v > 0.0 for v in vals)),
            }

    blank_summary = {
        k: round(float(np.mean([r["blank_naive"][k] for r in rows])), 4) for k in NAMES
    }
    blank_summary["left_over_right_ratio"] = round(
        float(np.mean([r["blank_naive"]["left"] / max(1e-9, r["blank_naive"]["right"]) for r in rows])), 4
    )
    blank_summary["steer_LR_seeds"] = [round(float(r["blank_naive"]["steer_LR"]), 4) for r in rows]

    tri_arr = np.array([r["y"]["tri_lr"] for r in rows], dtype=float)
    tri_pdm_vals = tri_arr[:, :, 1:, :2, NAMES.index("PDM-DN")]
    tri_lr_pdm_hz = {
        "min_hz": round(float(tri_pdm_vals.min()), 4),
        "mean_hz": round(float(tri_pdm_vals.mean()), 4),
        "max_hz": round(float(tri_pdm_vals.max()), 4),
    }

    report_out = {
        "fit": str(fit_path),
        "eta": eta,
        "da_threshold": da_threshold,
        "elapsed_s": elapsed,
        "blank_baseline": blank_summary,
        "tri_lr_pdm_hz": tri_lr_pdm_hz,
        "learning_off_max_dw": max(r["learning_off_max_dw"] for r in rows),
        "learning_off_max_hz_diff_vs_omit": max(r["learning_off_max_hz_diff_vs_omit"] for r in rows),
        "depression_by_arm": dep_summary,
        "scores": scores,
        "unpaired_scores": unpaired_scores,
        "paired_minus_unpaired": specificity,
    }
    if retention_screen:
        report_out["retention_screen"] = _score_retention_screen(rows)
    return report_out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fit", type=Path, default=ROOT / research_baseline.baseline()["fit"])
    parser.add_argument("--etas", type=float, nargs="+", default=[0.002])
    parser.add_argument("--da-thresholds", type=float, nargs="+", default=[8.0])
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--transducer-hz", type=float, default=None)
    parser.add_argument("--inhibition-scale", type=float, default=None)
    parser.add_argument("--retention-screen", action="store_true", help="also run 10-slot sequential retention screen (retained->omission->retrained/no_sugar) on seeds 0-5")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Set PYTHONHASHSEED=0")
    if not 1 <= args.workers <= MAX_WORKERS:
        raise ValueError(f"--workers must be <= {MAX_WORKERS}, got {args.workers}")

    override: dict[str, Any] = {}
    if args.transducer_hz is not None:
        override["transducer_hz"] = args.transducer_hz
    if args.inhibition_scale is not None:
        tkw = dict(research_baseline.baseline()["parameters"]["transducer_kw"])
        tkw["inhibition_scale"] = args.inhibition_scale
        override["transducer_kw"] = tkw

    results = []
    for da_thr in args.da_thresholds:
        for eta in args.etas:
            res = evaluate_config(args.fit, eta, da_thr, args.workers, override or None, retention_screen=args.retention_screen)
            results.append(res)
            sq = res["scores"]["square150"]
            tri = res["scores"]["triangular"]
            sqlr = res["scores"]["square150_lr"]
            k1_sugA = res["depression_by_arm"]["sugarA"]["MBE5b_k1"]
            bl = res["blank_baseline"]
            tp = res["tri_lr_pdm_hz"]
            ret_msg = ""
            if args.retention_screen:
                rv = res["retention_screen"]["valence"]
                ret_msg = (
                    f" | ret10 val(init={rv['both_initial_pos']}/6 "
                    f"ext={rv['both_extinction_pos']}/6 rel={rv['both_relearning_pos']}/6 "
                    f"sug={rv['both_retrained_minus_no_sugar_pos']}/6)"
                )
            print(
                f"[thr={da_thr} eta={eta}] ({res['elapsed_s']}s) "
                f"k1_sugarA={k1_sugA['mean_mv']:.2f}mV ({k1_sugA['nonzero_seeds']}/6) | "
                f"blank(PDM={bl['PDM-DN']:.2f}Hz stLR={bl['steer_LR']:+.3f} L/R={bl['left_over_right_ratio']:.3f}) | "
                f"triPDM=[{tp['min_hz']:.2f},{tp['mean_hz']:.2f}] | "
                f"sq150 val={sq['valence']['joint_pos']}/6 pdm-={sq['PDM-DN']['joint_neg']}/6 "
                f"fwd+={sq['forward']['joint_pos']}/6 lr+={sq['steer_LR']['joint_pos']}/6 | "
                f"tri val={tri['valence']['joint_pos']}/6 pdm-={tri['PDM-DN']['joint_neg']}/6 | "
                f"sqLR steer+={sqlr['steer_LR']['joint_pos']}/6{ret_msg}",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"runs": results}, indent=2) + "\n", encoding="utf-8")
    print(f"Saved report to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
