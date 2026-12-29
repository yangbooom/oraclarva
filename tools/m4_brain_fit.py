#!/usr/bin/env python3
"""M4 Step 2 Bilateral-Symmetry (--tie-pairs) & Learned-Valence Path Refit.

Wraps ``fit_l1em_celltype_scales.py`` without modifying it to refit
``fit_intact.json`` with:
  1) Strict bilateral homolog sign symmetry (``--tie-pairs`` + whitespace-safe
     bilateral homolog completion of free sign skids).
  2) Importance-ranked free signs on MBON -> PDM-DN and MBON -> steering
     (lv dVNC to T3+A1) downstream relays (preserving sensory/PN/LN/KC/MBIN/FB).
  3) Direct spiking open-loop conditioning-readout optimization (indexed
     retrieval across seeds 0-5 ONLY) for PDM-DN, forward, steer_LR, and
     valence alongside baseline PDM-DN, MDN touch, and stability constraints.
  4) Strict worker cap ``--workers <= 2``.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import re
import sys
import tarfile
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
import scipy.sparse as sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

import fit_l1em_celltype_scales as fit  # noqa: E402
from oraclarva import research_baseline  # noqa: E402
from oraclarva.brain_body import BrainContext  # noqa: E402
from oraclarva.brain_sim import BrainNetwork, BrainStepper, Plasticity, simulate  # noqa: E402
from oraclarva.cmaes import CMAES  # noqa: E402
import run_brain_odor_navigation as nav  # noqa: E402
import run_l1em_conditioning as cond  # noqa: E402

TRAIN_SEEDS = tuple(range(6))
MAX_WORKERS = 2
ARMS = ("sugarA", "sugarB", "punishA", "punishB")
_STATE: dict[str, Any] = {}

SKID_HOMOLOG_ALIASES: dict[str, str] = {
    "5745929": "16617920",   # BR ; Left posterior contralateral <-> BR ; Right
    "16617920": "5745929",
    "21250110": "9640873",   # A10j_a1l <-> A10j_a1r
    "9640873": "21250110",
    "13749806": "14034206",  # telegoro-2 left; Txx_t1r <-> telegoro-2 right; (ipsigoro lineage)
    "14034206": "13749806",
}

PDM_ANCHOR_SIGNS: dict[str, int] = {
    "5745929": 1,    # BR ; Left posterior contralateral
    "16617920": 1,   # BR ; Right
    "4664256": 1,    # PL: Pair 1_down pvl09_left
    "17326218": 1,   # PL: Pair 1_down pvl09_right
    "17038587": 1,   # MJ: LNM_downstream4_left
    "8065771": 1,    # MJ: LNM_downstream4_right
    "4680995": -1,   # LH bilateral axon 3_left
    "17806341": -1,  # LH bilateral axon 3_right
}

MDN_RELAY_SIGNS: dict[str, int] = {
    "8161148": 1,    # DALcm12 v ap 14_right
    "18551732": 1,   # DALcm12 v ap 14_left
    "16350988": 1,   # IK; Loopy_right
    "16445338": 1,   # IK; Loopy_left
}

# Unknown-sign (fast_sign=None) CM4 2-hop MBE5b_k1 -> PDM-DN relays (L/R pairs)
CM4_PDM_RELAYS: tuple[str, ...] = (
    "17379420",  # OL: CM4 ven ant 2 DNs_right
    "10411574",  # OL: CM4 ven ant 2 DNs_left
    "17537254",  # CM4 cen ant 1 right
    "19298644",  # CM4 cen ant 1 left
)


def _clean_homolog(name: str, by_name: dict[str, Any] | None = None, skid: str | None = None, name_of: dict[str, str] | None = None) -> str | None:
    if skid and skid in SKID_HOMOLOG_ALIASES and name_of:
        aliased = SKID_HOMOLOG_ALIASES[skid]
        if aliased in name_of:
            return name_of[aliased].strip()
    nm = name.strip()
    if by_name is not None:
        for pat, rep_map in (
            (r"(_)(left|right)$", {"left": "right", "right": "left"}),
            (r"(\s)(left|right)$", {"left": "right", "right": "left"}),
        ):
            cand = re.sub(pat, lambda m: m.group(1) + rep_map[m.group(2).lower()], nm, flags=re.I)
            if cand != nm and cand in by_name:
                return cand
    hom = fit.homolog_name(nm)
    if hom and (by_name is None or hom in by_name):
        return hom
    for pat, rep_map in (
        (r"(?<=[0-9_])([lLrR])$", {"l": "r", "r": "l", "L": "R", "R": "L"}),
        (r"(?<=[0-9])([lLrR])(?=\s|$|_|;)", {"l": "r", "r": "l", "L": "R", "R": "L"}),
    ):
        cand = re.sub(pat, lambda m: rep_map[m.group(1)], nm)
        if cand != nm and (by_name is None or cand in by_name):
            return cand
    return hom


def _pair_groups_clean(skids: list[str] | tuple[str, ...], names: dict[str, str]) -> list[list[int]]:
    pos = {names[s].strip(): i for i, s in enumerate(skids)}
    skid_pos = {s: i for i, s in enumerate(skids)}
    seen: set[int] = set()
    groups: list[list[int]] = []
    for i, s in enumerate(skids):
        if i in seen:
            continue
        j = None
        if s in SKID_HOMOLOG_ALIASES:
            j = skid_pos.get(SKID_HOMOLOG_ALIASES[s])
        if j is None:
            other = _clean_homolog(names[s], by_name=pos, skid=s, name_of=names)
            j = pos.get(other) if other else None
        group = [i] if j is None or j in seen or j == i else [i, j]
        seen.update(group)
        groups.append(group)
    return groups


def _load_extra_sets(state: dict[str, Any], pdm_gain: float) -> dict[str, Any]:
    with tarfile.open(fit.SNAPSHOT) as archive:
        raw = json.load(archive.extractfile("annotations_for_skeletons.json"))
    compiled = json.loads(fit.COMPILED.read_text(encoding="utf-8"))
    name_of = {n["skid"]: n["name"] for n in compiled["neurons"]}
    base = state["base"]
    members = lambda ann: base.ids(fit._members(raw, ann))  # noqa: E731
    left_set = set(members("mw left").tolist())
    right_set = set(members("mw right").tolist())
    mbon = state["groups"]["MBON"]
    app_set = set(members("mw MBON subclass_appetitive").tolist())
    av_set = set(members("mw MBON subclass_aversive").tolist())
    app_all = np.array([i for i in mbon if i in app_set], dtype=np.int64)
    av_all = np.array([i for i in mbon if i in av_set], dtype=np.int64)

    orn = fit._members(raw, "mw ORN")
    odor_a = base.ids(s for s in orn if name_of[s].split(" ")[0] in ("42a", "42b", "24a"))
    odor_b = base.ids(s for s in orn if name_of[s].split(" ")[0] in ("74a", "85c", "22c"))

    excluded = set(state["groups"]["MDN"].tolist()) | set(state["groups"]["dVNC_to_A8_A9"].tolist())
    steer_all = set(members(nav.STEERING_ANNOTATION).tolist()) - excluded
    steer_left = np.array(sorted(steer_all & left_set), dtype=np.int64)
    steer_right = np.array(sorted(steer_all & right_set), dtype=np.int64)

    return {
        "app_all": app_all,
        "av_all": av_all,
        "odor_a": odor_a,
        "odor_b": odor_b,
        "dan": base.ids(fit._members(raw, "mw MBIN subclass_DAN")),
        "sugar": base.ids(fit._members(raw, "sugar sensory")),
        "punish": base.ids(s for s in fit._members(raw, "mw MBIN subclass_DAN") if name_of[s].split(" ")[0] in ("MBE4a", "MBE4f", "MBE4h")),
        "odor_a_lr": (
            np.array([i for i in odor_a if i in left_set], dtype=np.int64),
            np.array([i for i in odor_a if i in right_set], dtype=np.int64),
        ),
        "odor_b_lr": (
            np.array([i for i in odor_b if i in left_set], dtype=np.int64),
            np.array([i for i in odor_b if i in right_set], dtype=np.int64),
        ),
        "steer_left": steer_left,
        "steer_right": steer_right,
        "pdm_gain": float(pdm_gain),
    }


def _collect_free_skids(
    init_path: Path,
    k_pdm_relays: int,
    k_steer_relays: int,
    shuffle: dict | None,
    include_unknown_mbons: bool = False,
    allow_fb_thaw: bool = False,
    symmetrize_downstream: bool = False,
    symmetrize_all_homologs: bool = False,
    protect_pdm_anchors: bool = False,
    allow_cm4_thaw: bool = False,
) -> tuple[tuple[str, ...], set[str]]:
    init = json.loads(init_path.read_text(encoding="utf-8"))
    init_free = list(init.get("fitted_free_signs", {}).keys())
    init_signs = init.get("fitted_free_signs", {})

    compiled = json.loads(fit.COMPILED.read_text(encoding="utf-8"))
    neurons = [n for n in compiled["neurons"] if n["winding_2023"]]
    name_of = {n["skid"]: n["name"] for n in neurons}
    by_name = {n["name"].strip(): n["skid"] for n in neurons}
    unknown_set = {
        n["skid"]
        for n in neurons
        if n["fast_sign"] is None and not n.get("modulatory") and not n.get("conflict")
    }

    base_state = fit.setup((), shuffle)
    extra = _load_extra_sets(base_state, 1.0)
    base = base_state["base"]
    n_scale = len(fit.CLASSES) + 1
    scale = fit.row_scale(np.array(init["best_x"][:n_scale], dtype=float), base_state)
    absW = (sparse.diags(scale * fit.W_BASE) @ base.contacts).tocsr()

    # Keep upstream sensory/PN/LN/KC/MBIN and motor dVNC/RGN classes out of newly thawed downstream set
    up_names = ["sensory", "PN", "LN", "KC", "MBIN", "dVNC", "RGN"]
    if not allow_fb_thaw:
        up_names.append("MB_FB_FF")
    upstream_classes = {
        i for i, (nm, _) in enumerate(fit.CLASSES) if nm in up_names
    }
    motor_excl = (
        set(base_state["groups"]["PDM-DN"].tolist())
        | set(base_state["groups"]["MDN"].tolist())
        | set(base_state["groups"]["dVNC_to_A8_A9"].tolist())
        | set(extra["steer_left"].tolist())
        | set(extra["steer_right"].tolist())
    )
    downstream_unknown = np.array(
        [
            (sk in unknown_set) and (int(base_state["cls"][idx]) not in upstream_classes) and (idx not in motor_excl)
            for idx, sk in enumerate(base.skids)
        ]
    )

    pdm = base_state["groups"]["PDM-DN"]
    stL, stR = extra["steer_left"], extra["steer_right"]
    u_pdm = np.zeros(absW.shape[0])
    u_pdm[pdm] = 1.0
    u_lr_abs = np.zeros(absW.shape[0])
    u_lr_abs[stL] = 1.0 / max(1, len(stL))
    u_lr_abs[stR] = 1.0 / max(1, len(stR))
    u_lr_diff = np.zeros(absW.shape[0])
    u_lr_diff[stL] = 1.0 / max(1, len(stL))
    u_lr_diff[stR] = -1.0 / max(1, len(stR))

    v_mb = np.zeros(absW.shape[0])
    v_mb[extra["app_all"]] = 1.0 / max(1, len(extra["app_all"]))
    v_mb[extra["av_all"]] = 1.0 / max(1, len(extra["av_all"]))
    v_av = np.zeros(absW.shape[0])
    v_av[extra["av_all"]] = 1.0 / max(1, len(extra["av_all"]))
    r1 = absW.T @ v_mb
    r1_av = absW.T @ v_av
    r2 = absW.T @ r1
    b_p1 = absW @ u_pdm
    b_p2 = absW @ b_p1
    b_s1 = absW @ u_lr_abs
    b_s2 = absW @ b_s1
    b_sd1 = np.abs(absW @ u_lr_diff)
    b_sd2 = np.abs(absW @ b_sd1)

    pdm_imp = r1 * (b_p1 + b_p2) + r2 * b_p1 + 2.0 * b_p1
    pdm_imp[~downstream_unknown] = 0.0
    pdm_imp[pdm] = 0.0
    pdm_av_imp = r1_av * (b_p1 + b_p2)
    pdm_av_imp[~downstream_unknown] = 0.0
    pdm_av_imp[pdm] = 0.0

    st_imp = r1 * (b_s1 + b_s2) + r2 * b_s1 + 2.0 * b_s1
    st_imp[~downstream_unknown] = 0.0
    st_imp[stL] = 0.0
    st_imp[stR] = 0.0
    st_lr_imp = r1 * (b_sd1 + b_sd2) + r1_av * (b_sd1 + b_sd2) * 3.0 + r2 * b_sd1
    st_lr_imp[~downstream_unknown] = 0.0
    st_lr_imp[stL] = 0.0
    st_lr_imp[stR] = 0.0

    added = [base.skids[i] for i in np.argsort(-pdm_imp)[:k_pdm_relays] if pdm_imp[i] > 0]
    added += [base.skids[i] for i in np.argsort(-pdm_av_imp)[: max(20, k_pdm_relays // 2)] if pdm_av_imp[i] > 0]
    added += [base.skids[i] for i in np.argsort(-st_imp)[:k_steer_relays] if st_imp[i] > 0]
    added += [base.skids[i] for i in np.argsort(-st_lr_imp)[: max(20, k_steer_relays // 2)] if st_lr_imp[i] > 0]
    if include_unknown_mbons:
        added += [base.skids[i] for i in base_state["groups"]["MBON"] if base.skids[i] in unknown_set]

    all_skids = list(init_free)
    for sk in added:
        if sk in unknown_set and sk not in all_skids:
            all_skids.append(sk)
    if symmetrize_downstream:
        for idx, is_d in enumerate(downstream_unknown):
            if is_d:
                sk = base.skids[idx]
                if sk not in all_skids:
                    all_skids.append(sk)
        if include_unknown_mbons:
            for idx in base_state["groups"]["MBON"]:
                sk = base.skids[idx]
                if sk in unknown_set and sk not in all_skids:
                    all_skids.append(sk)

    if symmetrize_all_homologs:
        known_signs = {
            n["skid"]: int(n["fast_sign"])
            for n in neurons
            if n["fast_sign"] in (-1, 1)
        }
        for sk in sorted(unknown_set):
            hom_sk = SKID_HOMOLOG_ALIASES.get(sk)
            if hom_sk is None:
                hom = _clean_homolog(name_of[sk], by_name=by_name, skid=sk, name_of=name_of)
                hom_sk = by_name.get(hom) if hom else None
            if hom_sk and hom_sk != sk:
                if hom_sk in unknown_set:
                    if sk not in all_skids:
                        all_skids.append(sk)
                    if hom_sk not in all_skids:
                        all_skids.append(hom_sk)
                elif hom_sk in known_signs and sk not in all_skids:
                    all_skids.append(sk)

    if protect_pdm_anchors:
        for sk in PDM_ANCHOR_SIGNS:
            if sk in unknown_set and sk not in all_skids:
                all_skids.append(sk)

    cm4_thaw_set: set[str] = set()
    if allow_cm4_thaw:
        for sk in CM4_PDM_RELAYS:
            if sk in unknown_set:
                cm4_thaw_set.add(sk)
                added.append(sk)
                if sk not in all_skids:
                    all_skids.append(sk)

    for sk in list(all_skids):
        hom_sk = SKID_HOMOLOG_ALIASES.get(sk)
        if hom_sk is None:
            hom = _clean_homolog(name_of[sk], by_name=by_name, skid=sk, name_of=name_of)
            hom_sk = by_name.get(hom) if hom else None
        if hom_sk and hom_sk in unknown_set and hom_sk not in all_skids:
            all_skids.append(hom_sk)

    thaw: set[str] = set(added)
    for sk in all_skids:
        idx = base.index.get(sk)
        if idx is not None and int(base_state["cls"][idx]) in upstream_classes and sk not in cm4_thaw_set:
            continue
        if sk in init_signs:
            hom_sk = SKID_HOMOLOG_ALIASES.get(sk)
            if hom_sk is None:
                hom = _clean_homolog(name_of[sk], by_name=by_name, skid=sk, name_of=name_of)
                hom_sk = by_name.get(hom) if hom else None
            if hom_sk and hom_sk in init_signs:
                if init_signs[sk] != init_signs[hom_sk]:
                    thaw.add(sk)
                    thaw.add(hom_sk)
        elif not symmetrize_downstream:
            # New skid: only thaw if its homolog was also NOT in init_signs (otherwise copy homolog's init_sign)
            hom_sk = SKID_HOMOLOG_ALIASES.get(sk)
            if hom_sk is None:
                hom = _clean_homolog(name_of[sk], by_name=by_name, skid=sk, name_of=name_of)
                hom_sk = by_name.get(hom) if hom else None
            if not (hom_sk and hom_sk in init_signs):
                thaw.add(sk)

    for grp in _pair_groups_clean(all_skids, name_of):
        if any(all_skids[i] in thaw for i in grp):
            for i in grp:
                thaw.add(all_skids[i])

    return tuple(all_skids), thaw


def _precompute_km(
    init_path: Path,
    shuffle: dict | None,
    eta: float,
    da_threshold: float,
    bg_hz: float,
    bg_mv: float,
    pdm_gain: float,
    x_scale_override: np.ndarray | None = None,
    x_sign_override: dict[str, int] | None = None,
    split_orders: bool = False,
) -> dict[Any, np.ndarray]:
    """Train AB and BA 10-slot conditioning once per seed to obtain km per arm (or per arm, order)."""
    import m4_brain_search as ms  # noqa: PLC0415

    ctx = BrainContext.load(str(init_path), bg_hz, bg_mv, {"PDM-DN": pdm_gain})
    if x_sign_override is not None:
        merged_signs = dict(ctx.fitted.get("fitted_free_signs", {}))
        merged_signs.update(x_sign_override)
        ctx.fitted["fitted_free_signs"] = merged_signs
        base_idx = ctx.state["base"].index
        ctx.state["free_skids"] = [sk for sk in merged_signs if sk in base_idx]
        ctx.state["free_idx"] = np.array([base_idx[sk] for sk in ctx.state["free_skids"]], dtype=np.int64)
        ctx.free_signs = np.array([merged_signs[sk] for sk in ctx.state["free_skids"]], dtype=np.int8)
    if shuffle is not None:
        st_shuf = fit.setup(tuple(ctx.fitted.get("fitted_free_signs", {})), shuffle)
        ctx.state["base"] = st_shuf["base"]
    if x_scale_override is not None:
        ctx.scale = fit.row_scale(x_scale_override, ctx.state)
    cond._setup(str(init_path), eta, bg_hz, bg_mv, da_threshold)
    st = cond._S
    if shuffle is not None:
        st["state"] = fit.setup(tuple(ctx.fitted.get("fitted_free_signs", {})), shuffle)

    out: dict[Any, np.ndarray] = {}
    for s in TRAIN_SEEDS:
        net = ctx.network(s)
        links = net.contacts[st["dan"]][:, st["mbon"]].toarray()
        mod = links / np.maximum(links.sum(axis=1, keepdims=True), 1.0)
        pl = Plasticity(st["kc"], st["mbon"], st["dan"], mod, eta=eta, da_threshold=da_threshold, learn=True)
        stripped = pl.attach(net)
        km0 = pl.km_initial.copy()
        for arm in ((*ARMS, "omit") if split_orders or True else ARMS):
            kms = []
            for order in (("AB",) if arm == "omit" else ("AB", "BA")):
                pl.km[:] = km0
                pl.learn = True
                sched = ms._schedule_10slot(st, order, arm)
                for t in range(3):
                    simulate(
                        stripped,
                        10000.0,
                        seed=s * 100 + t,
                        plasticity=pl,
                        background_hz=ctx.background_hz,
                        background_weight_mv=ctx.background_mv,
                        **sched,
                    )
                kms.append(pl.km.copy())
            if split_orders:
                if len(kms) == 2:
                    out[s, arm, "AB"] = kms[0]
                    out[s, arm, "BA"] = kms[1]
                    out[s, arm, "AVG"] = 0.5 * (kms[0] + kms[1])
                else:
                    out[s, arm, "AVG"] = kms[0]
            else:
                out[s, arm] = 0.5 * (kms[0] + kms[-1])
    return out


def _apply_pdm_gain(net: BrainNetwork, pdm_idx: np.ndarray, pdm_gain: float) -> BrainNetwork:
    if pdm_gain == 1.0:
        return net
    col = np.ones(net.weights.shape[1], dtype=float)
    col[pdm_idx] = pdm_gain
    w = (net.weights @ sparse.diags(col)).tocsr()
    return BrainNetwork(skids=net.skids, signs=net.signs, weights=w, contacts=net.contacts)


def _scale_kc_mbon(net: BrainNetwork, kc_idx: np.ndarray, cols: np.ndarray, factor: float) -> BrainNetwork:
    w = net.weights.copy()
    col_set = set(cols.tolist())
    for r in kc_idx:
        start, end = int(w.indptr[r]), int(w.indptr[r + 1])
        for p in range(start, end):
            if int(w.indices[p]) in col_set:
                w.data[p] *= factor
    return BrainNetwork(skids=net.skids, signs=net.signs, weights=w, contacts=net.contacts)


def _bake_km(net: BrainNetwork, kc_idx: np.ndarray, mbon_idx: np.ndarray, km: np.ndarray) -> BrainNetwork:
    w = net.weights.tolil(copy=True)
    sub = net.weights[kc_idx][:, mbon_idx].toarray()
    rows, cols = np.nonzero(sub)
    for a, b in zip(rows, cols):
        w[int(kc_idx[a]), int(mbon_idx[b])] = float(km[a, b])
    baked = w.tocsr()
    baked.eliminate_zeros()
    return BrainNetwork(skids=net.skids, signs=net.signs, weights=baked, contacts=net.contacts)


def _init_worker(
    free_sign_skids: tuple[str, ...],
    shuffle: dict | None,
    bg_hz: float,
    bg_mv: float,
    orn_bg_hz: float | None,
    pdm_gain: float,
    km_table: dict[tuple[int, str], np.ndarray] | None,
    live_plasticity: bool,
    proxy_mode: bool,
    proxy_factor: float,
    proxy_ms: int,
    w_pdm: float,
    w_lr: float,
    eta: float,
    da_threshold: float,
    check_omit: bool,
    pdm_floor: float,
    tri_pdm_floor: float | None,
    lr_bias_penalty: float,
    tri_lr_target: bool,
    tri_transducer_hz: float,
    tri_inhibition_scale: float,
    split_orders: bool,
    x_fixed: np.ndarray,
    free_dims: np.ndarray,
    dim_groups: list[list[int]],
    cma_free_dims: np.ndarray,
    cma_dim_groups: list[list[int]],
    x_init_scale: np.ndarray,
    mbon_floor: float | None,
    w_val: float = 1.0,
    rew_a_weight: float = 1.0,
    joint_weight: float = 0.0,
    omit_weight: float = 1.0,
) -> None:
    st = fit.setup(free_sign_skids, shuffle)
    st.update(_load_extra_sets(st, pdm_gain))
    st["km_table"] = km_table
    st["live_plasticity"] = bool(live_plasticity)
    st["proxy_mode"] = bool(proxy_mode)
    st["proxy_factor"] = float(proxy_factor)
    st["proxy_ms"] = int(proxy_ms)
    st["w_pdm"] = float(w_pdm)
    st["w_lr"] = float(w_lr)
    st["eta"] = float(eta)
    st["da_threshold"] = float(da_threshold)
    st["check_omit"] = bool(check_omit)
    st["pdm_floor"] = float(pdm_floor)
    st["tri_pdm_floor"] = float(pdm_floor if tri_pdm_floor is None else tri_pdm_floor)
    st["lr_bias_penalty"] = float(lr_bias_penalty)
    st["tri_lr_target"] = bool(tri_lr_target)
    st["tri_transducer_hz"] = float(tri_transducer_hz)
    st["tri_inhibition_scale"] = float(tri_inhibition_scale)
    st["split_orders"] = bool(split_orders)
    st["x_fixed"] = np.asarray(x_fixed, dtype=float)
    st["free_dims"] = np.asarray(free_dims, dtype=np.int64)
    st["dim_groups"] = [np.asarray(g, dtype=np.int64) for g in dim_groups]
    st["cma_free_dims"] = np.asarray(cma_free_dims, dtype=np.int64)
    st["cma_dim_groups"] = [np.asarray(g, dtype=np.int64) for g in cma_dim_groups]
    st["x_init_scale"] = np.asarray(x_init_scale, dtype=float)
    st["mbon_floor"] = None if mbon_floor is None else float(mbon_floor)
    st["w_val"] = float(w_val)
    st["rew_a_weight"] = float(rew_a_weight)
    st["joint_weight"] = float(joint_weight)
    st["omit_weight"] = float(omit_weight)
    st["background"] = {
        "background_hz": fit.background_rates(st, bg_hz, orn_bg_hz),
        "background_weight_mv": bg_mv,
    }
    _STATE.update(st)


def _indexed_probe(
    net: BrainNetwork,
    seed: int,
    bg_hz_arr: np.ndarray,
    bg_mv: float,
    orn_ids: np.ndarray | None,
    odor_lr: tuple[np.ndarray, np.ndarray],
    groups: dict[str, np.ndarray],
    params: dict[str, Any],
    *,
    lr_asym: bool = False,
    duration_ms: int = 2000,
    settle_ms: int = 500,
    tri_lr: bool = False,
    tri_transducer_hz: float = 64000.0,
    tri_inhibition_scale: float = 0.012,
) -> dict[str, float]:
    """Fast indexed open-loop probe matching m4_brain_search."""
    from oraclarva.brain_body import OrnTransducer  # noqa: PLC0415

    stepper = BrainStepper(net, seed=seed, background_hz=bg_hz_arr, background_weight_mv=bg_mv)
    stepper.enable_indexed_retrieval()
    if tri_lr:
        tkw = {"beta": 1.0, "tau_s": 1.0, "inhibition_scale": float(tri_inhibition_scale)}
        t_l = OrnTransducer(stepper, odor_lr[0], gain_hz=float(tri_transducer_hz), seed=seed, **tkw)
        t_r = OrnTransducer(stepper, odor_lr[1], gain_hz=float(tri_transducer_hz), seed=seed + 7919, **tkw)
        t_l.reset(0.5)
        t_r.reset(0.5)
        stepper.advance(1000.0, None)
        counts = np.zeros(len(net.skids), dtype=np.int64)
        for step in range(1000, 3000):
            tri = 0.5 + 0.0001 * max(0, 1000 - abs(step - 1999))
            delta = tri - 0.5
            rates: dict[int, float] = {}
            rates.update(t_l(0.5 + 1.2 * delta, 0.001))
            rates.update(t_r(0.5 + 0.8 * delta, 0.001))
            counts += stepper.advance(1.0, rates or None)
        rates_hz = counts / 2.0
    else:
        tkw = {k: v for k, v in params["transducer_kw"].items() if v is not None}
        if tkw.get("beta", 0.7) == 1.0 and tkw.get("log_c0") is None:
            if settle_ms > 0:
                stepper.advance(float(settle_ms), None)
            active_rates: dict[int, float] | None = None
            if orn_ids is not None:
                left_set = set(odor_lr[0].tolist())
                active_rates = {
                    int(idx): (150.0 if (not lr_asym or int(idx) in left_set) else 75.0)
                    for idx in orn_ids
                }
            counts = stepper.advance(float(duration_ms - settle_ms), active_rates)
            rates_hz = counts / ((duration_ms - settle_ms) / 1000.0)
        else:
            t_l = OrnTransducer(stepper, odor_lr[0], gain_hz=params["transducer_hz"], seed=seed, **tkw)
            t_r = OrnTransducer(stepper, odor_lr[1], gain_hz=params["transducer_hz"], seed=seed + 7919, **tkw)
            t_l.reset(0.5)
            t_r.reset(0.5)

            counts = np.zeros(len(net.skids), dtype=np.int64)
            left_set = set(odor_lr[0].tolist())
            for step in range(duration_ms):
                rates = {}
                rates.update(t_l(0.5, 0.001))
                rates.update(t_r(0.5, 0.001))
                if orn_ids is not None and settle_ms <= step < duration_ms:
                    for idx in orn_ids:
                        r = 150.0 if (not lr_asym or int(idx) in left_set) else 75.0
                        rates[int(idx)] = rates.get(int(idx), 0.0) + r
                c = stepper.advance(1.0, rates or None)
                if step >= settle_ms:
                    counts += c
            rates_hz = counts / ((duration_ms - settle_ms) / 1000.0)
    out = {k: float(rates_hz[idx].mean()) for k, idx in groups.items()}
    out["valence"] = out["app"] - out["av"]
    out["steer_LR"] = out["left"] - out["right"]
    return out


def _evaluate(
    x: np.ndarray,
    seeds: tuple[int, ...] = TRAIN_SEEDS,
    side: str = "left",
    state: dict | None = None,
    detail: bool = False,
):
    s = state or _STATE
    x = np.asarray(x, dtype=float)
    n_scale = len(fit.CLASSES) + 1
    scale = fit.row_scale(x[:n_scale], s)
    free_idx = s["free_idx"]
    free_signs = np.where(x[n_scale : n_scale + free_idx.size] >= 0.0, 1, -1).astype(np.int8)

    grp = s["groups"]
    pdm_idx = grp["PDM-DN"]
    fwd_idx = grp["dVNC_to_A8_A9"]
    mdn_idx = grp["MDN"]
    kc_idx, mbon_idx = s["kc_all"], grp["MBON"]
    bg = s["background"]
    bg_hz_arr, bg_mv = bg["background_hz"], bg["background_weight_mv"]
    ref_p = research_baseline.baseline()["parameters"]

    probe_groups = {
        "app": s["app_all"],
        "av": s["av_all"],
        "dan": s["dan"],
        "pun_dan": s["punish"],
        "PDM-DN": pdm_idx,
        "forward": fwd_idx,
        "left": s["steer_left"],
        "right": s["steer_right"],
    }

    odor = s["odor_left"] if side == "left" else s["odor_right"]
    kc_ipsi = s["kc_left"] if side == "left" else s["kc_right"]
    kc_contra = s["kc_right"] if side == "left" else s["kc_left"]

    total_stab = 0.0
    pdm_4c = np.zeros((len(seeds), 4))
    tri_pdm_4c = np.zeros((len(seeds), 4))
    val_4c = np.zeros((len(seeds), 4))
    tri_val_4c = np.zeros((len(seeds), 4))
    fwd_4c = np.zeros((len(seeds), 4))
    lr_4c = np.zeros((len(seeds), 4))
    tri_lr_4c = np.zeros((len(seeds), 4))
    lr_refs: list[float] = []
    bilat_lrs: list[float] = []
    rows = []

    for si, seed in enumerate(seeds):
        signs = s["signs"][seed].copy()
        signs[free_idx] = free_signs
        net = s["base"].reweighted(signs=signs, row_scale=scale, w_syn_mv=fit.W_BASE)
        net = _apply_pdm_gain(net, pdm_idx, s["pdm_gain"])

        # Stability / touch / KC laterality checks
        run = lambda inp: simulate(net, 800.0, inp, (0.0, 500.0), seed=seed, late_from_ms=600.0, **bg)  # noqa: E731
        b = run({})
        o = run({int(i): 150.0 for i in odor})
        t = run({int(i): 150.0 for i in grp["touch_II_III"]})

        def excess(r):
            e = (r.late_counts.sum() - b.late_counts.sum()) / max(1, r.spike_counts.sum())
            return float(max(0.0, e - 0.02))

        late = excess(o) + excess(t)
        ipsi = float((o.spike_counts[kc_ipsi] > 0).mean())
        contra = float((o.spike_counts[kc_contra] > 0).mean())
        mdn_ref = float(b.rates_hz()[mdn_idx].mean())
        mdn_touch = float(t.rates_hz()[mdn_idx].mean() - mdn_ref)
        mdn_odor = float(o.rates_hz()[mdn_idx].mean() - mdn_ref)
        pdm_ref = float(b.rates_hz()[pdm_idx].mean())
        fwd_ref = float(b.rates_hz()[fwd_idx].mean())
        lr_ref = float(b.rates_hz()[s["steer_left"]].mean() - b.rates_hz()[s["steer_right"]].mean())
        odor_lr = float(o.rates_hz()[s["steer_left"]].mean() - o.rates_hz()[s["steer_right"]].mean() - lr_ref)
        if side == "right":
            odor_lr = -odor_lr

        stab = (
            50.0 * late
            + 5.0 * float(late > 0)
            + fit._hinge(ipsi, 0.03, 0.16, 0.03)
            + fit._hinge(contra, None, 0.2 * ipsi, 0.01)
            + 2.0 * fit._hinge(mdn_touch, 4.0, None, 1.5)
            + fit._hinge(mdn_odor, None, 3.0, 2.0)
            + 2.5 * fit._hinge(pdm_ref, 8.5, 26.0, 3.0)
            + fit._hinge(fwd_ref, 0.4, 2.5, 0.3)
            + fit._hinge(odor_lr, 0.3, None, 0.3)
        )
        lr_bias_w = float(s.get("lr_bias_penalty", 0.0))
        lr_refs.append(lr_ref)
        if lr_bias_w > 0.0:
            stab += 0.25 * lr_bias_w * fit._hinge(abs(lr_ref), None, 0.25, 0.20)
        # Open-loop square150 (bilateral + L>R) conditioning readout across 4 arms
        vals = {}
        vals_lr = {}
        vals_sqlr = {}
        pdm_floor_vals = []
        tri_pdm_floor_vals = []
        pdm_floor = float(s.get("pdm_floor", 3.5))
        tri_pdm_floor = float(s.get("tri_pdm_floor", pdm_floor))
        if s.get("proxy_mode"):
            pf = float(s.get("proxy_factor", 0.15))
            dur_ms = int(s.get("proxy_ms", 1200)) if not detail else 2000
            set_ms = (300 if dur_ms <= 1200 else 500)
            p_nets = {
                "omit": net,
                "avDep": _scale_kc_mbon(net, kc_idx, s["av_all"], pf),
                "appDep": _scale_kc_mbon(net, kc_idx, s["app_all"], pf),
            }
            for tag, pnet in p_nets.items():
                for oname, oids, olr in (("A", s["odor_a"], s["odor_a_lr"]), ("B", s["odor_b"], s["odor_b_lr"])):
                    vals[tag, oname] = _indexed_probe(
                        pnet, seed, bg_hz_arr, bg_mv, oids, olr, probe_groups, ref_p,
                        lr_asym=False, duration_ms=dur_ms, settle_ms=set_ms,
                    )
                    vals_lr[tag, oname] = _indexed_probe(
                        pnet, seed, bg_hz_arr, bg_mv, oids, olr, probe_groups, ref_p,
                        lr_asym=True, duration_ms=dur_ms, settle_ms=set_ms,
                    )
            pdm_floor_vals.extend([
                vals["omit", "A"]["PDM-DN"],
                vals["omit", "B"]["PDM-DN"],
                2.0 * vals["avDep", "A"]["PDM-DN"],
                2.0 * vals["avDep", "B"]["PDM-DN"],
            ])
            stab += 2.0 * sum(fit._hinge(pv, pdm_floor, None, 1.5) for pv in pdm_floor_vals) / len(pdm_floor_vals)
            stab += fit._hinge(vals["omit", "A"]["PDM-DN"] - pdm_ref, None, -1.0, 1.0)
            stab += fit._hinge(vals["omit", "B"]["PDM-DN"] - pdm_ref, None, -1.0, 1.0)
            stab += 8.0 * fit._hinge(vals["omit", "A"]["dan"], None, 4.5, 1.5)
            stab += 8.0 * fit._hinge(vals["omit", "B"]["dan"], None, 8.5, 2.0)
            stab += 8.0 * fit._hinge(vals["omit", "A"]["pun_dan"], None, 2.5, 1.0)
            stab += 8.0 * fit._hinge(vals["omit", "B"]["pun_dan"], None, 3.0, 1.0)
            stab += 3.0 * fit._hinge(vals["omit", "A"]["av"], None, 5.0, 2.0)
            total_stab += stab
            contrasts = [
                ("avDep", "omit", "A", +1.0),
                ("avDep", "omit", "B", +1.0),
                ("omit", "appDep", "A", +1.0),
                ("omit", "appDep", "B", +1.0),
            ]
        else:
            if s.get("live_plasticity"):
                links = net.contacts[s["dan"]][:, mbon_idx].toarray()
                mod = links / np.maximum(links.sum(axis=1, keepdims=True), 1.0)
                pl = Plasticity(kc_idx, mbon_idx, s["dan"], mod, eta=s["eta"], da_threshold=s["da_threshold"], learn=True)
                stripped = pl.attach(net)
                km0 = pl.km_initial.copy()
                oA_r = {int(i): 150.0 for i in s["odor_a"]}
                oB_r = {int(i): 150.0 for i in s["odor_b"]}
                sug_r = {int(i): 150.0 for i in s["sugar"]}
                pun_r = {int(i): 150.0 for i in s["punish"]}
                av_set = set(s["av_all"].tolist())
                app_set = set(s["app_all"].tolist())
                av_mbon_cols = np.array([i for i, gi in enumerate(mbon_idx) if int(gi) in av_set], dtype=np.int64)
                app_mbon_cols = np.array([i for i, gi in enumerate(mbon_idx) if int(gi) in app_set], dtype=np.int64)
                if s.get("check_omit"):
                    pl.km[:] = km0
                    pl.learn = True
                    for c in range(3):
                        simulate(stripped, 6000.0, oA_r, (0.0, 2000.0), seed=seed * 100 + c, plasticity=pl, extra_inputs=((oB_r, (3000.0, 5000.0)),), **bg)
                    omit_av_dw = float((km0 - pl.km)[:, av_mbon_cols].sum())
                    omit_app_dw = float((km0 - pl.km)[:, app_mbon_cols].sum())
                    stab += 2.0 * fit._hinge(omit_av_dw, 14.0, 35.0, 8.0)
                    stab += 4.0 * fit._hinge(omit_app_dw, None, 5.0, 2.0)
            elif s.get("check_omit") and s.get("km_table") is not None:
                av_set = set(s["av_all"].tolist())
                app_set = set(s["app_all"].tolist())
                av_mbon_cols = np.array([i for i, gi in enumerate(mbon_idx) if int(gi) in av_set], dtype=np.int64)
                app_mbon_cols = np.array([i for i, gi in enumerate(mbon_idx) if int(gi) in app_set], dtype=np.int64)
                km0 = net.weights[kc_idx][:, mbon_idx].toarray()
                om_key = (seed, "omit", "AVG") if s.get("split_orders") else (seed, "omit")
                sA_key = (seed, "sugarA", "AVG") if s.get("split_orders") else (seed, "sugarA")
                if om_key in s["km_table"] and sA_key in s["km_table"]:
                    omit_av_dw = float((km0 - s["km_table"][om_key])[:, av_mbon_cols].sum())
                    omit_app_dw = float((km0 - s["km_table"][om_key])[:, app_mbon_cols].sum())
                    sugA_av_dw = float((km0 - s["km_table"][sA_key])[:, av_mbon_cols].sum())
                    omit_w = float(s.get("omit_weight", 1.0))
                    stab += omit_w * 2.0 * fit._hinge(omit_av_dw, 14.0, 35.0, 8.0)
                    stab += omit_w * 4.0 * fit._hinge(omit_app_dw, None, 5.0, 2.0)
                    stab += omit_w * 2.0 * fit._hinge(sugA_av_dw, 50.0, None, 15.0)
                    stab += omit_w * 3.0 * fit._hinge(sugA_av_dw - omit_av_dw, 35.0, None, 12.0)
            for arm in ARMS:
                if s.get("live_plasticity"):
                    pl.km[:] = km0
                    pl.learn = True
                    first_o = oA_r if arm.endswith("A") else oB_r
                    second_o = oB_r if arm.endswith("A") else oA_r
                    reinf_r = sug_r if arm.startswith("sugar") else pun_r
                    for c in range(3):
                        simulate(
                            stripped,
                            6000.0,
                            first_o,
                            (0.0, 2000.0),
                            seed=seed * 100 + c,
                            plasticity=pl,
                            extra_inputs=((reinf_r, (0.0, 2000.0)), (second_o, (3000.0, 5000.0))),
                            **bg,
                        )
                    if arm == "sugarA" and s.get("check_omit"):
                        sugA_av_dw = float((km0 - pl.km)[:, av_mbon_cols].sum())
                        stab += 2.0 * fit._hinge(sugA_av_dw, 50.0, None, 15.0)
                        stab += 3.0 * fit._hinge(sugA_av_dw - omit_av_dw, 35.0, None, 12.0)
                    pl.learn = False
                    baked = pl.bake(stripped)
                    baked_ab = baked_ba = baked
                elif s.get("split_orders"):
                    baked = _bake_km(net, kc_idx, mbon_idx, s["km_table"][seed, arm, "AVG"])
                    baked_ab = _bake_km(net, kc_idx, mbon_idx, s["km_table"][seed, arm, "AB"])
                    baked_ba = _bake_km(net, kc_idx, mbon_idx, s["km_table"][seed, arm, "BA"])
                else:
                    baked = _bake_km(net, kc_idx, mbon_idx, s["km_table"][seed, arm])
                    baked_ab = baked_ba = baked
                sq_dur = 3000 if detail else 2000
                sq_set = 1000 if detail else 500
                use_split = bool(s.get("split_orders")) and not s.get("live_plasticity") and detail
                for oname, oids, olr in (("A", s["odor_a"], s["odor_a_lr"]), ("B", s["odor_b"], s["odor_b_lr"])):
                    if use_split:
                        sq_ab = _indexed_probe(
                            baked_ab, seed, bg_hz_arr, bg_mv, oids, olr, probe_groups, ref_p,
                            lr_asym=False, duration_ms=sq_dur, settle_ms=sq_set,
                        )
                        sq_ba = _indexed_probe(
                            baked_ba, seed, bg_hz_arr, bg_mv, oids, olr, probe_groups, ref_p,
                            lr_asym=False, duration_ms=sq_dur, settle_ms=sq_set,
                        )
                        vals[arm, oname] = {k: 0.5 * (sq_ab[k] + sq_ba[k]) for k in sq_ab}
                    else:
                        vals[arm, oname] = _indexed_probe(
                            baked, seed, bg_hz_arr, bg_mv, oids, olr, probe_groups, ref_p,
                            lr_asym=False, duration_ms=sq_dur, settle_ms=sq_set,
                        )
                    pdm_floor_vals.append(vals[arm, oname]["PDM-DN"])
                    if use_split:
                        sqlr_ab = _indexed_probe(
                            baked_ab, seed, bg_hz_arr, bg_mv, oids, olr, probe_groups, ref_p,
                            lr_asym=True, duration_ms=sq_dur, settle_ms=sq_set,
                        )
                        sqlr_ba = _indexed_probe(
                            baked_ba, seed, bg_hz_arr, bg_mv, oids, olr, probe_groups, ref_p,
                            lr_asym=True, duration_ms=sq_dur, settle_ms=sq_set,
                        )
                        vals_sqlr[arm, oname] = {k: 0.5 * (sqlr_ab[k] + sqlr_ba[k]) for k in sqlr_ab}
                    else:
                        vals_sqlr[arm, oname] = _indexed_probe(
                            baked, seed, bg_hz_arr, bg_mv, oids, olr, probe_groups, ref_p,
                            lr_asym=True, duration_ms=sq_dur, settle_ms=sq_set,
                        )
                    if s.get("tri_lr_target"):
                        if use_split:
                            p_ab = _indexed_probe(
                                baked_ab, seed, bg_hz_arr, bg_mv, oids, olr, probe_groups, ref_p,
                                tri_lr=True,
                                tri_transducer_hz=float(s.get("tri_transducer_hz", 48000.0)),
                                tri_inhibition_scale=float(s.get("tri_inhibition_scale", 0.05)),
                            )
                            p_ba = _indexed_probe(
                                baked_ba, seed, bg_hz_arr, bg_mv, oids, olr, probe_groups, ref_p,
                                tri_lr=True,
                                tri_transducer_hz=float(s.get("tri_transducer_hz", 48000.0)),
                                tri_inhibition_scale=float(s.get("tri_inhibition_scale", 0.05)),
                            )
                            vals_lr[arm, oname] = {k: 0.5 * (p_ab[k] + p_ba[k]) for k in p_ab}
                        else:
                            vals_lr[arm, oname] = _indexed_probe(
                                baked, seed, bg_hz_arr, bg_mv, oids, olr, probe_groups, ref_p,
                                tri_lr=True,
                                tri_transducer_hz=float(s.get("tri_transducer_hz", 48000.0)),
                                tri_inhibition_scale=float(s.get("tri_inhibition_scale", 0.05)),
                            )
                        tri_pdm_floor_vals.append(vals_lr[arm, oname]["PDM-DN"])
                    else:
                        vals_lr[arm, oname] = vals_sqlr[arm, oname]
            stab += 2.0 * sum(fit._hinge(pv, pdm_floor, None, 1.5) for pv in pdm_floor_vals) / len(pdm_floor_vals)
            if tri_pdm_floor_vals:
                stab += 2.5 * sum(fit._hinge(pv, tri_pdm_floor, None, 1.5) for pv in tri_pdm_floor_vals) / len(tri_pdm_floor_vals)
                stab += 1.5 * fit._hinge(min(tri_pdm_floor_vals), 0.75 * tri_pdm_floor, None, 1.0)
            if lr_bias_w > 0.0 and vals:
                bilat_lrs.extend(float(v["steer_LR"]) for v in vals.values())
                stab += 0.15 * lr_bias_w * sum(
                    fit._hinge(abs(v["steer_LR"]), None, 0.25, 0.20) for v in vals.values()
                ) / len(vals)
            # Preserve chemotactic suppression: odor A PDM-DN below resting baseline
            stab += fit._hinge(vals["sugarA", "A"]["PDM-DN"] - pdm_ref, None, -0.5, 1.0)
            # Guard DAN firing during odor probes so km_refresh stays stable
            stab += 6.0 * fit._hinge(vals["sugarA", "A"]["dan"], None, 4.5, 1.5)
            stab += 6.0 * fit._hinge(vals["sugarA", "B"]["dan"], None, 7.5, 2.0)
            stab += 6.0 * fit._hinge(vals["sugarA", "B"]["pun_dan"], None, 3.0, 1.0)
            total_stab += stab

            # 4 contrasts: (rewA, rewB, punA, punB)
            contrasts = [
                ("sugarA", "sugarB", "A", +1.0),
                ("sugarA", "sugarB", "B", -1.0),
                ("punishA", "punishB", "A", -1.0),
                ("punishA", "punishB", "B", +1.0),
            ]
        for ci, (a1, a2, oname, sgn) in enumerate(contrasts):
            pdm_4c[si, ci] = sgn * (vals[a1, oname]["PDM-DN"] - vals[a2, oname]["PDM-DN"])
            tri_pdm_4c[si, ci] = sgn * (vals_lr[a1, oname]["PDM-DN"] - vals_lr[a2, oname]["PDM-DN"])
            val_4c[si, ci] = sgn * (vals[a1, oname]["valence"] - vals[a2, oname]["valence"])
            tri_val_4c[si, ci] = sgn * (vals_lr[a1, oname]["valence"] - vals_lr[a2, oname]["valence"])
            fwd_4c[si, ci] = sgn * (vals[a1, oname]["forward"] - vals[a2, oname]["forward"])
            if s.get("proxy_mode"):
                lr_4c[si, ci] = sgn * (vals_lr[a1, oname]["steer_LR"] - vals_lr[a2, oname]["steer_LR"])
            else:
                lr_4c[si, ci] = sgn * (vals_sqlr[a1, oname]["steer_LR"] - vals_sqlr[a2, oname]["steer_LR"])
                tri_lr_4c[si, ci] = sgn * (vals_lr[a1, oname]["steer_LR"] - vals_lr[a2, oname]["steer_LR"])

        row_d = {
            "seed": seed,
            "stab_loss": round(stab, 3),
            "pdm_ref_hz": round(pdm_ref, 2),
            "fwd_ref_hz": round(fwd_ref, 2),
            "mdn_touch_hz": round(mdn_touch, 2),
            "lr_ref_hz": round(lr_ref, 3),
            "odor_lr_hz": round(odor_lr, 2),
            "sq150_valence_4c": np.round(val_4c[si], 3).tolist(),
            "sq150_pdm_4c": np.round(pdm_4c[si], 3).tolist(),
            "sq150_fwd_4c": np.round(fwd_4c[si], 3).tolist(),
            "sqLR_steer_4c": np.round(lr_4c[si], 3).tolist(),
        }
        if s.get("tri_lr_target"):
            row_d["tri_pdm_4c"] = np.round(tri_pdm_4c[si], 3).tolist()
            row_d["tri_valence_4c"] = np.round(tri_val_4c[si], 3).tolist()
            row_d["tri_steer_4c"] = np.round(tri_lr_4c[si], 3).tolist()
            if tri_pdm_floor_vals:
                row_d["tri_pdm_min_hz"] = round(float(min(tri_pdm_floor_vals)), 3)
                row_d["tri_pdm_mean_hz"] = round(float(np.mean(tri_pdm_floor_vals)), 3)
        rows.append(row_d)

    # Objectives across all 6 seeds:
    # PDM-DN wants < 0 on all 4 contrasts; valence > 0; forward > 0; steer_LR > 0
    if s.get("proxy_mode"):
        pdm_loss = float(
            np.mean(np.maximum(0.0, 1.20 + pdm_4c) ** 2)
            + np.mean(np.maximum(0.0, 0.40 + pdm_4c) ** 2)
            + np.max(np.maximum(0.0, 0.40 + pdm_4c) ** 2)
        )
        lr_loss = float(
            np.mean(np.maximum(0.0, 0.25 - lr_4c) ** 2) * 16.0
            + np.max(np.maximum(0.0, 0.10 - lr_4c) ** 2) * 16.0
        )
        fwd_loss = float(np.mean(np.maximum(0.0, 0.10 - fwd_4c) ** 2) * 10.0)
        val_loss = float(np.mean(np.maximum(0.0, 0.80 - val_4c) ** 2))
        w_pdm = float(s.get("w_pdm", 5.0))
        w_lr = float(s.get("w_lr", 2.5))
        w_val = float(s.get("w_val", 1.0))
        rew_a_w = float(s.get("rew_a_weight", 1.0))
        joint_w = float(s.get("joint_weight", 0.0))
        if rew_a_w != 1.0:
            pdm_loss += float(0.4 * (rew_a_w - 1.0) * np.mean(np.maximum(0.0, 0.80 + pdm_4c[:, 0]) ** 2))
            lr_loss += float(0.6 * (rew_a_w - 1.0) * np.mean(np.maximum(0.0, 0.20 - lr_4c[:, 0]) ** 2) * 16.0)
            val_loss += float(0.4 * (rew_a_w - 1.0) * np.mean(np.maximum(0.0, 0.80 - val_4c[:, 0]) ** 2))
        if joint_w > 0.0:
            pdm_loss += joint_w * float(np.mean(np.maximum(0.0, 0.30 + np.max(pdm_4c, axis=1)) ** 2))
            lr_loss += joint_w * float(np.mean(np.maximum(0.0, 0.08 - np.min(lr_4c, axis=1)) ** 2) * 25.0)
    else:
        sq_pdm_loss = float(
            np.mean(np.maximum(0.0, 1.50 + pdm_4c) ** 2)
            + 0.75 * np.mean(np.maximum(0.0, 0.60 + pdm_4c) ** 2)
            + 0.75 * np.max(np.maximum(0.0, 0.60 + pdm_4c) ** 2)
        )
        if s.get("tri_lr_target"):
            tri_pdm_loss = float(
                np.mean(np.maximum(0.0, 1.30 + tri_pdm_4c) ** 2)
                + 0.85 * np.mean(np.maximum(0.0, 0.50 + tri_pdm_4c) ** 2)
                + 0.85 * np.max(np.maximum(0.0, 0.50 + tri_pdm_4c) ** 2)
                + 0.60 * np.mean(np.maximum(0.0, 0.70 + tri_pdm_4c[:, :2]) ** 2)
            )
            pdm_loss = 0.4 * sq_pdm_loss + 1.0 * tri_pdm_loss
            val_loss = float(
                np.mean(np.maximum(0.0, 0.80 - val_4c) ** 2)
                + 0.5 * np.mean(np.maximum(0.0, 1.50 - tri_val_4c) ** 2)
            )
        else:
            pdm_loss = sq_pdm_loss
            val_loss = float(np.mean(np.maximum(0.0, 0.80 - val_4c) ** 2))
        sq_lr_loss = float(
            np.mean(np.maximum(0.0, 0.22 - lr_4c) ** 2) * 16.0
            + 0.5 * np.max(np.maximum(0.0, 0.10 - lr_4c) ** 2) * 16.0
        )
        if s.get("tri_lr_target"):
            tri_lr_loss = float(
                np.mean(np.maximum(0.0, 0.22 - tri_lr_4c) ** 2) * 16.0
                + 0.5 * np.max(np.maximum(0.0, 0.10 - tri_lr_4c) ** 2) * 16.0
            )
            lr_loss = 0.5 * sq_lr_loss + 0.5 * tri_lr_loss
        else:
            lr_loss = sq_lr_loss
        fwd_loss = float(np.mean(np.maximum(0.0, 0.10 - fwd_4c) ** 2) * 10.0)
        w_pdm = float(s.get("w_pdm", 4.0))
        w_lr = float(s.get("w_lr", 1.5))
        w_val = float(s.get("w_val", 1.0))
        rew_a_w = float(s.get("rew_a_weight", 1.0))
        joint_w = float(s.get("joint_weight", 0.0))
        if rew_a_w != 1.0:
            pdm_loss += float(0.25 * (rew_a_w - 1.0) * np.mean(np.maximum(0.0, 0.75 + pdm_4c[:, 0]) ** 2))
            val_loss += float(0.5 * (rew_a_w - 1.0) * np.mean(np.maximum(0.0, 0.80 - val_4c[:, 0]) ** 2))
            lr_loss += float(0.5 * (rew_a_w - 1.0) * np.mean(np.maximum(0.0, 0.20 - lr_4c[:, 0]) ** 2) * 16.0)
            if s.get("tri_lr_target"):
                pdm_loss += float(0.4 * (rew_a_w - 1.0) * np.mean(np.maximum(0.0, 0.65 + tri_pdm_4c[:, 0]) ** 2))
                val_loss += float(0.3 * (rew_a_w - 1.0) * np.mean(np.maximum(0.0, 1.20 - tri_val_4c[:, 0]) ** 2))
                lr_loss += float(0.5 * (rew_a_w - 1.0) * np.mean(np.maximum(0.0, 0.20 - tri_lr_4c[:, 0]) ** 2) * 16.0)
        if joint_w > 0.0:
            pdm_loss += joint_w * float(np.mean(np.maximum(0.0, 0.50 + np.max(pdm_4c, axis=1)) ** 2))
            lr_loss += joint_w * float(np.mean(np.maximum(0.0, 0.10 - np.min(lr_4c, axis=1)) ** 2) * 25.0)
            val_loss += joint_w * float(np.mean(np.maximum(0.0, 0.30 - np.min(val_4c, axis=1)) ** 2))
            if s.get("tri_lr_target"):
                pdm_loss += joint_w * float(np.mean(np.maximum(0.0, 0.45 + np.max(tri_pdm_4c, axis=1)) ** 2))
                lr_loss += joint_w * float(np.mean(np.maximum(0.0, 0.10 - np.min(tri_lr_4c, axis=1)) ** 2) * 25.0)

    x_anchor = s.get("x_init_scale")
    reg_term = 0.0
    if x_anchor is not None:
        dx = x[:n_scale] - x_anchor
        reg_term = float(
            0.25 * np.sum(dx ** 2)
            + 50.0 * np.sum(np.maximum(0.0, -0.15 - dx) ** 2)
            + 20.0 * np.sum(np.maximum(0.0, dx - 0.55) ** 2)
        )
    mbon_floor = s.get("mbon_floor")
    if mbon_floor is not None:
        mbon_i = next(i for i, (nm, _) in enumerate(fit.CLASSES) if nm == "MBON")
        mbon_s = float(np.exp(x[mbon_i]))
        if mbon_s < float(mbon_floor):
            diff_m = float(mbon_floor) - mbon_s
            reg_term += 2000.0 * (diff_m ** 2) + 50.0 * diff_m + 25.0
    lr_bias_w = float(s.get("lr_bias_penalty", 0.0))
    lr_bias_term = 0.0
    if lr_bias_w > 0.0 and lr_refs:
        lr_bias_term += lr_bias_w * fit._hinge(abs(float(np.mean(lr_refs))), None, 0.05, 0.06)
        if bilat_lrs:
            lr_bias_term += 0.75 * lr_bias_w * fit._hinge(abs(float(np.mean(bilat_lrs))), None, 0.05, 0.06)
    total = total_stab / len(seeds) + w_pdm * pdm_loss + w_lr * lr_loss + 0.5 * fwd_loss + w_val * val_loss + reg_term + lr_bias_term
    return (total, rows) if detail else total


_R_STATE: dict[str, Any] = {}


def _rate_init(W_om, W_av, W_ap, E6, signs_seeds, g_global, pdm_i, mdn_i, stL, stR, dan_i, pun_i, w_pdm, w_lr):
    _R_STATE.update(
        W_om=W_om, W_av=W_av, W_ap=W_ap, E6=E6, signs_seeds=signs_seeds, g_global=g_global,
        pdm_i=pdm_i, mdn_i=mdn_i, stL=stL, stR=stR, dan_i=dan_i, pun_i=pun_i, w_pdm=w_pdm, w_lr=w_lr,
    )


def _rate_obj_one(sg_vec: np.ndarray) -> float:
    W_om, W_av, W_ap = _R_STATE["W_om"], _R_STATE["W_av"], _R_STATE["W_ap"]
    E6 = _R_STATE["E6"]
    pdm_i, mdn_i, stL, stR, dan_i, pun_i = _R_STATE["pdm_i"], _R_STATE["mdn_i"], _R_STATE["stL"], _R_STATE["stR"], _R_STATE["dan_i"], _R_STATE["pun_i"]
    g_global = _R_STATE["g_global"]
    w_pdm, w_lr = _R_STATE["w_pdm"], _R_STATE["w_lr"]
    n_tot = E6.shape[0]
    tot = 0.0
    for sg_base in _R_STATE["signs_seeds"]:
        sg = sg_base.copy()
        for gi, gids in enumerate(g_global):
            sg[gids] = sg_vec[gi]
        sg_f = sg[:, None].astype(np.float32)

        def _fp(WT: sparse.csr_matrix, cols: list[int]) -> np.ndarray:
            R = np.ones((n_tot, len(cols)), dtype=np.float32)
            ex = np.float32(15.0) * E6[:, cols]
            for _ in range(10):
                inp = np.float32(110.0) + WT @ (sg_f * R) + ex
                R = np.float32(0.5) * R + np.float32(0.5) * np.clip(np.float32(0.012) * inp, 0.0, 150.0)
            return R

        R_om = _fp(W_om, [0, 1, 2, 3, 4, 5])
        R_av = _fp(W_av, [1, 2, 3, 4])
        R_ap = _fp(W_ap, [1, 2, 3, 4])
        p_rest = float(R_om[pdm_i, 0].mean())
        p_A, p_B = float(R_om[pdm_i, 1].mean()), float(R_om[pdm_i, 2].mean())
        mdn_ref = float(R_om[mdn_i, 0].mean())
        mdn_t = float(R_om[mdn_i, 5].mean()) - mdn_ref
        mdn_o = float(R_om[mdn_i, 1].mean()) - mdn_ref
        pdm4 = (
            float(R_av[pdm_i, 0].mean()) - p_A,
            float(R_av[pdm_i, 1].mean()) - p_B,
            p_A - float(R_ap[pdm_i, 0].mean()),
            p_B - float(R_ap[pdm_i, 1].mean()),
        )
        s_A = float(R_om[stL, 3].mean() - R_om[stR, 3].mean())
        s_B = float(R_om[stL, 4].mean() - R_om[stR, 4].mean())
        lr4 = (
            float(R_av[stL, 2].mean() - R_av[stR, 2].mean()) - s_A,
            float(R_av[stL, 3].mean() - R_av[stR, 3].mean()) - s_B,
            s_A - float(R_ap[stL, 2].mean() - R_ap[stR, 2].mean()),
            s_B - float(R_ap[stL, 3].mean() - R_ap[stR, 3].mean()),
        )
        lp = sum(max(0.0, 1.2 + v) ** 2 for v in pdm4) + 2.0 * max(0.0, 0.5 + max(pdm4)) ** 2 + 2.0 * max(0.0, 0.8 + pdm4[0]) ** 2
        ls = sum(max(0.0, 0.25 - v) ** 2 for v in lr4) * 16.0 + 16.0 * max(0.0, 0.08 - min(lr4)) ** 2 + 16.0 * max(0.0, 0.15 - lr4[0]) ** 2
        lb = (
            max(0.0, 4.5 - p_A) ** 2
            + max(0.0, 4.5 - p_B) ** 2
            + max(0.0, p_A - p_rest + 1.0) ** 2
            + max(0.0, p_B - p_rest + 1.0) ** 2
            + max(0.0, p_rest - 24.0) ** 2
            + max(0.0, 8.0 - p_rest) ** 2
            + 0.5 * max(0.0, 5.0 - mdn_t) ** 2
            + 0.5 * max(0.0, mdn_o - 2.0) ** 2
            + 4.0 * max(0.0, float(R_om[dan_i, 1].mean()) - 7.6) ** 2
            + 4.0 * max(0.0, float(R_om[dan_i, 2].mean()) - 8.5) ** 2
            + 4.0 * max(0.0, float(R_om[pun_i, 1].mean()) - 3.5) ** 2
            + 4.0 * max(0.0, float(R_om[pun_i, 2].mean()) - 4.0) ** 2
            + 8.0 * (float(R_om[stL, 0].mean() - R_om[stR, 0].mean()) ** 2)
        )
        tot += w_pdm * lp + w_lr * ls + lb
    return tot / len(_R_STATE["signs_seeds"])


def _rate_trial_one(args: tuple[int, np.ndarray]) -> tuple[float, np.ndarray]:
    trial_seed, sg0 = args
    rng = np.random.default_rng(7 + trial_seed)
    n_g = len(sg0)
    cur = sg0.copy() if trial_seed == 0 else rng.choice([-1, 1], size=n_g).astype(np.int8)
    cur_o = _rate_obj_one(cur)
    for _ in range(2):
        imp_c = 0
        for gi in rng.permutation(n_g):
            cur[gi] *= -1
            o = _rate_obj_one(cur)
            if o < cur_o - 1e-5:
                cur_o = o
                imp_c += 1
            else:
                cur[gi] *= -1
        if imp_c == 0:
            break
    return cur_o, cur


def _rate_model_restarts(
    x0: np.ndarray,
    state: dict[str, Any],
    sign_dim_groups: list[list[int]],
    n_trials: int,
    workers: int = 1,
    top_k: int = 8,
) -> list[np.ndarray]:
    """Fast parallel float32 sparse ReLU rate-model sign-restart generator across seeds."""
    n_scale = len(fit.CLASSES) + 1
    scale = fit.row_scale(x0[:n_scale], state)
    free_idx = state["free_idx"]
    signs0 = state["signs"][0].copy()
    free_signs0 = np.where(x0[n_scale : n_scale + free_idx.size] >= 0.0, 1, -1).astype(np.int8)
    signs_seeds = []
    for s in TRAIN_SEEDS[::2]:
        sg_s = state["signs"][s].copy()
        sg_s[free_idx] = free_signs0
        signs_seeds.append(sg_s)

    net0 = _apply_pdm_gain(
        state["base"].reweighted(signs=signs0, row_scale=scale, w_syn_mv=fit.W_BASE),
        state["groups"]["PDM-DN"],
        state["pdm_gain"],
    )
    absW = np.abs(net0.weights.toarray())
    kc_i = state["kc_all"]
    app_i, av_i = state["app_all"], state["av_all"]
    pdm_i = state["groups"]["PDM-DN"]
    mdn_i = state["groups"]["MDN"]
    stL, stR = state["steer_left"], state["steer_right"]

    W_T_omit = sparse.csr_matrix(absW.T.astype(np.float32))
    def _dep(cols: np.ndarray) -> sparse.csr_matrix:
        M = absW.T.copy()
        M[np.ix_(cols, kc_i)] *= float(state.get("proxy_factor", 0.15))
        return sparse.csr_matrix(M.astype(np.float32))
    W_T_av = _dep(av_i)
    W_T_ap = _dep(app_i)

    E6 = np.zeros((absW.shape[0], 6), dtype=np.float32)
    E6[state["odor_a"], 1] = 150.0
    E6[state["odor_b"], 2] = 150.0
    E6[state["odor_a_lr"][0], 3] = 150.0
    E6[state["odor_a_lr"][1], 3] = 75.0
    E6[state["odor_b_lr"][0], 4] = 150.0
    E6[state["odor_b_lr"][1], 4] = 75.0
    E6[state["groups"]["touch_II_III"], 5] = 150.0

    g_global = [np.array([int(free_idx[m - n_scale]) for m in members], dtype=np.int64) for members in sign_dim_groups]
    sg0 = np.array([1 if x0[m[0]] >= 0 else -1 for m in sign_dim_groups], dtype=np.int8)
    init_a = (
        W_T_omit, W_T_av, W_T_ap, E6, signs_seeds, g_global, pdm_i, mdn_i, stL, stR, state["dan"], state["punish"],
        float(state.get("w_pdm", 1.0)), float(state.get("w_lr", 0.5)),
    )
    with ProcessPoolExecutor(max_workers=workers, initializer=_rate_init, initargs=init_a) as pool:
        pool_cands = list(pool.map(_rate_trial_one, [(t, sg0) for t in range(n_trials)]))

    pool_cands.sort(key=lambda t: t[0])
    out: list[np.ndarray] = []
    seen_keys: set[bytes] = set()
    for o, sg in pool_cands:
        key = sg.tobytes()
        if key in seen_keys:
            continue
        seen_keys.add(key)
        cand = x0.copy()
        for gi, members in enumerate(sign_dim_groups):
            for m in members:
                cand[m] = 0.5 * float(sg[gi])
        out.append(cand)
        if len(out) >= top_k:
            break
    print(f"Rate-model restarts ({n_trials} trials -> {len(out)} unique): best_rate_obj={pool_cands[0][0]:.4f}", flush=True)
    return out


def _eval_full(x: np.ndarray) -> float:
    return _evaluate(x)


def _eval_free(z: np.ndarray) -> float:
    return _evaluate(fit.expand(_STATE["x_fixed"], z, _STATE["dim_groups"], _STATE["free_dims"]))


def _eval_cma(args_t: tuple[np.ndarray, np.ndarray]) -> float:
    base_x, z = args_t
    return _evaluate(fit.expand(base_x, z, _STATE["cma_dim_groups"], _STATE["cma_free_dims"]))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--init", type=Path, default=ROOT / research_baseline.baseline()["fit"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--eta", type=float, default=0.002)
    parser.add_argument("--da-threshold", type=float, default=6.0)
    parser.add_argument("--coord-passes", type=int, default=3)
    parser.add_argument("--generations", type=int, default=12)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--pdm-relays", type=int, default=60)
    parser.add_argument("--steer-relays", type=int, default=40)
    parser.add_argument("--include-unknown-mbons", action="store_true")
    parser.add_argument("--symmetrize-downstream", action="store_true", help="bilaterally symmetrize ALL downstream fast_sign=None skids across seeds")
    parser.add_argument("--symmetrize-all-homologs", action="store_true", help="bilaterally symmetrize ALL matched fast_sign=None L/R homolog pairs across seeds (including PN, LN, MB_FB_FF, dVNC, RGN, steer_L/R)")
    parser.add_argument("--mbon-mult", type=float, default=1.0)
    parser.add_argument("--kc-mult", type=float, default=1.0)
    parser.add_argument("--cn-mult", type=float, default=1.0)
    parser.add_argument("--lhn-mult", type=float, default=1.0)
    parser.add_argument("--other-mult", type=float, default=1.0)
    parser.add_argument("--dsez-mult", type=float, default=1.0)
    parser.add_argument("--pdm-gain", type=float, default=12.0)
    parser.add_argument("--sigma", type=float, default=0.35)
    parser.add_argument("--shuffle", default=None, help="null model, e.g. block:1")
    parser.add_argument(
        "--freeze-classes", default="sensory,PN,KC,MBIN,MB_FB_FF,LN,dSEZ,dVNC,RGN"
    )
    parser.add_argument("--freeze-inh-gain", action="store_true", default=True)
    parser.add_argument("--live-plasticity", action="store_true", help="run live 3x6s Plasticity inside evaluate (no stale km_table)")
    parser.add_argument("--proxy-mode", action="store_true", help="fast causal KC->MBON depression proxy (av_all vs app_all) for multi-hop sign/scale discovery")
    parser.add_argument("--proxy-factor", type=float, default=0.15)
    parser.add_argument("--proxy-ms", type=int, default=1200)
    parser.add_argument("--w-pdm", type=float, default=5.0)
    parser.add_argument("--w-lr", type=float, default=2.5)
    parser.add_argument("--restarts", type=int, default=0, help="number of random tied-sign starts screened before coord/CMAES")
    parser.add_argument("--rate-restarts", type=int, default=0, help="number of fast sparse rate-model local-opt starts screened before coord/CMAES")
    parser.add_argument("--use-rate-best", action="store_true", help="select best rate-model winner directly without sq150 screening override")
    parser.add_argument("--polish-passes", type=int, default=0, help="coord passes after CMAES")
    parser.add_argument("--check-omit", action="store_true", help="penalize omit av outside [14, 35] mV and reward sugarA-omit >= 35 mV")
    parser.add_argument("--pdm-floor", type=float, default=3.5, help="minimum PDM-DN rate during odor probes (Hz)")
    parser.add_argument("--tri-pdm-floor", type=float, default=None, help="minimum PDM-DN rate during tri_lr probes (Hz; defaults to --pdm-floor)")
    parser.add_argument("--lr-bias-penalty", type=float, default=0.0, help="weight on |lr_ref| and bilateral |steer_LR| baseline symmetry hinges")
    parser.add_argument("--tri-lr-target", action="store_true", help="target tri_lr PDM-DN < 0 & steer_LR > 0 using OrnTransducer")
    parser.add_argument("--tri-transducer-hz", type=float, default=48000.0)
    parser.add_argument("--tri-inhibition-scale", type=float, default=0.05)
    parser.add_argument("--km-refresh-iters", type=int, default=1, help="outer km_table refresh iterations")
    parser.add_argument("--protect-mdn-relays", action="store_true", help="keep DALcm12 v ap 14_L/R & IK; Loopy_L/R frozen at +1")
    parser.add_argument("--protect-pdm-anchors", action="store_true", help="keep BR;L/R=+1, Pair1_down pvl09=+1, MJ:LNM_downstream4=+1, LH bilateral axon 3=-1 frozen")
    parser.add_argument("--allow-fb-thaw", action="store_true", help="allow thawing MB_FB_FF relay signs (default: keep MB_FB_FF frozen)")
    parser.add_argument("--freeze-dan-fb", action="store_true", help="keep relays with >=3 contacts onto DAN or >=1 onto KC frozen during sign opt so km_table stays stable")
    parser.add_argument("--allow-cm4-thaw", action="store_true", help="allow thawing the 4 fast_sign=None CM4 2-hop k1->PDM-DN relays as L/R pairs")
    parser.add_argument("--cma-scales-only", action="store_true", help="restrict CMA-ES to continuous non-frozen class scales only (signs tuned by coord/polish)")
    parser.add_argument("--mbon-floor", type=float, default=None, help="minimum MBON presynaptic scale (e.g. 1.60)")
    parser.add_argument("--w-val", type=float, default=1.0, help="weight on valence loss")
    parser.add_argument("--rew-a-weight", type=float, default=1.0, help="extra weight on rewA contrast (index 0)")
    parser.add_argument("--joint-weight", type=float, default=0.0, help="per-seed worst-contrast joint hinge weight")
    parser.add_argument("--omit-weight", type=float, default=1.0, help="weight on check_omit hinges")
    parser.add_argument("--split-orders", action="store_true", help="probe separate AB and BA baked networks for tri_lr instead of (AB+BA)/2 km_avg")
    args = parser.parse_args(argv)

    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Set PYTHONHASHSEED=0")
    if not 1 <= args.workers <= MAX_WORKERS:
        raise ValueError(f"--workers must be in [1, {MAX_WORKERS}], got {args.workers}")

    shuffle = None
    if args.shuffle:
        mode, seed = args.shuffle.split(":")
        shuffle = {"mode": mode, "seed": int(seed)}

    free_skids, thaw_set = _collect_free_skids(
        args.init, args.pdm_relays, args.steer_relays, shuffle, args.include_unknown_mbons, args.allow_fb_thaw, args.symmetrize_downstream, args.symmetrize_all_homologs, args.protect_pdm_anchors, args.allow_cm4_thaw
    )
    if args.protect_mdn_relays:
        for psk in MDN_RELAY_SIGNS:
            thaw_set.discard(psk)
    if args.protect_pdm_anchors:
        for psk in PDM_ANCHOR_SIGNS:
            thaw_set.discard(psk)
    state = fit.setup(free_skids, shuffle)
    ref_p = research_baseline.baseline()["parameters"]
    bg_hz, bg_mv, orn_bg_hz = ref_p["bg_hz"], ref_p["bg_mv"], 265.0
    state.update(_load_extra_sets(state, args.pdm_gain))
    state["background"] = {
        "background_hz": fit.background_rates(state, bg_hz, orn_bg_hz),
        "background_weight_mv": bg_mv,
    }

    n_scale = len(fit.CLASSES) + 1
    dims = n_scale + len(state["free_idx"])
    init = json.loads(args.init.read_text(encoding="utf-8"))
    x0 = np.zeros(dims, dtype=float)
    x0[:n_scale] = init["best_x"][:n_scale]
    cls_idx_map = {nm: i for i, (nm, _) in enumerate(fit.CLASSES)}
    x0[cls_idx_map["MBON"]] += np.log(args.mbon_mult)
    x0[cls_idx_map["KC"]] += np.log(args.kc_mult)
    x0[cls_idx_map["CN"]] += np.log(args.cn_mult)
    x0[cls_idx_map["LHN"]] += np.log(args.lhn_mult)
    x0[cls_idx_map["other"]] += np.log(args.other_mult)
    x0[cls_idx_map["dSEZ"]] += np.log(args.dsez_mult)
    mbon_cls_i = cls_idx_map["MBON"]
    if args.mbon_floor is not None:
        x0[mbon_cls_i] = max(float(x0[mbon_cls_i]), float(np.log(args.mbon_floor)))
    x_init_scale = np.array(x0[:n_scale], dtype=float)
    state["x_init_scale"] = x_init_scale
    state["live_plasticity"] = bool(args.live_plasticity)
    state["proxy_mode"] = bool(args.proxy_mode)
    state["proxy_factor"] = float(args.proxy_factor)
    state["proxy_ms"] = int(args.proxy_ms)
    state["w_pdm"] = float(args.w_pdm)
    state["w_lr"] = float(args.w_lr)
    state["w_val"] = float(args.w_val)
    state["rew_a_weight"] = float(args.rew_a_weight)
    state["joint_weight"] = float(args.joint_weight)
    state["omit_weight"] = float(args.omit_weight)
    state["eta"] = float(args.eta)
    state["da_threshold"] = float(args.da_threshold)
    state["check_omit"] = bool(args.check_omit)
    state["pdm_floor"] = float(args.pdm_floor)
    state["tri_pdm_floor"] = float(args.pdm_floor if args.tri_pdm_floor is None else args.tri_pdm_floor)
    state["lr_bias_penalty"] = float(args.lr_bias_penalty)
    state["tri_lr_target"] = bool(args.tri_lr_target)
    state["tri_transducer_hz"] = float(args.tri_transducer_hz)
    state["tri_inhibition_scale"] = float(args.tri_inhibition_scale)
    state["split_orders"] = bool(args.split_orders)
    state["mbon_floor"] = None if args.mbon_floor is None else float(args.mbon_floor)

    init_signs = init.get("fitted_free_signs", {})
    init_x_map = dict(zip(init_signs.keys(), init["best_x"][n_scale:]))

    compiled_raw = json.loads(fit.COMPILED.read_text(encoding="utf-8"))
    compiled_names = {n["skid"]: n["name"] for n in compiled_raw["neurons"]}
    known_fast = {
        n["skid"]: int(n["fast_sign"])
        for n in compiled_raw["neurons"]
        if n["winding_2023"] and n["fast_sign"] in (-1, 1)
    }
    by_name_all = {n["name"].strip(): n["skid"] for n in compiled_raw["neurons"] if n["winding_2023"]}
    frozen = {name.strip() for name in args.freeze_classes.split(",") if name.strip()}
    fixed_mask = np.zeros(dims, dtype=bool)
    for i, (name, _) in enumerate(fit.CLASSES):
        fixed_mask[i] = name in frozen
    if args.freeze_inh_gain:
        fixed_mask[n_scale - 1] = True

    # Initialize pairs symmetrically: use init_signs if present (copying singleton to missing homolog),
    # or known fast_sign of homolog if singleton, else seed=0 sample sign
    all_groups = _pair_groups_clean(state["free_skids"], compiled_names)
    sym_map: dict[str, float] = {}
    for g in all_groups:
        vals = [init_signs[state["free_skids"][i]] for i in g if state["free_skids"][i] in init_signs]
        if vals:
            s = 0.5 if sum(vals) >= 0 else -0.5
        elif len(g) == 1:
            sk0 = state["free_skids"][g[0]]
            hom_sk = SKID_HOMOLOG_ALIASES.get(sk0)
            if hom_sk is None:
                hom = _clean_homolog(compiled_names[sk0], by_name=by_name_all, skid=sk0, name_of=compiled_names)
                hom_sk = by_name_all.get(hom) if hom else None
            if hom_sk and hom_sk in known_fast:
                s = 0.5 * float(known_fast[hom_sk])
            else:
                idx0 = state["free_idx"][g[0]]
                s = 0.5 if int(state["signs"][0][idx0]) >= 0 else -0.5
        else:
            idx0 = state["free_idx"][g[0]]
            s = 0.5 if int(state["signs"][0][idx0]) >= 0 else -0.5
        for i in g:
            sym_map[state["free_skids"][i]] = s

    for i, sk in enumerate(state["free_skids"]):
        if args.protect_pdm_anchors and sk in PDM_ANCHOR_SIGNS:
            x0[n_scale + i] = 0.5 * float(PDM_ANCHOR_SIGNS[sk])
            fixed_mask[n_scale + i] = True
        elif args.protect_mdn_relays and sk in MDN_RELAY_SIGNS:
            x0[n_scale + i] = 0.5 * float(MDN_RELAY_SIGNS[sk])
            fixed_mask[n_scale + i] = True
        elif sk in thaw_set:
            x0[n_scale + i] = sym_map[sk]
        else:
            x0[n_scale + i] = float(sym_map[sk] if args.symmetrize_all_homologs else init_x_map.get(sk, sym_map[sk]))
            fixed_mask[n_scale + i] = True

    if args.freeze_dan_fb:
        contacts = state["base"].contacts
        dan_set = state["dan"]
        kc_set = state["kc_all"]
        for g in all_groups:
            if any(
                int(contacts[state["free_idx"][idx], dan_set].sum()) >= 3
                or int(contacts[state["free_idx"][idx], kc_set].sum()) >= 1
                for idx in g
            ):
                for idx in g:
                    fixed_mask[n_scale + idx] = True

    free_dims = np.flatnonzero(~fixed_mask)
    free_sign_dims = [int(d) for d in free_dims if d >= n_scale]
    groups = _pair_groups_clean([state["free_skids"][d - n_scale] for d in free_sign_dims], compiled_names)
    scale_dim_groups = [[int(d)] for d in free_dims if d < n_scale]
    dim_groups = list(scale_dim_groups)
    sign_dim_groups = []
    for g in groups:
        members = [free_sign_dims[i] for i in g]
        x0[members] = float(np.mean(x0[members]))
        dim_groups.append(members)
        sign_dim_groups.append(members)

    if args.cma_scales_only:
        cma_dim_groups = scale_dim_groups
        cma_free_dims = np.array([g[0] for g in scale_dim_groups], dtype=np.int64)
    else:
        cma_dim_groups = dim_groups
        cma_free_dims = free_dims

    if args.live_plasticity or args.proxy_mode:
        km_table = None
        state["km_table"] = None
    else:
        t0 = time.time()
        x0_sign_ov = {sk: int(1 if x0[n_scale + i] >= 0 else -1) for i, sk in enumerate(state["free_skids"])}
        print(f"Precomputing 10-slot km_table (da_threshold={args.da_threshold}, eta={args.eta}, shuffle={shuffle})...", flush=True)
        km_table = _precompute_km(args.init, shuffle, args.eta, args.da_threshold, bg_hz, bg_mv, args.pdm_gain, x_init_scale, x0_sign_ov, split_orders=args.split_orders)
        state["km_table"] = km_table
        print(f"Precomputed km_table in {time.time() - t0:.1f}s", flush=True)

    print(
        f"m4_brain_fit: total_free_skids={len(state['free_skids'])}, free_dims={len(free_dims)}, "
        f"tied_cma_dims={len(cma_dim_groups)} (sign_groups={len(sign_dim_groups)}, cma_scales_only={args.cma_scales_only}), shuffle={shuffle}",
        flush=True,
    )

    baseline = {"start_point_train": _evaluate(x0, TRAIN_SEEDS, "left", state, detail=True)}
    cur_x = x0.copy()
    cur_loss = float(baseline["start_point_train"][0])
    print(f"Start spiking cond loss = {cur_loss:.4f}", flush=True)

    started = time.time()
    initargs = (
        free_skids,
        shuffle,
        bg_hz,
        bg_mv,
        orn_bg_hz,
        args.pdm_gain,
        km_table,
        args.live_plasticity,
        args.proxy_mode,
        args.proxy_factor,
        args.proxy_ms,
        args.w_pdm,
        args.w_lr,
        args.eta,
        args.da_threshold,
        args.check_omit,
        args.pdm_floor,
        args.tri_pdm_floor,
        args.lr_bias_penalty,
        args.tri_lr_target,
        args.tri_transducer_hz,
        args.tri_inhibition_scale,
        args.split_orders,
        x0,
        free_dims,
        dim_groups,
        cma_free_dims,
        cma_dim_groups,
        x_init_scale,
        args.mbon_floor,
        args.w_val,
        args.rew_a_weight,
        args.joint_weight,
        args.omit_weight,
    )
    history = []
    r_init_cands: list[np.ndarray] = []
    if args.rate_restarts > 0 and sign_dim_groups:
        r_init_cands.extend(_rate_model_restarts(cur_x, state, sign_dim_groups, args.rate_restarts, workers=args.workers, top_k=8))
    if args.restarts > 0 and sign_dim_groups:
        rng = np.random.default_rng(0)
        for _ in range(args.restarts):
            rc = cur_x.copy()
            for members in sign_dim_groups:
                s = 0.5 if rng.random() < 0.6 else -0.5
                for m in members:
                    rc[m] = s
            r_init_cands.append(rc)

    n_km_iters = max(1, int(args.km_refresh_iters)) if (not args.live_plasticity and not args.proxy_mode) else 1
    best_synced_x = cur_x.copy()
    best_synced_loss = cur_loss
    best_synced_km = km_table
    best = cur_x.copy()
    best_loss = cur_loss

    def _refresh_km_for(x_vec: np.ndarray, tag: str) -> tuple[Any, float]:
        t_ref = time.time()
        sign_ov = {sk: int(1 if x_vec[n_scale + i] >= 0 else -1) for i, sk in enumerate(state["free_skids"])}
        print(f"Refreshing km_table ({tag})...", flush=True)
        new_km = _precompute_km(
            args.init, shuffle, args.eta, args.da_threshold, bg_hz, bg_mv, args.pdm_gain,
            np.array(x_vec[:n_scale], dtype=float), sign_ov, split_orders=args.split_orders,
        )
        state["km_table"] = new_km
        synced_loss = float(_evaluate(x_vec, TRAIN_SEEDS, "left", state, detail=False))
        print(f"Refreshed km_table in {time.time() - t_ref:.1f}s, synced_loss={synced_loss:.4f}", flush=True)
        return new_km, synced_loss

    base_g, rem_g = divmod(max(0, int(args.generations)), n_km_iters)
    gen_offset = 0
    for km_iter in range(n_km_iters):
        if km_iter > 0:
            km_table, cur_loss = _refresh_km_for(cur_x, f"iter {km_iter}/{n_km_iters - 1}")
            initargs = (
                free_skids, shuffle, bg_hz, bg_mv, orn_bg_hz, args.pdm_gain, km_table,
                args.live_plasticity, args.proxy_mode, args.proxy_factor, args.proxy_ms,
                args.w_pdm, args.w_lr, args.eta, args.da_threshold, args.check_omit, args.pdm_floor, args.tri_pdm_floor, args.lr_bias_penalty,
                args.tri_lr_target, args.tri_transducer_hz, args.tri_inhibition_scale, args.split_orders,
                x0, free_dims, dim_groups, cma_free_dims, cma_dim_groups, x_init_scale, args.mbon_floor,
                args.w_val, args.rew_a_weight, args.joint_weight, args.omit_weight,
            )
            if cur_loss < best_synced_loss:
                best_synced_x = cur_x.copy()
                best_synced_loss = cur_loss
                best_synced_km = km_table

        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=initargs) as pool:
            if km_iter == 0 and r_init_cands:
                if args.use_rate_best and args.rate_restarts > 0:
                    top_r = r_init_cands[:4]
                    r_losses = list(pool.map(_eval_full, top_r))
                    r_best = int(np.argmin(r_losses))
                    if float(r_losses[r_best]) < cur_loss:
                        cur_x = top_r[r_best]
                        cur_loss = float(r_losses[r_best])
                        print(f"Selected best rate-model winner from top {len(top_r)}: spiking_loss={cur_loss:.4f}", flush=True)
                    else:
                        print(f"Kept init over rate-model winners (best rate spiking_loss={float(r_losses[r_best]):.4f} >= {cur_loss:.4f})", flush=True)
                else:
                    r_losses = list(pool.map(_eval_full, r_init_cands))
                    r_best = int(np.argmin(r_losses))
                    print(f"Restart screening ({len(r_init_cands)} cands): min={r_losses[r_best]:.4f}, cur={cur_loss:.4f}", flush=True)
                    if r_losses[r_best] < cur_loss:
                        cur_x = r_init_cands[r_best]
                        cur_loss = float(r_losses[r_best])

            for p_idx in range(args.coord_passes):
                improved = 0
                for start in range(0, len(sign_dim_groups), args.workers):
                    batch = sign_dim_groups[start : start + args.workers]
                    cands = []
                    for members in batch:
                        cand = cur_x.copy()
                        for m in members:
                            cand[m] = -cand[m]
                        cands.append(cand)
                    losses = list(pool.map(_eval_full, cands))
                    best_i = int(np.argmin(losses))
                    if losses[best_i] < cur_loss - 1e-4:
                        cur_x = cands[best_i]
                        cur_loss = float(losses[best_i])
                        improved += 1
                _, cur_rows = _evaluate(cur_x, TRAIN_SEEDS, "left", state, detail=True)
                val_j = sum(all(v > 0 for v in r["sq150_valence_4c"]) for r in cur_rows)
                pdm_j = sum(all(v < 0 for v in r["sq150_pdm_4c"]) for r in cur_rows)
                lr_j = sum(all(v > 0 for v in r["sqLR_steer_4c"]) for r in cur_rows)
                extra_msg = ""
                if args.tri_lr_target:
                    tpdm_j = sum(all(v < 0 for v in r["tri_pdm_4c"]) for r in cur_rows)
                    extra_msg = f" tri_pdm-={tpdm_j}/6"
                print(
                    f"Iter {km_iter} Coord pass {p_idx}: improved={improved}, loss={cur_loss:.4f}, "
                    f"val={val_j}/6 pdm-={pdm_j}/6{extra_msg} lr+={lr_j}/6, elapsed={round(time.time() - started)}s",
                    flush=True,
                )
                if improved == 0:
                    break

            gens_this = base_g + (1 if km_iter < rem_g else 0)
            if gens_this > 0 and cma_dim_groups:
                cma_base = cur_x.copy()
                mean0 = np.array([cma_base[g[0]] for g in cma_dim_groups], dtype=float)
                sigma_this = max(0.12, float(args.sigma) * (0.75 ** km_iter))
                es = CMAES(mean=mean0, sigma=sigma_this, seed=km_iter)
                mbon_cma_col = next((ci for ci, g in enumerate(cma_dim_groups) if g[0] == mbon_cls_i), None)
                mbon_log_floor = float(np.log(args.mbon_floor)) if args.mbon_floor is not None else None
                for _ in range(gens_this):
                    xs = es.ask()
                    if mbon_cma_col is not None and mbon_log_floor is not None:
                        xs = [np.array(z, dtype=float) for z in xs]
                        for z in xs:
                            if z[mbon_cma_col] < mbon_log_floor:
                                z[mbon_cma_col] = mbon_log_floor
                    losses = np.array(list(pool.map(_eval_cma, [(cma_base, z) for z in xs])))
                    es.tell(xs, losses)
                    history.append(
                        {
                            "generation": gen_offset,
                            "km_iter": km_iter,
                            "best": round(float(losses.min()), 4),
                            "median": round(float(np.median(losses)), 4),
                            "sigma": round(es.sigma, 4),
                        }
                    )
                    gen_offset += 1
                    print(json.dumps(history[-1] | {"elapsed_s": round(time.time() - started)}), flush=True)

                cand = fit.expand(cma_base, es.best_x, cma_dim_groups, cma_free_dims)
                if mbon_log_floor is not None and cand[mbon_cls_i] < mbon_log_floor:
                    cand[mbon_cls_i] = mbon_log_floor
                cand_loss = float(es.best_f)
                cur_x = cand if cand_loss <= cur_loss else cur_x
                cur_loss = min(cand_loss, cur_loss)
                _, best_rows = _evaluate(cur_x, TRAIN_SEEDS, "left", state, detail=True)
                val_j = sum(all(v > 0 for v in r["sq150_valence_4c"]) for r in best_rows)
                pdm_j = sum(all(v < 0 for v in r["sq150_pdm_4c"]) for r in best_rows)
                lr_j = sum(all(v > 0 for v in r["sqLR_steer_4c"]) for r in best_rows)
                print(
                    f"Iter {km_iter} Post-CMAES: cand_loss={cand_loss:.4f} -> selected_loss={cur_loss:.4f}, "
                    f"val={val_j}/6 pdm-={pdm_j}/6 lr+={lr_j}/6",
                    flush=True,
                )

            best = cur_x
            best_loss = cur_loss
            if km_iter == n_km_iters - 1:
                for p_idx in range(args.polish_passes):
                    improved = 0
                    for start in range(0, len(sign_dim_groups), args.workers):
                        batch = sign_dim_groups[start : start + args.workers]
                        cands = []
                        for members in batch:
                            cand = best.copy()
                            for m in members:
                                cand[m] = -cand[m]
                            cands.append(cand)
                        losses = list(pool.map(_eval_full, cands))
                        best_i = int(np.argmin(losses))
                        if losses[best_i] < best_loss - 1e-4:
                            best = cands[best_i]
                            best_loss = float(losses[best_i])
                            improved += 1
                    _, cur_rows = _evaluate(best, TRAIN_SEEDS, "left", state, detail=True)
                    val_j = sum(all(v > 0 for v in r["sq150_valence_4c"]) for r in cur_rows)
                    pdm_j = sum(all(v < 0 for v in r["sq150_pdm_4c"]) for r in cur_rows)
                    lr_j = sum(all(v > 0 for v in r["sqLR_steer_4c"]) for r in cur_rows)
                    print(
                        f"Polish pass {p_idx}: improved={improved}, loss={best_loss:.4f}, "
                        f"val={val_j}/6 pdm-={pdm_j}/6 lr+={lr_j}/6, elapsed={round(time.time() - started)}s",
                        flush=True,
                    )
                    if improved == 0:
                        break

    if not args.live_plasticity and not args.proxy_mode:
        final_km, final_synced_loss = _refresh_km_for(best, "final_sync")
        if final_synced_loss <= best_synced_loss:
            best_synced_x = best.copy()
            best_synced_loss = final_synced_loss
            best_synced_km = final_km
        else:
            print(
                f"Final synced loss ({final_synced_loss:.4f}) > best_synced_loss ({best_synced_loss:.4f}); reverting to best synced iterate",
                flush=True,
            )
        best = best_synced_x
        state["km_table"] = best_synced_km

    train_loss, train_rows = _evaluate(best, TRAIN_SEEDS, "left", state, detail=True)
    mirror_loss, mirror_rows = _evaluate(best, TRAIN_SEEDS, "right", state, detail=True)
    scales = {name: round(float(np.exp(best[i])), 4) for i, (name, _) in enumerate(fit.CLASSES)}
    report = {
        "provenance": "MODEL_FITTED",
        "w_base_mv": fit.W_BASE,
        "p_excitatory_unknown": fit.P_EXC,
        "train_seeds": list(TRAIN_SEEDS),
        "held_out_seeds": [],
        "regularization": fit.REG,
        "reward_contrast": True,
        "motor_targets": True,
        "pdm_targets": True,
        "strict_laterality": True,
        "shuffle": shuffle,
        "frozen_classes": sorted(frozen),
        "frozen_init_signs": True,
        "background_hz": bg_hz,
        "background_mv": bg_mv,
        "orn_background_hz": orn_bg_hz,
        "fixed_signs": {},
        "tied_pairs": True,
        "pdm_input_gain_evaluated": args.pdm_gain,
        "da_threshold_fitted": args.da_threshold,
        "eta_fitted": args.eta,
        "class_sizes": state["class_sizes"],
        "fitted_scale_by_presynaptic_class": scales,
        "fitted_mv_per_contact_by_class": {k: round(v * fit.W_BASE, 4) for k, v in scales.items()},
        "fitted_known_inhibitory_gain": round(float(np.exp(best[n_scale - 1])), 4),
        "fitted_free_signs": {
            skid: int(1 if best[n_scale + i] >= 0 else -1) for i, skid in enumerate(state["free_skids"])
        },
        "baseline": {
            "start_point_train": {
                "loss": round(baseline["start_point_train"][0], 4),
                "runs": baseline["start_point_train"][1],
            }
        },
        "train": {"loss": round(train_loss, 4), "runs": train_rows},
        "mirror_right_odor_train_seeds": {"loss": round(mirror_loss, 4), "runs": mirror_rows},
        "history": history,
        "best_x": [float(v) for v in best],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Saved fit to", args.out, "train_loss=", round(train_loss, 4), "mirror_loss=", round(mirror_loss, 4), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
