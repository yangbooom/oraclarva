#!/usr/bin/env python3
"""Fit per-cell-type synaptic scales of the L1EM brain with CMA-ES.

Parameters (log-space): one weight scale per presynaptic Winding cell class,
plus one extra gain on neurons with a known inhibitory sign.  Effective weight
per contact = 0.275 mV (Shiu w_syn) x scale(class of pre) x inhibitory_gain^[pre
is inhibitory].  Unknown signs are sampled (p_excitatory 0.7) with fixed seeds,
so the fit must work across sign samples, not one lucky draw.

Targets (MODEL_FITTED against these; provenance in docs/L1EM_CELLTYPE_FIT_V0.md):
  * no self-sustained activity after the stimulus ends (bounded network)
  * appetitive odor (left ORNs) activates 3-15% of ipsilateral KCs
    (adult ~7% sparseness used as a weak prior; larval value not found)
  * contralateral KC activation <= half of ipsilateral (L1 KC responses are
    almost entirely ipsilateral; Zimmerman et al. 2026 Sci Adv, late L1 imaging);
    with --strict-laterality, <= 0.2 x ipsilateral at a 10x weight. This is the
    reading of "almost entirely" used here; the paper's exact fraction was not
    transcribed. It separates measured from block-shuffled wiring
    (docs/L1_FIT_SPECIFICITY_AND_A6_GATING_V0.md).
  * sugar sensory input activates the pPAM DANs DAN-i1/j1/k1 (MBE1c/1d/1b)
    (Weber et al. 2023 eLife, pooled pPAM imaging, 500 mM fructose; stage not
    verified verbatim, so this is a qualitative target)
  * max firing <= 300 Hz

Train: left odor + sign seeds 0-7.  Held out: right odor (mirror) + unseen seeds 100-109.
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from oraclarva.brain_sim import (  # noqa: E402
    BrainNetwork,
    BrainParams,
    SignPolicy,
    build_network,
    resolve_signs,
    shuffle_targets,
    simulate,
)
from oraclarva.cmaes import CMAES  # noqa: E402

LOCAL = ROOT / "data" / "local" / "l1em_public_connectome"
COMPILED = LOCAL / "compiled" / "l1em_connectome_v0.json"
SNAPSHOT = LOCAL / "l1em-public-snapshot-2026-11-25.tar"

# Presynaptic class, first match wins (Winding 2023 class annotations).
CLASSES = [
    ("sensory", ["mw sens"]),
    ("PN", ["mw all PNs"]),
    ("KC", ["mw KC"]),
    ("MBON", ["mw MBON"]),
    ("MBIN", ["mw MBIN"]),
    ("MB_FB_FF", ["mw FBN", "mw FB2N", "mw FFN"]),
    ("LN", ["mw LN"]),
    ("LHN", ["mw LHN"]),
    ("CN", ["mw CN"]),
    ("RGN", ["mw RGN"]),
    ("dSEZ", ["mw dSEZ"]),
    ("dVNC", ["mw dVNC"]),
    ("other", []),
]
PPAM_NAMES = ("MBE1b", "MBE1c", "MBE1d")  # DAN-k1, DAN-i1, DAN-j1
TRAIN_SEEDS = tuple(range(8))
TEST_SEEDS = tuple(range(100, 110))
REG = 0.02  # pull log-scales toward the uniform 0.6 mV start to avoid degenerate extremes
W_BASE = 0.275
P_EXC = 0.7

_STATE: dict = {}


def _members(raw, annotation):
    ids = {k for k, v in raw["annotations"].items() if v == annotation}
    return {s for s, items in raw["skeletons"].items() if any(str(a["id"]) in ids for a in items)}


def setup(free_sign_skids: tuple[str, ...] = (), shuffle: dict | None = None, fixed_signs: dict | None = None) -> dict:
    """``fixed_signs`` maps neuron names to a sign applied to every sign sample
    (a MODEL_ASSUMPTION prior, recorded in the fit JSON)."""
    compiled = json.loads(COMPILED.read_text(encoding="utf-8"))
    neurons = [n for n in compiled["neurons"] if n["winding_2023"]]
    winding = {n["skid"] for n in neurons}
    with tarfile.open(SNAPSHOT) as archive:
        raw = json.load(archive.extractfile("annotations_for_skeletons.json"))
    base = build_network(compiled, SignPolicy(mode="silent"), BrainParams(), include=winding)
    cls = np.full(len(neurons), len(CLASSES) - 1)
    assigned = np.zeros(len(neurons), dtype=bool)
    for ci, (_, annotations) in enumerate(CLASSES[:-1]):
        members = set().union(*(_members(raw, a) for a in annotations))
        idx = base.ids(members)
        idx = idx[~assigned[idx]]
        cls[idx] = ci
        assigned[idx] = True
    if shuffle:
        groups = cls if shuffle["mode"] == "block" else None
        shuffled = shuffle_targets(base.contacts, int(shuffle["seed"]), groups=groups)
        base = BrainNetwork(skids=base.skids, signs=base.signs, weights=base.weights, contacts=shuffled).reweighted(
            signs=base.signs
        )
    left, right = _members(raw, "mw left"), _members(raw, "mw right")
    app = _members(raw, "mw ORN appetitive")
    kc = _members(raw, "mw KC")
    names = {n["skid"]: n["name"] for n in neurons}
    ppam = [s for s in winding if names[s].split(" ")[0] in PPAM_NAMES]
    by_name = {names[s]: base.index[s] for s in winding if s in base.index}
    for name in (fixed_signs or {}):
        if name not in by_name:
            raise SystemExit(f"fixed sign: unknown neuron {name!r}")

    def sample_signs(seed: int):
        """Sign realization of ``seed`` (also for seeds outside the fit sets)."""
        v = resolve_signs(neurons, SignPolicy(mode="sample", p_excitatory=P_EXC, seed=seed))
        for name, sign in (fixed_signs or {}).items():
            v[by_name[name]] = int(sign)
        return v

    signs = {seed: sample_signs(seed) for seed in TRAIN_SEEDS + TEST_SEEDS}
    return {
        "base": base,
        "cls": cls,
        "signs": signs,
        "inh_known": np.array([n["fast_sign"] == -1 for n in neurons]),
        "odor_left": base.ids(app & left),
        "odor_right": base.ids(app & right),
        "kc_left": base.ids(kc & left),
        "kc_right": base.ids(kc & right),
        "sugar": base.ids(_members(raw, "sugar sensory")),
        "ppam": base.ids(ppam),
        "class_sizes": {name: int((cls == i).sum()) for i, (name, _) in enumerate(CLASSES)},
        "orn_all": base.ids(_members(raw, "mw ORN")),
        "kc_all": base.ids(_members(raw, "mw KC")),
        "free_idx": base.ids(free_sign_skids),
        "free_skids": [s for s in free_sign_skids if s in base.index],
        "groups": _motor_sets(raw, base, names),
        "fixed_signs": dict(fixed_signs or {}),
        "sample_signs": sample_signs,
    }


def _motor_sets(raw, base, names):
    """Identified output groups and somatosensory input sets (index arrays)."""
    listed = [names.get(s, "") for s in base.skids]
    mdn = base.ids(_members(raw, "MDNs"))
    forward = np.setdiff1d(base.ids(_members(raw, "lv dVNC to A8+A9")), mdn)
    pdm = np.array([i for i, n in enumerate(listed) if n.startswith("PDM-DN")], dtype=np.int64)
    sez_dn1 = np.array([i for i, n in enumerate(listed) if n.startswith("SEZ-DN1")], dtype=np.int64)
    # Anterior/head touch: first-order sensory inputs (AN/MxN external sensory,
    # v'td, pCC) with >= 2 contacts onto Winding mechano-II/III 2nd-order
    # neurons, i.e. the class II/III touch pathway into the brain.
    pn = base.ids(_members(raw, "mw mechano-II/III 2nd_order"))
    into = np.asarray(base.contacts[:, pn].sum(axis=1)).ravel()
    first = _members(raw, "mw sens") | _members(raw, "mw A1 ascending class II_III")
    touch = np.array(sorted(base.index[s] for s in first if s in base.index and into[base.index[s]] >= 2), dtype=np.int64)
    return {
        "MDN": mdn,
        "PDM-DN": pdm,
        "SEZ-DN1": sez_dn1,
        "dVNC_to_A8_A9": forward,
        "touch_II_III": touch,
        "A1_ascending_noci": base.ids(_members(raw, "mw A1 ascending noci")),
        "A1_ascending_mechano": base.ids(_members(raw, "mw A1 ascending mechano")),
        "dVNC": base.ids(_members(raw, "mw dVNC")),
        "MBON": base.ids(_members(raw, "mw MBON")),
    }


def motor_groups(state):
    return state["groups"]


def touch_path_skids(k: int) -> tuple[str, ...]:
    """Top-k unknown-sign neurons that both receive head-touch signal (<= 3 hops)
    and reach the MDNs (<= 2 hops), scored by the product of input fractions."""
    return path_skids(k, "touch_II_III", "MDN")


def pdm_path_skids(k: int) -> tuple[str, ...]:
    """Top-k unknown-sign neurons on appetitive-ORN -> PDM-DN paths (ORN -> PN ->
    LH-LN1 -> LH-LN2 -> PDM-DN in Tastekin et al. 2018, whose motif signs "are
    unknown"); ORN reach <= 3 hops, PDM-DN reach <= 2 hops."""
    return path_skids(k, "ORN_appetitive", "PDM-DN")


def path_skids(k: int, source: str, target: str) -> tuple[str, ...]:
    import scipy.sparse as sparse  # noqa: PLC0415

    compiled = json.loads(COMPILED.read_text(encoding="utf-8"))
    neurons = [n for n in compiled["neurons"] if n["winding_2023"]]
    base = build_network(compiled, SignPolicy(mode="silent"), BrainParams(), include={n["skid"] for n in neurons})
    unknown = np.array([n["fast_sign"] is None for n in neurons])
    with tarfile.open(SNAPSHOT) as archive:
        raw = json.load(archive.extractfile("annotations_for_skeletons.json"))
    names = {n["skid"]: n["name"] for n in neurons}
    groups = _motor_sets(raw, base, names)
    groups["ORN_appetitive"] = base.ids(_members(raw, "mw ORN appetitive"))
    a = sparse.csr_matrix(base.contacts, dtype=float)
    total = np.asarray(a.sum(axis=0)).ravel()
    total[total == 0] = 1.0
    f = a.multiply(1.0 / total).tocsr()  # pre -> post, as fraction of post input
    v = np.zeros(a.shape[0])
    v[groups[source]] = 1.0
    reach = np.zeros_like(v)
    for _ in range(3):
        v = f.T @ v
        reach += v
    w = np.zeros(a.shape[0])
    w[groups[target]] = 1.0
    back = np.zeros_like(w)
    for _ in range(2):
        w = f @ w
        back += w
    score = reach * back
    score[~unknown] = 0
    score[groups[target]] = 0
    return tuple(base.skids[i] for i in np.argsort(-score)[:k] if score[i] > 0)


def pdm_input_skids(k: int) -> tuple[str, ...]:
    """Top-k unknown-sign presynaptic partners of the two PDM-DNs, by L1EM contacts."""
    return _input_skids(k, lambda raw, base, names: _motor_sets(raw, base, names)["PDM-DN"])


def _input_skids(k, target_fn):
    compiled = json.loads(COMPILED.read_text(encoding="utf-8"))
    neurons = [n for n in compiled["neurons"] if n["winding_2023"]]
    base = build_network(compiled, SignPolicy(mode="silent"), BrainParams(), include={n["skid"] for n in neurons})
    unknown = np.array([n["fast_sign"] is None for n in neurons])
    with tarfile.open(SNAPSHOT) as archive:
        raw = json.load(archive.extractfile("annotations_for_skeletons.json"))
    target = target_fn(raw, base, {n["skid"]: n["name"] for n in neurons})
    into = np.asarray(base.contacts[:, target].sum(axis=1)).ravel()
    into[target] = 0
    into[~unknown] = 0
    return tuple(base.skids[i] for i in np.argsort(-into)[:k] if into[i] > 0)


def homolog_name(name: str) -> str | None:
    """Left/right homolog name by swapping the side token, or None."""
    import re  # noqa: PLC0415

    swapped = re.sub(r"(?<![A-Za-z])(left|right|Left|Right|L|R)(?![A-Za-z])",
                     lambda m: {"left": "right", "right": "left", "Left": "Right", "Right": "Left", "L": "R", "R": "L"}[m.group(1)], name)
    return swapped if swapped != name else None


def pair_groups(skids, names) -> list[list[int]]:
    """Positions in ``skids`` grouped by left/right homolog (singletons stay alone)."""
    pos = {names[s]: i for i, s in enumerate(skids)}
    seen, groups = set(), []
    for i, s in enumerate(skids):
        if i in seen:
            continue
        other = homolog_name(names[s])
        j = pos.get(other) if other else None
        group = [i] if j is None or j in seen or j == i else [i, j]
        seen.update(group)
        groups.append(group)
    return groups


def mdn_input_skids(k: int) -> tuple[str, ...]:
    """Top-k unknown-sign presynaptic partners of the MDNs, by L1EM contacts."""
    compiled = json.loads(COMPILED.read_text(encoding="utf-8"))
    neurons = [n for n in compiled["neurons"] if n["winding_2023"]]
    base = build_network(compiled, SignPolicy(mode="silent"), BrainParams(), include={n["skid"] for n in neurons})
    unknown = np.array([n["fast_sign"] is None for n in neurons])
    with tarfile.open(SNAPSHOT) as archive:
        raw = json.load(archive.extractfile("annotations_for_skeletons.json"))
    mdn = base.ids(_members(raw, "MDNs"))
    into = np.asarray(base.contacts[:, mdn].sum(axis=1)).ravel()
    into[mdn] = 0
    into[~unknown] = 0
    return tuple(base.skids[i] for i in np.argsort(-into)[:k] if into[i] > 0)


def background_rates(state, hz, orn_hz=None):
    """Spontaneous input to every neuron except KCs (larval KCs are nearly silent at rest).

    ``orn_hz`` gives the ORNs their own input rate. Larval ORNs fire
    spontaneously at 7.6 +/- 0.62 Hz (w1118, n = 296; Hoare et al. 2011 PLoS ONE
    6:e22996), which the shared ``hz`` leaves at about 0.4 Hz. With 6 mV events,
    about 265 Hz of input gives a 7.6 Hz resting rate (calibrated on the v6 fit).
    """
    rates = np.full(len(state["base"].skids), float(hz))
    if orn_hz is not None:
        rates[state["orn_all"]] = float(orn_hz)
    rates[state["kc_all"]] = 0.0
    return rates


def _init_worker(
    free_sign_skids=(), reward_contrast=False, bg_hz=0.0, bg_mv=0.0, shuffle=None, motor_targets=False,
    x_fixed=None, free_dims=None, pdm_targets=False, strict_laterality=False, orn_bg_hz=None,
    fixed_signs=None, dim_groups=None, pdm_weight=1.0,
):
    _STATE.update(setup(tuple(free_sign_skids), shuffle, fixed_signs))
    _STATE["pdm_weight"] = pdm_weight
    if dim_groups is not None:
        _STATE["dim_groups"] = [np.asarray(g, dtype=np.int64) for g in dim_groups]
    _STATE["pdm_targets"] = pdm_targets
    _STATE["orn_bg_hz"] = orn_bg_hz
    _STATE["strict_laterality"] = strict_laterality
    if x_fixed is not None:
        _STATE["x_fixed"] = np.asarray(x_fixed, dtype=float)
        _STATE["free_dims"] = np.asarray(free_dims, dtype=np.int64)
    _STATE["reward_contrast"] = reward_contrast
    _STATE["motor_targets"] = motor_targets
    if bg_hz > 0:
        _STATE["background"] = {"background_hz": background_rates(_STATE, bg_hz, orn_bg_hz), "background_weight_mv": bg_mv}


def evaluate_free(z):
    """Evaluate with only the unfrozen dimensions varied (``--freeze-classes``)."""
    return evaluate(expand(_STATE["x_fixed"], z, _STATE.get("dim_groups"), _STATE["free_dims"]))


def expand(x_fixed, z, dim_groups, free_dims):
    """Write CMA coordinates into x; a tied group shares one coordinate."""
    x = np.asarray(x_fixed, dtype=float).copy()
    if dim_groups is None:
        x[free_dims] = z
    else:
        for value, group in zip(z, dim_groups):
            x[group] = value
    return x


def _hinge(value, low=None, high=None, scale=1.0):
    loss = 0.0
    if low is not None and value < low:
        loss += ((low - value) / scale) ** 2
    if high is not None and value > high:
        loss += ((value - high) / scale) ** 2
    return loss


def row_scale(x, state):
    x = np.asarray(x, dtype=float)
    scale = np.exp(x[: len(CLASSES)])[state["cls"]]
    return scale * np.where(state["inh_known"], np.exp(x[len(CLASSES)]), 1.0)


def evaluate(x, seeds=TRAIN_SEEDS, side="left", state=None, detail=False):
    s = state or _STATE
    x = np.asarray(x, dtype=float)
    n_scale = len(CLASSES) + 1
    scale = row_scale(x[:n_scale], s)
    free_idx = s.get("free_idx", np.array([], dtype=np.int64))
    free_signs = np.where(x[n_scale : n_scale + free_idx.size] >= 0.0, 1, -1).astype(np.int8)
    odor = s["odor_left"] if side == "left" else s["odor_right"]
    kc_ipsi = s["kc_left"] if side == "left" else s["kc_right"]
    kc_contra = s["kc_right"] if side == "left" else s["kc_left"]
    total, rows = 0.0, []
    for seed in seeds:
        signs = s["signs"][seed].copy()
        signs[free_idx] = free_signs
        net = s["base"].reweighted(signs=signs, row_scale=scale, w_syn_mv=W_BASE)
        bg = s.get("background") or {}
        run = lambda inputs: simulate(  # noqa: E731
            net, 800.0, inputs, (0.0, 500.0), seed=seed, late_from_ms=600.0, **bg
        )
        b = run({}) if bg else None
        strong = run({int(i): 150.0 for i in s["orn_all"]})
        o = run({int(i): 150.0 for i in odor})
        g = run({int(i): 150.0 for i in s["sugar"]})
        if b is None:
            strong_late = strong.late_counts.sum() / max(1, strong.spike_counts.sum())
            late = (o.late_counts.sum() + g.late_counts.sum()) / max(1, o.spike_counts.sum() + g.spike_counts.sum())
            ppam_base = np.zeros(len(s["ppam"]))
        else:
            # With spontaneous input, "self-sustained" means late activity in
            # excess of the no-stimulus run; excess below 2% of spikes is noise.
            def excess(r):
                e = (r.late_counts.sum() - b.late_counts.sum()) / max(1, r.spike_counts.sum())
                return float(max(0.0, e - 0.02))

            strong_late = excess(strong)
            late = excess(o) + excess(g)
            ppam_base = b.rates_hz()[s["ppam"]]
        ipsi = float((o.spike_counts[kc_ipsi] > 0).mean())
        contra = float((o.spike_counts[kc_contra] > 0).mean())
        ppam_rates = g.rates_hz()[s["ppam"]] - ppam_base
        ppam_odor = float((o.rates_hz()[s["ppam"]] - ppam_base).mean())
        contrast = _hinge(ppam_odor, None, 0.5 * float(ppam_rates.mean()), 5.0) if s.get("reward_contrast") else 0.0
        max_rate = float(max(o.rates_hz().max(), g.rates_hz().max()))
        motor = {}
        motor_loss = 0.0
        pdm_loss = 0.0
        if s.get("motor_targets"):
            # Descending-output targets (qualitative, docs/L1EM_DESCENDING_TARGETS_AND_SPONTANEOUS_CRAWL_V0.md):
            # head touch -> MDN (larvae back up on anterior touch); appetitive odor
            # and sugar do not recruit MDN; resting MDN stays low.
            grp = s["groups"]
            t = run({int(i): 150.0 for i in grp["touch_II_III"]})
            ref = b.rates_hz()[grp["MDN"]].mean() if b is not None else 0.0
            motor = {
                "mdn_touch_evoked_hz": float(t.rates_hz()[grp["MDN"]].mean() - ref),
                "mdn_odor_evoked_hz": float(o.rates_hz()[grp["MDN"]].mean() - ref),
                "mdn_sugar_evoked_hz": float(g.rates_hz()[grp["MDN"]].mean() - ref),
                "mdn_baseline_hz": float(ref),
                "forward_dn_baseline_hz": float(b.rates_hz()[grp["dVNC_to_A8_A9"]].mean()) if b is not None else 0.0,
            }
            mbon_ref = b.rates_hz()[grp["MBON"]] if b is not None else 0.0
            mbon_evoked = o.rates_hz()[grp["MBON"]] - mbon_ref
            motor["mbon_odor_evoked_hz"] = float(mbon_evoked.mean())
            motor["mbon_odor_active_fraction"] = float((mbon_evoked > 2.0).mean())
            if s.get("pdm_targets"):
                # Functional requirement (not a measured PDM-DN response):
                # high ORN activity suppresses turning and ORN inhibition
                # promotes it (Schulze 2015), and PDM-DN drives stops/turns
                # on negative gradients (Tastekin 2018), so appetitive odor
                # should lower PDM-DN below its resting rate.
                pdm_ref = b.rates_hz()[grp["PDM-DN"]].mean() if b is not None else 0.0
                motor["pdm_odor_evoked_hz"] = float(o.rates_hz()[grp["PDM-DN"]].mean() - pdm_ref)
                motor["pdm_baseline_hz"] = float(pdm_ref)
                pdm_loss += _hinge(motor["pdm_odor_evoked_hz"], None, -1.0, 1.0)
                pdm_loss += _hinge(motor["pdm_baseline_hz"], 2.0, None, 1.0)
                if s.get("orn_bg_hz") is not None and b is not None:
                    # Only meaningful once ORNs have a spontaneous rate: silencing
                    # it (what an odor decrease does, Schulze 2015) should raise
                    # PDM-DN (Tastekin 2018: PDM-DN responds to odor decreases).
                    quiet = dict(bg, background_hz=np.asarray(bg["background_hz"], dtype=float).copy())
                    quiet["background_hz"][s["orn_all"]] = 0.0
                    q = simulate(net, 800.0, {}, (0.0, 500.0), seed=seed, late_from_ms=600.0, **quiet)
                    motor["pdm_orn_silenced_hz"] = float(q.rates_hz()[grp["PDM-DN"]].mean() - pdm_ref)
                    pdm_loss += _hinge(motor["pdm_orn_silenced_hz"], 2.0, None, 1.0)
            if b is not None:
                late += max(0.0, (t.late_counts.sum() - b.late_counts.sum()) / max(1, t.spike_counts.sum()) - 0.02)
            max_rate = max(max_rate, float(t.rates_hz().max()))
            motor_loss = (
                _hinge(motor["mdn_touch_evoked_hz"], 15.0, None, 5.0)
                + _hinge(motor["mdn_odor_evoked_hz"], None, 2.0, 2.0)
                + _hinge(motor["mdn_sugar_evoked_hz"], None, 2.0, 2.0)
                + _hinge(motor["mdn_baseline_hz"], None, 3.0, 2.0)
                # Memory readout needs odor-driven MBONs (functional requirement;
                # the motor-only refit v3b lost it and with it conditioning).
                + _hinge(motor["mbon_odor_evoked_hz"], 3.0, None, 1.5)
                + _hinge(motor["mbon_odor_active_fraction"], 0.3, None, 0.1)
            )
        loss = (
            50.0 * strong_late
            + 5.0 * float(strong_late > 0)
            + 50.0 * late
            + 5.0 * float(late > 0)
            + _hinge(ipsi, 0.03, 0.15, 0.03)
            + (
                _hinge(contra, None, 0.2 * ipsi, 0.01)
                if s.get("strict_laterality")
                else _hinge(contra, None, 0.5 * ipsi + 0.01, 0.03)
            )
            + _hinge(float((ppam_rates > 1.0).mean()), 0.5, None, 0.25)
            + _hinge(float(ppam_rates.mean()), 5.0, None, 5.0)
            + _hinge(max_rate, None, 300.0, 50.0)
            + contrast
            + motor_loss
            + s.get("pdm_weight", 1.0) * pdm_loss
            + (_hinge(float(ppam_base.mean()), None, 15.0, 5.0) if b is not None else 0.0)
        )
        total += loss
        rows.append(
            {
                "seed": seed,
                "loss": round(loss, 4),
                "self_sustained": bool(late > 0),
                "self_sustained_all_orn_150hz": bool(strong_late > 0),
                "kc_ipsi_fraction": round(ipsi, 3),
                "kc_contra_fraction": round(contra, 3),
                "ppam_active_fraction": round(float((ppam_rates > 1.0).mean()), 3),
                "ppam_mean_rate_hz": round(float(ppam_rates.mean()), 1),
                "ppam_mean_rate_odor_only_hz": round(ppam_odor, 1),
                "ppam_baseline_rate_hz": round(float(ppam_base.mean()), 1),
                "max_rate_hz": round(max_rate, 1),
                "active_neurons_odor": int((o.spike_counts > 0).sum()),
                **{k: round(v, 2) for k, v in motor.items()},
            }
        )
    x0 = np.full(n_scale, np.log(0.6 / W_BASE))
    x0[-1] = 0.0
    mean = total / len(seeds) + REG * float(np.sum((x[:n_scale] - x0) ** 2))
    return (mean, rows) if detail else mean


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--generations", type=int, default=25)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=LOCAL / "runs" / "celltype_fit_v0.json")
    parser.add_argument("--free-signs", type=int, default=0, help="fit signs of the top-K ranked unknown neurons")
    parser.add_argument("--ranking", type=Path, default=LOCAL / "runs" / "sign_sensitivity_fitted_v0.json")
    parser.add_argument("--init", type=Path, default=None, help="start from a previous fit JSON (scales, and signs if same K)")
    parser.add_argument(
        "--reward-contrast", action="store_true",
        help="require odor-evoked pPAM rate <= 0.5 x sugar-evoked rate (functional requirement, not a measured value)",
    )
    parser.add_argument("--shuffle", default=None, help="null model, e.g. block:1 or full:1 (see brain_sim.shuffle_targets)")
    parser.add_argument("--bg-hz", type=float, default=0.0, help="spontaneous Poisson input per non-KC neuron")
    parser.add_argument("--bg-mv", type=float, default=6.0)
    parser.add_argument("--orn-bg-hz", type=float, default=None, help="separate spontaneous input rate for ORNs (265 gives the measured 7.6 Hz rest)")
    parser.add_argument(
        "--motor-targets", action="store_true",
        help="add descending-output targets: head touch -> MDN, odor/sugar do not recruit MDN (qualitative)",
    )
    parser.add_argument("--free-mdn-input-signs", type=int, default=0, help="also fit signs of the top-K unknown MDN inputs")
    parser.add_argument("--free-touch-path-signs", type=int, default=0, help="also fit signs of top-K unknown neurons on head-touch -> MDN paths")
    parser.add_argument("--pdm-targets", action="store_true", help="add PDM-DN targets: appetitive odor lowers PDM-DN (needs --motor-targets)")
    parser.add_argument(
        "--strict-laterality", action="store_true",
        help="contralateral KC activation <= 0.2 x ipsilateral, 10x weight (Zimmerman 2026: almost entirely ipsilateral)",
    )
    parser.add_argument("--free-pdm-path-signs", type=int, default=0, help="also fit signs of top-K unknown neurons on ORN -> PDM-DN paths")
    parser.add_argument(
        "--freeze-classes", default="",
        help="comma list of presynaptic classes whose scales stay at --init (e.g. the MB learning block)",
    )
    parser.add_argument("--freeze-init-signs", action="store_true", help="keep the free signs inherited from --init fixed")
    parser.add_argument("--fixed-signs", default="", help="comma list NAME=+1|-1: sign fixed for every sample (MODEL_ASSUMPTION prior)")
    parser.add_argument("--free-pdm-input-signs", type=int, default=0, help="also fit signs of the top-K unknown direct inputs to PDM-DN")
    parser.add_argument("--thaw-pdm-signs", action="store_true", help="with --freeze-init-signs: keep PDM path/input signs free")
    parser.add_argument("--tie-pairs", action="store_true", help="free signs of left/right homologs share one parameter")
    parser.add_argument("--pdm-weight", type=float, default=1.0, help="weight of the PDM-DN target terms")
    args = parser.parse_args(argv)

    free = ()
    if args.free_signs:
        ranking = json.loads(args.ranking.read_text(encoding="utf-8"))
        free = tuple(item["skid"] for item in ranking["top50"][: args.free_signs])
    if args.free_mdn_input_signs:
        free = free + tuple(k for k in mdn_input_skids(args.free_mdn_input_signs) if k not in free)
    if args.free_touch_path_signs:
        free = free + tuple(k for k in touch_path_skids(args.free_touch_path_signs) if k not in free)
    pdm_set = set()
    if args.free_pdm_path_signs:
        pdm_set |= set(pdm_path_skids(args.free_pdm_path_signs))
        free = free + tuple(k for k in pdm_path_skids(args.free_pdm_path_signs) if k not in free)
    if args.free_pdm_input_signs:
        pdm_set |= set(pdm_input_skids(args.free_pdm_input_signs))
        free = free + tuple(k for k in pdm_input_skids(args.free_pdm_input_signs) if k not in free)
    fixed_signs = {}
    for item in filter(None, (t.strip() for t in args.fixed_signs.split(","))):
        name, value = item.rsplit("=", 1)
        fixed_signs[name.strip()] = 1 if float(value) > 0 else -1
    if fixed_signs:
        compiled_names = {n["skid"]: n["name"] for n in json.loads(COMPILED.read_text(encoding="utf-8"))["neurons"]}
        free = tuple(k for k in free if compiled_names.get(k) not in fixed_signs)
    shuffle = None
    if args.shuffle:
        mode, seed = args.shuffle.split(":")
        shuffle = {"mode": mode, "seed": int(seed)}
    state = setup(free, shuffle, fixed_signs)
    state["pdm_weight"] = args.pdm_weight
    state["reward_contrast"] = args.reward_contrast
    state["motor_targets"] = args.motor_targets
    state["pdm_targets"] = args.pdm_targets
    state["orn_bg_hz"] = args.orn_bg_hz
    state["strict_laterality"] = args.strict_laterality
    if args.bg_hz > 0:
        state["background"] = {"background_hz": background_rates(state, args.bg_hz, args.orn_bg_hz), "background_weight_mv": args.bg_mv}
    n_scale = len(CLASSES) + 1
    dims = n_scale + len(state["free_idx"])
    x0 = np.zeros(dims)
    x0[:n_scale] = np.log(0.6 / W_BASE)  # start inside the bounded regime found by the probe
    x0[n_scale - 1] = 0.0
    k = 0
    reused = np.zeros(dims, dtype=bool)
    if args.init is not None:
        init = json.loads(args.init.read_text(encoding="utf-8"))
        prev = init["best_x"]
        x0[:n_scale] = prev[:n_scale]
        # Reuse previously fitted signs, matched by neuron; new free signs
        # start undecided (0 = threshold).
        prev_skids = list(init.get("fitted_free_signs", {}))
        if len(prev_skids) != len(prev) - n_scale:  # older fits: match by position
            prev_skids = state["free_skids"][: max(0, len(prev) - n_scale)]
        prev_x = dict(zip(prev_skids, prev[n_scale:]))
        for i, skid in enumerate(state["free_skids"]):
            if skid in prev_x:
                x0[n_scale + i] = prev_x[skid]
                reused[n_scale + i] = True
        k = int(reused.sum())
    frozen = {name.strip() for name in args.freeze_classes.split(",") if name.strip()}
    unknown = frozen - {name for name, _ in CLASSES}
    if unknown:
        raise SystemExit(f"unknown classes: {sorted(unknown)}")
    if (frozen or args.freeze_init_signs) and args.init is None:
        raise SystemExit("--freeze-classes/--freeze-init-signs need --init")
    fixed_mask = np.zeros(dims, dtype=bool)
    for i, (name, _) in enumerate(CLASSES):
        fixed_mask[i] = name in frozen
    if args.freeze_init_signs:
        thaw = np.zeros(dims, dtype=bool)
        if args.thaw_pdm_signs:
            for i, skid in enumerate(state["free_skids"]):
                thaw[n_scale + i] = skid in pdm_set
        fixed_mask |= reused & ~thaw
    free_dims = np.flatnonzero(~fixed_mask)
    dim_groups = None
    if args.tie_pairs:
        compiled_names = {n["skid"]: n["name"] for n in json.loads(COMPILED.read_text(encoding="utf-8"))["neurons"]}
        free_sign_dims = [d for d in free_dims if d >= n_scale]
        groups = pair_groups([state["free_skids"][d - n_scale] for d in free_sign_dims], compiled_names)
        dim_groups = [[int(d)] for d in free_dims if d < n_scale]
        for g in groups:
            members = [int(free_sign_dims[i]) for i in g]
            # Start a tied pair at the mean of its members (disagreeing pairs start undecided).
            x0[members] = float(np.mean(x0[members]))
            dim_groups.append(members)
    baseline = {
        "start_point_train": evaluate(x0, state=state, detail=True),
    }
    mean0 = x0[free_dims] if dim_groups is None else np.array([x0[g[0]] for g in dim_groups])
    es = CMAES(mean=mean0, sigma=0.4, seed=0)
    history = []
    started = time.time()
    initargs = (free, args.reward_contrast, args.bg_hz, args.bg_mv, shuffle, args.motor_targets, x0, free_dims, args.pdm_targets, args.strict_laterality, args.orn_bg_hz, fixed_signs, dim_groups, args.pdm_weight)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=initargs) as pool:
        for gen in range(args.generations):
            xs = es.ask()
            losses = np.array(list(pool.map(evaluate_free, xs)))
            es.tell(xs, losses)
            history.append({"generation": gen, "best": round(float(losses.min()), 4), "median": round(float(np.median(losses)), 4), "sigma": round(es.sigma, 4)})
            print(json.dumps(history[-1] | {"elapsed_s": round(time.time() - started)}), flush=True)
    best = expand(x0, es.best_x, dim_groups, free_dims)
    train_loss, train_rows = evaluate(best, TRAIN_SEEDS, "left", state, detail=True)
    held_loss, held_rows = evaluate(best, TEST_SEEDS, "right", state, detail=True)
    scales = {name: round(float(np.exp(best[i])), 4) for i, (name, _) in enumerate(CLASSES)}
    report = {
        "provenance": "MODEL_FITTED",
        "w_base_mv": W_BASE,
        "p_excitatory_unknown": P_EXC,
        "train_seeds": list(TRAIN_SEEDS),
        "held_out_seeds": list(TEST_SEEDS),
        "regularization": REG,
        "reward_contrast": args.reward_contrast,
        "motor_targets": args.motor_targets,
        "pdm_targets": args.pdm_targets,
        "strict_laterality": args.strict_laterality,
        "shuffle": shuffle,
        "frozen_classes": sorted(frozen),
        "frozen_init_signs": bool(args.freeze_init_signs and k > 0),
        "background_hz": args.bg_hz,
        "background_mv": args.bg_mv if args.bg_hz > 0 else None,
        "orn_background_hz": args.orn_bg_hz,
        "fixed_signs": fixed_signs,
        "tied_pairs": bool(args.tie_pairs),
        "pdm_weight": args.pdm_weight,
        "class_sizes": state["class_sizes"],
        "fitted_scale_by_presynaptic_class": scales,
        "fitted_mv_per_contact_by_class": {k: round(v * W_BASE, 4) for k, v in scales.items()},
        "fitted_known_inhibitory_gain": round(float(np.exp(best[n_scale - 1])), 4),
        "fitted_free_signs": {
            skid: int(1 if best[n_scale + i] >= 0 else -1) for i, skid in enumerate(state["free_skids"])
        },
        "baseline": {k: {"loss": round(v[0], 4), "runs": v[1]} for k, v in baseline.items()},
        "train": {"loss": round(train_loss, 4), "runs": train_rows},
        "held_out_right_odor_new_seeds": {"loss": round(held_loss, 4), "runs": held_rows},
        "history": history,
        "best_x": [float(v) for v in best],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("history", "best_x")}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
