#!/usr/bin/env python3
"""Offline M4 Connectome & Step 98 Bottleneck Audit (0 simulations).

Maps causal connectome paths from Odor A/B ORNs -> KCs -> MBONs -> CN/LHN ->
descending outputs (PDM-DN, lv dVNC to T3+A1 left/right, dVNC_to_A8_A9, MDN),
audits Step 98 behavioral bottlenecks and archived valence10/motion/dynamic
4-contrast signals, and evaluates candidate klinokinesis/klinotaxis readout
pathways when steering_current_a / cast_steering_input_current_a /
pdm_tonic_fraction are unblocked.

Strictly offline: imports no simulator loop and executes 0 simulations.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import tarfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]

import fit_l1em_celltype_scales as fit  # noqa: E402
from gradient_gap import contrast, summary as gap_summary  # noqa: E402
from oraclarva.brain_body import BrainContext  # noqa: E402
from oraclarva import research_baseline  # noqa: E402
import run_brain_odor_navigation as nav  # noqa: E402
import run_l1em_conditioning as cond  # noqa: E402

LOCAL = ROOT / "data/local/l1em_public_connectome"
VALENCE10 = LOCAL / "runs/control/mujoco_v1/matched_retention98/valence10"
RESEARCH98 = ROOT / "data/local/research98"
TURN_TOUCH_SUMMARY = RESEARCH98 / "turn_touch_diag/summary.json"

NAMED_MBONS = (
    "MBON-m1",
    "MBON-i1",
    "MBON-j1",
    "MBON-f1",
    "MBON-n1",
    "MBON-k1",
    "MBON-e1",
    "MBON-e2",
    "MBON-h1",
    "MBON-a1",
    "MBON-b1",
    "MBON-c1",
    "MBON-d1",
    "MBON-g1",
)
NAMED_RELAYS = ("CN-33", "mw CN", "mw LHN", "mw FBN", "mw FB2N", "mw FFN", "mw dSEZ")


def _load_connectome_and_context():
    ref = research_baseline.baseline()
    fit_path = ROOT / ref["fit"]
    research_baseline.verify_fit(fit_path)
    p = ref["parameters"]
    ctx = BrainContext.load(fit_path, p["bg_hz"], p["bg_mv"], {"PDM-DN": p["pdm_input_gain"]})
    cond._setup(str(fit_path), 0.002, p["bg_hz"], p["bg_mv"], 8.0)
    st = cond._S
    steer = nav.steering_groups(ctx)
    compiled = json.loads(fit.COMPILED.read_text(encoding="utf-8"))
    meta = {r["skid"]: r for r in compiled["neurons"]}
    with tarfile.open(fit.SNAPSHOT) as archive:
        raw = json.load(archive.extractfile("annotations_for_skeletons.json"))
    base = ctx.state["base"]

    def members(ann: str) -> set[int]:
        return set(base.ids(fit._members(raw, ann)).tolist())

    left_set = members("mw left")
    right_set = members("mw right")
    origin = np.array(
        ["data" if meta[sk]["fast_sign"] in (-1, 1) else "sample" for sk in base.skids],
        dtype=object,
    )
    origin[ctx.state["free_idx"]] = "fit"

    # Map each neuron index to cell-type class and named MBON / relay annotations
    cls_names = [name for name, _ in fit.CLASSES]
    neuron_cls = [cls_names[int(c)] for c in ctx.state["cls"]]

    mbon_tags: dict[int, list[str]] = defaultdict(list)
    for tag in NAMED_MBONS:
        for idx in members(tag):
            mbon_tags[idx].append(tag)
    cn33_ids = sorted(members("CN-33"))
    lhn_ids = sorted(members("mw LHN"))
    cn_ids = sorted(members("mw CN"))
    pn_ids = sorted(members("mw all PNs"))

    nets = [ctx.network(s) for s in range(6)]
    return dict(
        ref=ref,
        ctx=ctx,
        st=st,
        steer=steer,
        meta=meta,
        raw=raw,
        base=base,
        nets=nets,
        left_set=left_set,
        right_set=right_set,
        origin=origin,
        neuron_cls=neuron_cls,
        mbon_tags=mbon_tags,
        cn33_ids=cn33_ids,
        lhn_ids=lhn_ids,
        cn_ids=cn_ids,
        pn_ids=pn_ids,
        members=members,
    )


def audit_part_a_paths(env: dict) -> dict:
    """Map ORN -> PN -> KC -> MBON -> CN/LHN -> descending pathways & sign provenance."""
    ctx, st, steer = env["ctx"], env["st"], env["steer"]
    base, nets, origin = env["base"], env["nets"], env["origin"]
    left_set, right_set = env["left_set"], env["right_set"]
    contacts = base.contacts
    w0 = nets[0].weights

    # 1. ORN -> PN -> KC asymmetry (Odor A vs Odor B, Left vs Right)
    pn_idx = np.array(env["pn_ids"], dtype=np.int64)
    kc_idx = st["kc"]
    kc_left = set(ctx.state["kc_left"].tolist())
    kc_right = set(ctx.state["kc_right"].tolist())

    orn_sets = {
        "odorA_all": st["odor_a"],
        "odorA_left": np.array([i for i in st["odor_a"] if i in left_set], dtype=np.int64),
        "odorA_right": np.array([i for i in st["odor_a"] if i in right_set], dtype=np.int64),
        "odorB_all": st["odor_b"],
        "odorB_left": np.array([i for i in st["odor_b"] if i in left_set], dtype=np.int64),
        "odorB_right": np.array([i for i in st["odor_b"] if i in right_set], dtype=np.int64),
    }

    orn_pn_kc = {}
    kc_2hop_drive = {}
    for key, idx in orn_sets.items():
        c_pn = contacts[idx][:, pn_idx].sum(axis=0).A1
        w_pn = w0[idx][:, pn_idx].sum(axis=0).A1
        # 2-hop ORN -> PN -> KC
        pn_drive = w0[idx].sum(axis=0).A1
        pn_only = np.zeros_like(pn_drive)
        pn_only[pn_idx] = pn_drive[pn_idx]
        kc_drive = (w0.T @ pn_only)[kc_idx]
        kc_2hop_drive[key] = kc_drive
        kc_c_2hop = ((contacts[idx][:, pn_idx] @ contacts[pn_idx][:, kc_idx])).sum(axis=0).A1
        orn_pn_kc[key] = dict(
            n_orns=int(len(idx)),
            direct_pn_targets=int((c_pn > 0).sum()),
            direct_pn_contacts=int(c_pn.sum()),
            direct_pn_mv=round(float(w_pn.sum()), 2),
            twohop_kc_contacts=int(kc_c_2hop.sum()),
            twohop_kc_reached=int((kc_c_2hop > 0).sum()),
            twohop_kc_mv2_sum=round(float(kc_drive.sum()), 2),
            twohop_kc_left_mv2=round(float(sum(kc_drive[i] for i, k in enumerate(kc_idx) if k in kc_left)), 2),
            twohop_kc_right_mv2=round(float(sum(kc_drive[i] for i, k in enumerate(kc_idx) if k in kc_right)), 2),
        )

    # Overlap between Odor A and Odor B KCs
    a_kcs = set(np.flatnonzero(kc_2hop_drive["odorA_all"] > 0).tolist())
    b_kcs = set(np.flatnonzero(kc_2hop_drive["odorB_all"] > 0).tolist())
    kc_overlap = dict(
        n_kcs_total=int(len(kc_idx)),
        odorA_2hop_kcs=len(a_kcs),
        odorB_2hop_kcs=len(b_kcs),
        shared_2hop_kcs=len(a_kcs & b_kcs),
        drive_ratio_B_over_A=round(
            float(kc_2hop_drive["odorB_all"].sum() / max(1e-9, kc_2hop_drive["odorA_all"].sum())), 3
        ),
    )

    # 2. MBON table (all 48 MBONs: valence class, named tag, sign provenance, DAN modulation)
    dan_names = [ctx.names[i] for i in st["dan"]]
    ppam_local = [i for i, n in enumerate(dan_names) if n.split()[0] in ("MBE1b", "MBE1c", "MBE1d")]
    dl1_local = [i for i, n in enumerate(dan_names) if n.split()[0] in ("MBE4a", "MBE4f", "MBE4h")]
    app_set = set(st["app_local"].tolist())
    av_set = set(st["av_local"].tolist())
    dm = st["modulation"]

    # Descending target groups
    targets = {
        "PDM-DN": ctx.groups["PDM-DN"],
        "steer_L": steer["left"],
        "steer_R": steer["right"],
        "dVNC_fwd": ctx.groups["dVNC_to_A8_A9"],
        "MDN": ctx.groups["MDN"],
    }

    # Build 1-hop, 2-hop, 3-hop weight products from all 48 MBONs to each target across seeds 0..5
    # For each seed s: W_s is (N, N). For source vector e_i, 1-hop = W_s[i, tgt], 2-hop = (W_s^2)[i, tgt], 3-hop = (W_s^3)[i, tgt]
    # Also compute data-only (only edges whose presynaptic node has origin=='data') and data+fit masks
    mbon_idx = st["mbon"]
    mbon_rows = []
    # Precompute 1, 2, 3 hop transfer matrices (48 x len(tgt)) for each seed
    transfer = {t: {h: np.zeros((6, len(mbon_idx))) for h in (1, 2, 3)} for t in targets}
    transfer_data = {t: {h: np.zeros((6, len(mbon_idx))) for h in (1, 2, 3)} for t in targets}
    transfer_datafit = {t: {h: np.zeros((6, len(mbon_idx))) for h in (1, 2, 3)} for t in targets}

    # Also track direct MBON -> CN-33 / LHN / CN contacts & weights
    cn33_set = set(env["cn33_ids"])
    lhn_set = set(env["lhn_ids"])
    cn_set = set(env["cn_ids"])

    data_mask = (origin == "data")[:, None]
    datafit_mask = np.isin(origin, ("data", "fit"))[:, None]

    for s in range(6):
        W = nets[s].weights
        W_d = W.multiply(data_mask).tocsr()
        W_df = W.multiply(datafit_mask).tocsr()
        for t_name, t_idx in targets.items():
            # Backpropagate unit indicator from target: u_1 = W[:, t_idx].sum(axis=1) (or mean)
            # Wait: sum over target neurons is total drive to group; mean is per-neuron drive.
            # We store SUM across target neurons so steer_L (46) and steer_R (46) and PDM-DN (2) are explicit.
            for store, W_use in ((transfer, W), (transfer_data, W_d), (transfer_datafit, W_df)):
                u = np.zeros(W.shape[0])
                u[t_idx] = 1.0
                cur = W_use @ u
                store[t_name][1][s] = cur[mbon_idx]
                cur2 = W_use @ cur
                store[t_name][2][s] = cur2[mbon_idx]
                cur3 = W_use @ cur2
                store[t_name][3][s] = cur3[mbon_idx]

    for m_i, gi in enumerate(mbon_idx):
        sk = base.skids[gi]
        vc = "app" if m_i in app_set else ("av" if m_i in av_set else "other")
        signs_seeds = [int(nets[s].signs[gi]) for s in range(6)]
        row = dict(
            mbon_local_idx=int(m_i),
            global_idx=int(gi),
            skid=sk,
            name=ctx.names[gi],
            tags=env["mbon_tags"].get(int(gi), []),
            side="left" if gi in left_set else ("right" if gi in right_set else "other"),
            valence_class=vc,
            sign_origin=str(origin[gi]),
            fast_sign=env["meta"][sk]["fast_sign"],
            signs_0_5=signs_seeds,
            pPAM_mod=round(float(dm[ppam_local, m_i].sum()), 4),
            DL1_mod=round(float(dm[dl1_local, m_i].sum()), 4),
            kc_contacts=int(contacts[kc_idx, gi].sum()),
            contacts_to_CN33=int(contacts[gi, env["cn33_ids"]].sum()),
            contacts_to_LHN=int(contacts[gi, env["lhn_ids"]].sum()),
            contacts_to_CN=int(contacts[gi, env["cn_ids"]].sum()),
            contacts_to_PDM=int(contacts[gi, targets["PDM-DN"]].sum()),
            contacts_to_steer_L=int(contacts[gi, targets["steer_L"]].sum()),
            contacts_to_steer_R=int(contacts[gi, targets["steer_R"]].sum()),
            contacts_to_fwd=int(contacts[gi, targets["dVNC_fwd"]].sum()),
            contacts_to_MDN=int(contacts[gi, targets["MDN"]].sum()),
        )
        for t_name in ("PDM-DN", "steer_L", "steer_R", "dVNC_fwd", "MDN"):
            row[f"to_{t_name}_2hop_mean"] = round(float(transfer[t_name][2][:, m_i].mean()), 2)
            row[f"to_{t_name}_2hop_pos"] = int((transfer[t_name][2][:, m_i] > 0).sum())
            row[f"to_{t_name}_2hop_neg"] = int((transfer[t_name][2][:, m_i] < 0).sum())
            row[f"to_{t_name}_3hop_mean"] = round(float(transfer[t_name][3][:, m_i].mean()), 1)
            row[f"to_{t_name}_3hop_pos"] = int((transfer[t_name][3][:, m_i] > 0).sum())
        mbon_rows.append(row)

    # 3. Named MBON & CN-33 / LHN relay breakdown
    named_summary = {}
    for tag in NAMED_MBONS:
        rows = [r for r in mbon_rows if tag in r["tags"]]
        if rows:
            named_summary[tag] = rows

    # CN-33 -> descending 1-hop and 2-hop
    cn33_summary = []
    for gi in env["cn33_ids"]:
        sk = base.skids[gi]
        item = dict(
            skid=sk,
            name=ctx.names[gi],
            side="left" if gi in left_set else "right",
            sign_origin=str(origin[gi]),
            signs_0_5=[int(nets[s].signs[gi]) for s in range(6)],
            inputs_from_mbons={
                ctx.names[mbon_idx[mi]]: int(contacts[mbon_idx[mi], gi])
                for mi in range(len(mbon_idx))
                if contacts[mbon_idx[mi], gi] > 0
            },
        )
        for t_name, t_idx in targets.items():
            c1 = int(contacts[gi, t_idx].sum())
            c2 = int((contacts[gi] @ contacts[:, t_idx]).sum())
            w1 = [float(nets[s].weights[gi, t_idx].sum()) for s in range(6)]
            w2 = [float((nets[s].weights[gi] @ nets[s].weights[:, t_idx]).sum()) for s in range(6)]
            item[t_name] = dict(
                c1=c1, c2=c2,
                w1_mean=round(float(np.mean(w1)), 2),
                w2_mean=round(float(np.mean(w2)), 2),
                w2_pos=int(sum(x > 0 for x in w2)),
            )
        cn33_summary.append(item)

    # 4. Top intermediate relays between MBONs and {PDM-DN, steer_L, steer_R, dVNC_fwd, MDN}
    top_relays = {}
    for t_name, t_idx in targets.items():
        # Average absolute 2-hop product across seeds 0..5 per relay neuron
        relay_abs = np.zeros(len(base.skids))
        relay_signed = np.zeros((6, len(base.skids)))
        for s in range(6):
            W = nets[s].weights
            in_mbon = np.asarray(W[mbon_idx].sum(axis=0)).ravel()
            out_tgt = np.asarray(W[:, t_idx].sum(axis=1)).ravel()
            relay_signed[s] = in_mbon * out_tgt
            relay_abs += np.abs(W[mbon_idx]).sum(axis=0).A1 * np.abs(W[:, t_idx]).sum(axis=1).A1 / 6.0
        relay_abs[mbon_idx] = 0.0
        relay_abs[t_idx] = 0.0
        top_idx = np.argsort(-relay_abs)[:12]
        items = []
        for r_i in top_idx:
            if relay_abs[r_i] <= 0:
                continue
            vals = relay_signed[:, r_i]
            items.append(dict(
                idx=int(r_i),
                skid=base.skids[r_i],
                name=ctx.names[r_i],
                cls=env["neuron_cls"][r_i],
                side="left" if r_i in left_set else ("right" if r_i in right_set else "other"),
                sign_origin=str(origin[r_i]),
                signs_0_5=[int(nets[s].signs[r_i]) for s in range(6)],
                abs_mbon_to_tgt_mv2=round(float(relay_abs[r_i]), 2),
                signed_mean_mv2=round(float(vals.mean()), 2),
                signed_seeds=np.round(vals, 1).tolist(),
                contacts_from_mbons=int(contacts[mbon_idx, r_i].sum()),
                contacts_to_target=int(contacts[r_i, t_idx].sum()),
            ))
        top_relays[t_name] = items

    # 5. Lateralization of ORN -> steering DNs (left vs right) and MBON -> steering DNs
    orn_lateral = {}
    for label, sl, sr in (
        ("odorA", orn_sets["odorA_left"], orn_sets["odorA_right"]),
        ("odorB", orn_sets["odorB_left"], orn_sets["odorB_right"]),
        ("all_ORN", np.array([i for i in ctx.state["orn_all"] if i in left_set]),
         np.array([i for i in ctx.state["orn_all"] if i in right_set])),
    ):
        per_hop = {}
        for h in (1, 2, 3, 4):
            diffs = []
            ipsi_vals = []
            contra_vals = []
            for s in range(6):
                W = nets[s].weights
                v = np.zeros(W.shape[0])
                v[sl] = 1.0 / len(sl)
                v[sr] = -1.0 / len(sr)
                cur = v.copy()
                for _ in range(h):
                    cur = W.T @ cur
                dl = float(cur[steer["left"]].mean())
                dr = float(cur[steer["right"]].mean())
                diffs.append(dl - dr)
                # Also unilateral left ORN -> steer_L vs steer_R
                vl = np.zeros(W.shape[0])
                vl[sl] = 1.0 / len(sl)
                cl = vl.copy()
                for _ in range(h):
                    cl = W.T @ cl
                ipsi_vals.append(float(cl[steer["left"]].mean()))
                contra_vals.append(float(cl[steer["right"]].mean()))
            per_hop[f"{h}_hop"] = dict(
                L_minus_R_mean=round(float(np.mean(diffs)), 3),
                L_minus_R_pos=int(sum(x > 0 for x in diffs)),
                L_minus_R_seeds=np.round(diffs, 2).tolist(),
                left_orn_to_ipsi_mean=round(float(np.mean(ipsi_vals)), 3),
                left_orn_to_contra_mean=round(float(np.mean(contra_vals)), 3),
            )
        orn_lateral[label] = per_hop

    # Bilateral ORN -> PDM-DN / dVNC_fwd / MDN (1..4 hops)
    orn_bilateral = {}
    for label, idx in (("odorA", st["odor_a"]), ("odorB", st["odor_b"]), ("all_ORN", ctx.state["orn_all"])):
        per_hop = {}
        for h in (1, 2, 3, 4):
            res = {}
            for t_name in ("PDM-DN", "dVNC_fwd", "MDN"):
                t_idx = targets[t_name]
                vals = []
                for s in range(6):
                    W = nets[s].weights
                    v = np.zeros(W.shape[0])
                    v[idx] = 1.0 / len(idx)
                    cur = v
                    for _ in range(h):
                        cur = W.T @ cur
                    vals.append(float(cur[t_idx].mean()))
                res[t_name] = dict(mean=round(float(np.mean(vals)), 2), pos=int(sum(x > 0 for x in vals)), seeds=np.round(vals, 1).tolist())
            per_hop[f"{h}_hop"] = res
        orn_bilateral[label] = per_hop

    return dict(
        orn_pn_kc=orn_pn_kc,
        kc_overlap=kc_overlap,
        mbon_count=len(mbon_idx),
        mbon_rows=mbon_rows,
        named_mbons={k: [r["name"] for r in v] for k, v in named_summary.items()},
        cn33_summary=cn33_summary,
        top_relays=top_relays,
        orn_lateral_to_steering=orn_lateral,
        orn_bilateral_to_descending=orn_bilateral,
        _transfer_matrices=dict(all=transfer, data=transfer_data, datafit=transfer_datafit),
    )


def audit_part_b_step98_and_archives(env: dict) -> dict:
    """Quantify Step 98 parameter bottlenecks and archived valence10/motion/dynamic signals."""
    ref = env["ref"]
    p = ref["parameters"]
    cast_cfg = p["cast_overrides"]["cast_generator"]

    # Read binary/text body & cast parameters from seed0
    cast_lines = (RESEARCH98 / "seed0/cast").read_text().splitlines()
    body_params_tokens = (RESEARCH98 / "seed0/body.params").read_text().split()
    head_half_width_m = float(body_params_tokens[21]) / 1000.0
    # Check cast.steer LIF threshold/tau
    steer_lines = (RESEARCH98 / "seed0/cast.steer").read_text().splitlines()
    steer_cfg = {l.split()[1]: l.split()[2] for l in steer_lines if l.startswith("config ")}

    # Quantitative Step 98 bottleneck formulas
    pdm_tonic = float(p["pdm_tonic_fraction"])
    pdm_tau = float(p["pdm_tonic_tau_s"])
    gate_tau = 0.5
    transducer_hz = float(p["transducer_hz"])
    inh_scale = float(p["transducer_kw"]["inhibition_scale"])
    grad_5000 = 5000.0
    # Drive at which 0.1 ms Poisson prob hits 1.0:
    drive_sat = 1.0 / (transducer_hz * 1e-4)
    # Spatial y at which 0.5 +/- 5000*y clips [0, 1]:
    y_clip_um = 0.5 / grad_5000 * 1e6

    step98_mechanics = dict(
        steering_current_a=float(p["steering_current_a"]),
        cast_steering_input_current_a=float(cast_cfg["steering_input_current_a"]),
        steering_crossed_inhibition_a=float(p["steering_crossed_inhibition_a"]),
        steering_relay_consequence=(
            "brain_steering_current_a=0.0 and cast.steering_input_current_a=0.0 => "
            "lv dVNC to T3+A1 spikes deliver 0.0 A excitation to field_sensory:{left,right} and 0.0 A to cast:{left,right}. "
            "Only steering_crossed_inhibition_a=4e-10 A onto the opposite relay remains, which cannot initiate turns "
            "and only acts if the opposite cast neuron simultaneously fires (4e-9 A)."
        ),
        pdm_tonic_fraction=pdm_tonic,
        pdm_tonic_tau_s=pdm_tau,
        cast_gate_tau_s=gate_tau,
        pdm_steady_state_multiplier=round(1.0 - pdm_tonic, 3),
        pdm_tonic_consequence=(
            f"Steady-state cast gate drive = gate_current_a * R_PDM * gate_tau_s * (1 - {pdm_tonic}) = "
            f"{1.0 - pdm_tonic:+.2f} * resting gate trace (strongly hyperpolarizing). "
            "Requires >2x transient surge over 2.0 s tonic trace just to reach 0 net drive."
        ),
        transducer_hz=transducer_hz,
        transducer_inhibition_scale=inh_scale,
        single_step_poisson_saturation_drive=round(drive_sat, 4),
        gradient_5000_clip_y_um=round(y_clip_um, 2),
        head_half_width_um=round(head_half_width_m * 1e6, 2),
        head_lr_delta_c_at_5000_per_m=round(2.0 * head_half_width_m * grad_5000, 4),
    )

    if TURN_TOUCH_SUMMARY.exists():
        tt = json.loads(TURN_TOUCH_SUMMARY.read_text())
        chemo = tt["archived_turn_transfer"]["chemo_l1_summary"]
        step98_mechanics["chemotaxis_step39"] = dict(
            h1_seeds0_3=chemo["seeds_0_3_h1_ni_1s"],
            l1_seeds0_3=f"{chemo['seeds_0_3_l1_lt45']}/{chemo['seeds_0_3_l1_total']}",
            bearing_180_seeds0_3=chemo["by_bearing"]["180"]["seeds_0_3"],
            bearing_180_seeds0_5={
                k: v for k, v in chemo["by_bearing"]["180"]["seeds_0_5"].items() if k != "trials"
            },
        )

    # 2. Learned KC -> MBON weights in valence10/{0..5}.npz and gap-{0..5}.npz
    st = env["st"]
    app_loc, av_loc = st["app_local"], st["av_local"]
    other_loc = np.array([i for i in range(len(st["mbon"])) if i not in set(app_loc) and i not in set(av_loc)])
    weight_summary = {}
    sq_values = []
    gap_sq_values = []
    for kind, prefix in (("paired", ""), ("gap", "gap-")):
        per_seed = []
        tot_dw = np.zeros((6, 5))
        app_dw = np.zeros((6, 5))
        av_dw = np.zeros((6, 5))
        oth_dw = np.zeros((6, 5))
        for s in range(6):
            with np.load(VALENCE10 / f"{s}.npz") as z0:
                w0 = z0["initial"]
            with np.load(VALENCE10 / f"{prefix}{s}.npz") as z:
                w = z["weights"]  # (2, 5, 222, 48)
                vals = z["values"]  # (2, 5, 3, 5)
                if kind == "paired":
                    sq_values.append(vals)
                else:
                    gap_sq_values.append(vals)
                dw = (w0[None, None] - w).mean(0)  # (5, 222, 48)
                tot_dw[s] = dw.sum((1, 2))
                app_dw[s] = dw[:, :, app_loc].sum((1, 2))
                av_dw[s] = dw[:, :, av_loc].sum((1, 2))
                oth_dw[s] = dw[:, :, other_loc].sum((1, 2))
                per_seed.append(dict(
                    seed=s,
                    total_dw_by_arm=np.round(tot_dw[s], 2).tolist(),
                    app_dw_by_arm=np.round(app_dw[s], 2).tolist(),
                    av_dw_by_arm=np.round(av_dw[s], 2).tolist(),
                    other_dw_by_arm=np.round(oth_dw[s], 2).tolist(),
                ))
        arms = ("omit", "sugarA", "sugarB", "punishA", "punishB")
        weight_summary[kind] = dict(
            arms=list(arms),
            mean_total_dw={a: round(float(tot_dw[:, i].mean()), 2) for i, a in enumerate(arms)},
            mean_app_dw={a: round(float(app_dw[:, i].mean()), 2) for i, a in enumerate(arms)},
            mean_av_dw={a: round(float(av_dw[:, i].mean()), 2) for i, a in enumerate(arms)},
            mean_other_dw={a: round(float(oth_dw[:, i].mean()), 2) for i, a in enumerate(arms)},
            per_seed=per_seed,
        )

    # 3. 4-contrast scores in square 150 Hz open-loop (valence10/{0..5}.npz)
    def score_square150(y_arr):
        # y_arr: (6, 2, 5, 3, 5)
        v = (y_arr[:, :, :, :2] - y_arr[:, :, :, 2:]).mean(1)  # (6, 5, 2, 5)
        paired = v[:, 1:].reshape(6, 2, 2, 2, 5)
        d = (paired[:, :, 0] - paired[:, :, 1]) * np.array([[1, -1], [-1, 1]])[..., None]
        # d shape: (6, 2[rew/pun], 2[A/B], 5[names])
        out = {}
        sq_names = ("valence", "forward", "PDM-DN", "left", "right")
        for i, name in enumerate(sq_names):
            a = d[..., i]
            out[name] = dict(
                means_rewA_rewB_punA_punB=np.round(a.mean(0).ravel(), 3).tolist(),
                pos_seeds=(a > 0).sum(0).ravel().tolist(),
                joint_pos=int((a > 0).all((1, 2)).sum()),
                joint_neg=int((a < 0).all((1, 2)).sum()),
                seed_values=np.round(a.reshape(6, 4), 3).tolist(),
            )
        # Also L - R
        lr = d[..., 3] - d[..., 4]
        out["left_minus_right"] = dict(
            means_rewA_rewB_punA_punB=np.round(lr.mean(0).ravel(), 3).tolist(),
            pos_seeds=(lr > 0).sum(0).ravel().tolist(),
            joint_pos=int((lr > 0).all((1, 2)).sum()),
            joint_neg=int((lr < 0).all((1, 2)).sum()),
        )
        return out

    square150_scores = dict(
        paired=score_square150(np.stack(sq_values)),
        gap=score_square150(np.stack(gap_sq_values)),
    )

    # 4. 4-contrast signals in 20 s dynamic.npz (own-path and donor-path) & dynamic_gap_own.npz
    dyn_names = ("value", "PDM", "forward", "MDN", "left", "right", "castL", "castR")
    dyn_scores = {}
    for label, fname in (("paired", "dynamic.npz"), ("gap_own", "dynamic_gap_own.npz")):
        with np.load(VALENCE10 / fname) as z:
            p_arr = z["panel"]  # (6, 2, 5, 2, 7, 8)
        own = np.empty((2, 6, 2, 2, 2, 2, 8))
        for m, s, i, b, a, j in np.ndindex(2, 6, 2, 2, 2, 2):
            own[m, s, i, b, a, j] = p_arr[s, i, 1 + 2 * m + b, a, 5 + j]
        res = {}
        for k, name in enumerate(dyn_names):
            c = contrast(own[..., k])
            sm = gap_summary(c)
            res[name] = dict(
                means=np.round(sm["mean"], 3).tolist(),
                positive=sm["positive"],
                joint_pos=sm["joint"],
                joint_neg=gap_summary(-c)["joint"],
                seed=np.round(c.transpose(1, 0, 2).reshape(6, 4), 2).tolist(),
            )
        c_lr = contrast(own[..., 4] - own[..., 5])
        sm_lr = gap_summary(c_lr)
        res["left_minus_right"] = dict(
            means=np.round(sm_lr["mean"], 3).tolist(),
            positive=sm_lr["positive"],
            joint_pos=sm_lr["joint"],
            joint_neg=gap_summary(-c_lr)["joint"],
        )
        dyn_scores[label] = res

    # 5. Physical motion 4-contrast & neural-vs-physical correlations
    comp = json.loads((VALENCE10 / "motion_gap/comparison.json").read_text())
    phys_center_paired = np.array(comp["center"]["paired"]["seed"])  # (2, 6, 2)
    phys_center_gap = np.array(comp["center"]["gap"]["seed"])
    phys_center_adj = np.array(comp["center"]["adjusted"]["seed"])

    # Compute correlation between neural 4-contrasts (square150 & own-path) and physical center Y across (2*6*2=24) cells
    sq_paired_d = np.stack(sq_values)
    v_sq = (sq_paired_d[:, :, :, :2] - sq_paired_d[:, :, :, 2:]).mean(1)[:, 1:].reshape(6, 2, 2, 2, 5)
    d_sq = (v_sq[:, :, 0] - v_sq[:, :, 1]) * np.array([[1, -1], [-1, 1]])[..., None]  # (6, 2, 2, 5)
    d_sq_m = np.transpose(d_sq, (1, 0, 2, 3))  # (2, 6, 2, 5)

    corrs = {}
    for i, name in enumerate(("valence", "forward", "PDM-DN", "left", "right")):
        x = d_sq_m[..., i].ravel()
        y = phys_center_paired.ravel()
        corrs[f"square150_{name}_vs_phys_center"] = round(float(np.corrcoef(x, y)[0, 1]), 3)
    for name in ("value", "PDM", "forward", "left", "right"):
        k = dyn_names.index(name)
        with np.load(VALENCE10 / "dynamic.npz") as z:
            p_arr = z["panel"]
        own = np.empty((2, 6, 2, 2, 2, 2))
        for m, s, i2, b, a, j in np.ndindex(2, 6, 2, 2, 2, 2):
            own[m, s, i2, b, a, j] = p_arr[s, i2, 1 + 2 * m + b, a, 5 + j, k]
        c = contrast(own).ravel()
        corrs[f"own20s_{name}_vs_phys_center"] = round(float(np.corrcoef(c, phys_center_paired.ravel())[0, 1]), 3)

    return dict(
        step98_mechanics=step98_mechanics,
        learned_weights=weight_summary,
        square150_4contrast=square150_scores,
        dynamic20s_own_4contrast=dyn_scores,
        physical_center_summary=dict(
            paired_joint=comp["center"]["paired"]["joint"],
            paired_positive=comp["center"]["paired"]["positive"],
            paired_means=np.round(comp["center"]["paired"]["mean"], 3).tolist(),
            gap_joint=comp["center"]["gap"]["joint"],
            gap_means=np.round(comp["center"]["gap"]["mean"], 3).tolist(),
            adjusted_joint=comp["center"]["adjusted"]["joint"],
            adjusted_means=np.round(comp["center"]["adjusted"]["mean"], 3).tolist(),
        ),
        neural_vs_physical_correlations_r=corrs,
    )


def audit_part_c_unblocked_pathways(env: dict, part_a: dict) -> dict:
    """Evaluate which exact pathways & sign assumptions transmit learned MBON valence
    to PDM-DN (klinokinesis) and lv dVNC to T3+A1 (klinotaxis) when unblocked."""
    ctx, st, steer = env["ctx"], env["st"], env["steer"]
    base, nets, origin = env["base"], env["nets"], env["origin"]
    left_set, right_set = env["left_set"], env["right_set"]
    kc_idx, mbon_idx = st["kc"], st["mbon"]
    transfer = part_a["_transfer_matrices"]

    # Pre-compute Odor A and Odor B 2-hop KC drive (normalized per odor) as proxy for KC activation pattern
    w0 = nets[0].weights
    pn_idx = np.array(env["pn_ids"], dtype=np.int64)
    kc_pat = {}
    for odor, o_idx in (("A", st["odor_a"]), ("B", st["odor_b"])):
        pn_drive = w0[o_idx].sum(axis=0).A1
        pn_only = np.zeros_like(pn_drive)
        pn_only[pn_idx] = pn_drive[pn_idx]
        kc_drive = np.maximum(0.0, (w0.T @ pn_only)[kc_idx])
        kc_pat[odor] = kc_drive / max(1e-9, kc_drive.sum())

    # Left-Right lateralized KC pattern: (ORN_L - ORN_R) -> PN -> KC
    kc_lr_pat = {}
    for odor, o_idx in (("A", st["odor_a"]), ("B", st["odor_b"])):
        ol = np.array([i for i in o_idx if i in left_set], dtype=np.int64)
        or_ = np.array([i for i in o_idx if i in right_set], dtype=np.int64)
        v = np.zeros(w0.shape[0])
        v[ol] = 1.0 / len(ol)
        v[or_] = -1.0 / len(or_)
        pn_drive = w0.T @ v
        pn_only = np.zeros_like(pn_drive)
        pn_only[pn_idx] = pn_drive[pn_idx]
        kc_lr_pat[odor] = (w0.T @ pn_only)[kc_idx]

    # Load actual learned weight deltas from valence10/{0..5}.npz
    # For each seed s, arm contrast:
    #   reward_A: dW = W(sugarB) - W(sugarA)  [so positive d_mbon = higher MBON activity for A in sugarA than sugarB? Wait:
    #     remember W_trained = W_initial - depression. In sugarA, Odor A->avMBON is depressed, so for Odor A:
    #     d_mbon(sugarA - sugarB) = (W_sugarA - W_sugarB)^T * kc_pat[A] < 0 on depressed MBONs!]
    # Let's compute exact d_mbon = (W_arm_for - W_arm_against)^T @ kc_pat[odor] for each contrast!
    d_mbon = np.zeros((2, 6, 2, len(mbon_idx)))  # (rew/pun, seed, A/B, 48 MBONs)
    d_mbon_lr = np.zeros((2, 6, 2, len(mbon_idx)))  # lateralized (ORN_L - ORN_R) modulation change
    for s in range(6):
        with np.load(VALENCE10 / f"{s}.npz") as z:
            w = z["weights"].mean(0)  # (5, 222, 48): omit, sugarA, sugarB, punishA, punishB
        # Reward: sugarA vs sugarB; Punish: punishA vs punishB
        # For reward (m=0): odor a=0 (A) uses (sugarA - sugarB) on kc_pat['A']; odor a=1 (B) uses (sugarB - sugarA) on kc_pat['B']
        # For punish (m=1): odor a=0 (A) uses (punishA - punishB) on kc_pat['A']; odor a=1 (B) uses (punishB - punishA) on kc_pat['B']
        # Note: in reward, depressed MBONs have d_mbon < 0; in punish, depressed MBONs have d_mbon < 0.
        for m in (0, 1):
            wA, wB = w[1 + 2 * m], w[2 + 2 * m]
            d_mbon[m, s, 0] = (wA - wB).T @ kc_pat["A"]
            d_mbon[m, s, 1] = (wB - wA).T @ kc_pat["B"]
            d_mbon_lr[m, s, 0] = (wA - wB).T @ kc_lr_pat["A"]
            d_mbon_lr[m, s, 1] = (wB - wA).T @ kc_lr_pat["B"]

    # Project d_mbon through 1-hop, 2-hop, 3-hop MBON -> Target transfer matrices!
    # Also compute steer_L - steer_R using lateralized d_mbon_lr!
    # Recall expected signs for approach (reward) vs avoidance (punish):
    # - In reward (m=0): higher concentration of rewarded odor should LOWER PDM-DN (less turning/stop)
    #   and EXCITE forward / IPSILATERAL steering (L-R > 0 when ORN_L > ORN_R).
    # - In punish (m=1): higher concentration of punished odor should RAISE PDM-DN (more turning/stop)
    #   and INHIBIT forward / IPSILATERAL steering (L-R < 0 when ORN_L > ORN_R).
    proj_results = {}
    for scope in ("all", "data", "datafit"):
        sc_res = {}
        for t_name in ("PDM-DN", "dVNC_fwd", "MDN", "steer_L", "steer_R"):
            hop_res = {}
            for hop in (1, 2, 3):
                T = transfer[scope][t_name][hop]  # (6, 48)
                # (2, 6, 2)
                eff = np.einsum("msak,sk->msa", d_mbon, T)
                # Expected approach sign: reward negative for PDM (-1), positive for fwd (+1); punish opposite.
                # Report raw signed values (without flipping punish) AND 4-contrast consistency
                rew_a, rew_b = eff[0, :, 0], eff[0, :, 1]
                pun_a, pun_b = eff[1, :, 0], eff[1, :, 1]
                hop_res[f"{hop}_hop"] = dict(
                    rewA_mean=round(float(rew_a.mean()), 3),
                    rewB_mean=round(float(rew_b.mean()), 3),
                    punA_mean=round(float(pun_a.mean()), 3),
                    punB_mean=round(float(pun_b.mean()), 3),
                    rewA_pos=int((rew_a > 0).sum()),
                    rewB_pos=int((rew_b > 0).sum()),
                    punA_pos=int((pun_a > 0).sum()),
                    punB_pos=int((pun_b > 0).sum()),
                    # Approach-aligned joint (PDM: rew<0 & pun>0; fwd: rew>0 & pun<0)
                    klinokinesis_joint_pdm=int(((rew_a < 0) & (rew_b < 0) & (pun_a > 0) & (pun_b > 0)).sum()),
                    fwd_joint_approach=int(((rew_a > 0) & (rew_b > 0) & (pun_a < 0) & (pun_b < 0)).sum()),
                )
            sc_res[t_name] = hop_res

        # Lateralized klinotaxis: d_mbon_lr projected to (steer_L - steer_R)
        klino_res = {}
        for hop in (1, 2, 3):
            T_lr = transfer[scope]["steer_L"][hop] - transfer[scope]["steer_R"][hop]  # (6, 48)
            eff_lr = np.einsum("msak,sk->msa", d_mbon_lr, T_lr)
            rew_a, rew_b = eff_lr[0, :, 0], eff_lr[0, :, 1]
            pun_a, pun_b = eff_lr[1, :, 0], eff_lr[1, :, 1]
            klino_res[f"{hop}_hop"] = dict(
                rewA_mean=round(float(rew_a.mean()), 3),
                rewB_mean=round(float(rew_b.mean()), 3),
                punA_mean=round(float(pun_a.mean()), 3),
                punB_mean=round(float(pun_b.mean()), 3),
                rewA_pos=int((rew_a > 0).sum()),
                rewB_pos=int((rew_b > 0).sum()),
                punA_pos=int((pun_a > 0).sum()),
                punB_pos=int((pun_b > 0).sum()),
                joint_ipsi_attract=int(((rew_a > 0) & (rew_b > 0) & (pun_a < 0) & (pun_b < 0)).sum()),
                joint_contra_attract=int(((rew_a < 0) & (rew_b < 0) & (pun_a > 0) & (pun_b > 0)).sum()),
            )
        sc_res["steer_L_minus_R_from_ORN_LR"] = klino_res
        proj_results[scope] = sc_res

    # Also evaluate group-level (app, av, other) contributions to PDM-DN and steer_L/R
    group_contrib = {}
    for g_name, loc in (("app_16", st["app_local"]), ("av_12", st["av_local"]), ("other_20", np.array([i for i in range(48) if i not in set(st["app_local"]) and i not in set(st["av_local"])]))):
        g_out = {}
        for t_name in ("PDM-DN", "dVNC_fwd", "MDN", "steer_L", "steer_R"):
            g_out[t_name] = {}
            for hop in (1, 2, 3):
                vals = transfer["all"][t_name][hop][:, loc].mean(1)
                g_out[t_name][f"{hop}_hop"] = dict(
                    mean=round(float(vals.mean()), 3),
                    pos=int((vals > 0).sum()),
                    seeds=np.round(vals, 2).tolist(),
                )
        group_contrib[g_name] = g_out

    # Sign-provenance summary of MBONs & relays on plastic paths
    plastic_cols = np.flatnonzero((np.abs(w0[kc_idx][:, mbon_idx]).sum(axis=0).A1 > 0) & (base.contacts[st["dan"]][:, mbon_idx].sum(axis=0).A1 > 0))
    mbon_prov = Counter(str(origin[mbon_idx[i]]) for i in plastic_cols)

    return dict(
        plastic_mbon_sign_provenance=dict(mbon_prov),
        group_to_descending_transfer=group_contrib,
        learned_contrast_linearized_projection=proj_results,
    )


def build_report() -> dict:
    env = _load_connectome_and_context()
    part_a = audit_part_a_paths(env)
    part_b = audit_part_b_step98_and_archives(env)
    part_c = audit_part_c_unblocked_pathways(env, part_a)
    # Strip internal transfer matrices before JSON serialization
    part_a_clean = {k: v for k, v in part_a.items() if k != "_transfer_matrices"}
    return dict(
        fit_sha256=research_baseline.baseline()["fit_sha256"],
        part_a_connectome_paths=part_a_clean,
        part_b_step98_bottleneck_and_archives=part_b,
        part_c_unblocked_readout_pathways=part_c,
    )


def print_summary(rep: dict) -> None:
    a = rep["part_a_connectome_paths"]
    b = rep["part_b_step98_bottleneck_and_archives"]
    c = rep["part_c_unblocked_readout_pathways"]

    print("=== PART A: L1EM Connectome Causal Signal Paths ===")
    print("ORN -> PN -> KC 2-hop drive:", json.dumps(a["orn_pn_kc"], indent=2))
    print("KC overlap:", a["kc_overlap"])

    print("\n--- Named MBONs -> Descending Targets (mean mV^2 across seeds 0..5) ---")
    for row in a["mbon_rows"]:
        if row["tags"] or row["pPAM_mod"] > 0.1 or row["DL1_mod"] > 0.2:
            print(
                f"  {row['name']:15s} {str(row['tags']):14s} | {row['valence_class']:5s} | {row['sign_origin']:6s} | "
                f"pPAM={row['pPAM_mod']:.2f} DL1={row['DL1_mod']:.2f} | "
                f"2hop: PDM={row['to_PDM-DN_2hop_mean']:+6.1f}({row['to_PDM-DN_2hop_pos']}/6) "
                f"stL={row['to_steer_L_2hop_mean']:+6.1f} stR={row['to_steer_R_2hop_mean']:+6.1f} "
                f"fwd={row['to_dVNC_fwd_2hop_mean']:+5.2f} | "
                f"3hop: PDM={row['to_PDM-DN_3hop_mean']:+8.1f}({row['to_PDM-DN_3hop_pos']}/6)"
            )

    print("\n--- ORN (L-R) -> (steer_L - steer_R) Lateralization ---")
    for odor, hops in a["orn_lateral_to_steering"].items():
        print(f"  {odor}: " + " | ".join(f"{h}: {d['L_minus_R_mean']:+.2f} ({d['L_minus_R_pos']}/6)" for h, d in hops.items()))

    print("\n=== PART B: Step 98 Bottlenecks & Archived 4-Contrast Signals ===")
    m = b["step98_mechanics"]
    print(f"  steering_current_a={m['steering_current_a']}, cast.steering_input={m['cast_steering_input_current_a']}, crossed_inh={m['steering_crossed_inhibition_a']}")
    print(f"  pdm_tonic_fraction={m['pdm_tonic_fraction']} => steady-state multiplier={m['pdm_steady_state_multiplier']}")
    print(f"  transducer_hz={m['transducer_hz']}, inh_scale={m['transducer_inhibition_scale']}, clip_y=+-{m['gradient_5000_clip_y_um']} um, sat_drive={m['single_step_poisson_saturation_drive']}")
    print("  Open-loop 150 Hz square 4-contrast (valence10/{0..5}.npz):")
    for k, v in b["square150_4contrast"]["paired"].items():
        print(f"    {k:18s}: joint+={v['joint_pos']}/6 pos={v['pos_seeds']} means={v['means_rewA_rewB_punA_punB']}")
    print("  Closed-loop 20 s own-path 4-contrast (valence10/dynamic.npz):")
    for k, v in b["dynamic20s_own_4contrast"]["paired"].items():
        print(f"    {k:18s}: joint+={v['joint_pos']}/6 joint-={v['joint_neg']}/6 pos={v['positive']} means={v['means']}")
    print("  Physical 20 s center Y (motion/):", b["physical_center_summary"])
    print("  Neural-vs-Physical r:", b["neural_vs_physical_correlations_r"])

    print("\n=== PART C: Unblocked Klinokinesis (PDM-DN) & Klinotaxis (steer L-R) Projections ===")
    print("  Plastic MBON sign provenance:", c["plastic_mbon_sign_provenance"])
    for scope in ("all", "data", "datafit"):
        print(f"\n  [Sign Scope: {scope}]")
        for tgt in ("PDM-DN", "dVNC_fwd", "steer_L_minus_R_from_ORN_LR"):
            for h in ("1_hop", "2_hop", "3_hop"):
                d = c["learned_contrast_linearized_projection"][scope][tgt][h]
                print(f"    {tgt:28s} {h}: means=[{d['rewA_mean']:+.2f}, {d['rewB_mean']:+.2f}, {d['punA_mean']:+.2f}, {d['punB_mean']:+.2f}] pos=[{d['rewA_pos']},{d['rewB_pos']},{d['punA_pos']},{d['punB_pos']}]")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write full JSON report")
    args = parser.parse_args()
    rep = build_report()
    print_summary(rep)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(f"\nWrote full JSON report to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
