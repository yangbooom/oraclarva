#!/usr/bin/env python3
"""Build the L1 north-star scorecard from local run outputs.

One row per behaviour, with:
- the L1 reference: Greaney 2026 held-out animals (p10 / median / p90), or a
  qualitative published finding;
- the current model: the intact network of a shuffle-control run
  (tools/run_shuffle_control.py, default tag joint_v7_orn) plus the
  brain-body bridge, on held-out sign seeds 100-109;
- the block-shuffled connectomes from the same run (mean over shuffles);
- a pass / fail / not-built status.

Only aggregate numbers are written. They go to the git-ignored data/local/
by default.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "data" / "local" / "l1em_public_connectome" / "runs"
GREANEY = ROOT / "data" / "validation" / "greaney_2026_l1_kinematics_v0.json"
AXIAL = ROOT / "data" / "organism" / "l1_axial_locomotion_v1.json"


def load(path):
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def in_range(value, low, high):
    return "pass" if value is not None and low <= value <= high else "fail"


def shuffle_mean(values):
    values = [v for v in values if v is not None]
    return (round(float(np.mean(values)), 2), len(values)) if values else (None, 0)


# Natural-movement rows: published values with the larval stage checked
# (docs/L1_RUN_TURN_CHEMOTAXIS_V0.md). Pass bands were fixed before the
# held-out runs: point values +/- 15 percentage points (fractions) or +/- 25 %
# (counts, sizes), ranges widened by 25 %.
NATURAL = {
    "toward": (0.794, 0.644, 0.944, "79.4% of turns toward the local odor gradient (L1, Almeida-Carvalho 2017)"),
    "down": (0.816, 0.666, 0.966, "81.6% of turns start at down-gradient bearings (L3, Gomez-Marin 2011)"),
    "sweeps": (1.5, 1.125, 1.875, "mean about 1.5 head sweeps per turn (L1, Luo 2010)"),
    "rate": (3.5, 2.4, 4.75, "3.2-3.8 turns/min (L2, Lahiri 2011)"),
    "bent": (0.30, 0.225, 0.375, "body bent >= 30 deg in about 30% of frames (L1, Almeida-Carvalho 2017)"),
    "sweep_size": (55.0, 39.75, 71.25, "first head sweep 53-57 deg (L2, Lahiri 2011)"),
}


def chemo_turn_stats(report):
    turns = [t for r in report["runs"] for t in r["turns"]]
    if not turns:
        return {"toward": None, "down": None, "sweeps": None, "n_turns": 0}
    return {
        "toward": round(float(np.mean([t["bearing_improved"] for t in turns])), 3),
        "down": round(float(np.mean([abs(t["bearing_before_deg"]) > 90 for t in turns])), 3),
        "sweeps": round(float(np.mean([t["head_sweeps"] for t in turns])), 2),
        "n_turns": len(turns),
    }


def natural_rows(add, L, shuffles, specific):
    chemo, free = L("chemo_intact.json"), L("chemo_free_intact.json")
    if not chemo or not free:
        return
    stats = chemo_turn_stats(chemo)
    null_stats = [chemo_turn_stats(d) if d else None for d in (L(f"chemo_{k}.json") for k in shuffles)]
    f = free["summary"]["None"]
    null_free = [d["summary"]["None"] if d else None for d in (L(f"chemo_free_{k}.json") for k in shuffles)]

    def row(key, metric, unit, value, nulls, note):
        ref, lo, hi, text = NATURAL[key]
        ok = lambda v: v is not None and lo <= v <= hi  # noqa: E731
        add("Natural movement", metric, unit, {"text": f"{text}; pass {lo:g}-{hi:g}"}, value,
            "pass" if ok(value) else "fail", shuffle_mean(nulls), note, specific(ok(value), nulls, ok))

    note = f"Gradient runs, start bearing 0 and 180 deg, 60 s, {stats['n_turns']} turns."
    row("toward", "Turns that improve the bearing to the odor", "fraction", stats["toward"],
        [s["toward"] if s else None for s in null_stats], note)
    row("down", "Turns that start heading down the gradient", "fraction", stats["down"],
        [s["down"] if s else None for s in null_stats], note)
    row("sweeps", "Head sweeps per turn", "sweeps", stats["sweeps"],
        [s["sweeps"] if s else None for s in null_stats], note)
    note = "No odor, 60 s."
    row("rate", "Turn rate without odor", "per min", f["turns_per_min"],
        [d["turns_per_min"] if d else None for d in null_free], note)
    row("bent", "Frames with the body bent >= 30 deg (no odor)", "fraction", f["bent_over_30deg_frac_mean"],
        [d["bent_over_30deg_frac_mean"] if d else None for d in null_free], note)
    row("sweep_size", "Head-sweep size (no odor)", "deg", f["head_sweep_abs_peak_deg_median"],
        [d["head_sweep_abs_peak_deg_median"] if d else None for d in null_free], note)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=RUNS / "scorecard_v0.json")
    parser.add_argument("--control", default="joint_v7_orn", help="tag of a run_shuffle_control.py run")
    parser.add_argument("--shuffles", nargs="+", default=["1", "2", "3"])
    parser.add_argument("--base-control", default=None,
                        help="read files missing from --control here (a run that changes only the body or bridges)")
    parser.add_argument("--body", choices=("cast", "v1"), default="cast",
                        help="steering body of the odor rows: cast body (nav_castbody_*, m4_castbody_*) or v1")
    args = parser.parse_args(argv)
    ctl = RUNS / "control" / args.control
    base_ctl = RUNS / "control" / args.base_control if args.base_control else None

    def L(name):
        """Load a run file from the control run, else from --base-control."""
        out = load(ctl / name)
        return out if out is not None or base_ctl is None else load(base_ctl / name)

    ref = load(GREANEY)["held_out_validation_targets"]["cycle_metrics"]
    crawl = dict(L("crawl_intact.json")["summary"])
    reflex = L("crawl_intact_reflex.json")  # head_touch, forward_cut (older runs; newer ones have forward_cut in crawl_intact)
    if reflex:
        crawl.update({k: v for k, v in reflex["summary"].items() if k not in crawl})
    cycles = crawl["spontaneous"]
    cond = L("cond_intact.json")["summary"]
    fits = {n: L(f"fit_{n}.json") for n in ["intact", *args.shuffles]}
    probe_file = L("probe_intact.json")
    probe = probe_file["summary"]["PDM-DN"]
    probe_gain = probe_file.get("pdm_input_gain")
    tag = "_castbody" if args.body == "cast" else ""
    nav = L(f"nav{tag}_intact.json")["mirror_pairs"]
    delay = load(AXIAL)["parameters"]["intersegmental_delay_s"]

    # Learning parameters and the forward bridge current were reselected per
    # network on train seeds 0-3 by run_shuffle_control.py.
    null_crawl = [L(f"crawl_{k}.json") for k in args.shuffles]
    null_cond = [L(f"cond_{k}.json") for k in args.shuffles]
    null_probe = [d["summary"]["PDM-DN"]["seeds_increase_gt_1hz"] if d else None for d in (L(f"probe_{k}.json") for k in args.shuffles)]
    null_nav = [d["mirror_pairs"]["toward_odor_runs"] if d else None for d in (L(f"nav{tag}_{k}.json") for k in args.shuffles)]
    nc = lambda cond_, key: [d["summary"][cond_].get(key) for d in null_crawl if d and cond_ in d["summary"]]  # noqa: E731
    nl = lambda cond_: [d["summary"][cond_]["LI_mean"] for d in null_cond if d]  # noqa: E731

    def ipsilateral_seeds(fit):
        # Zimmerman 2026: KC odor responses are almost entirely ipsilateral.
        runs = fit["held_out_right_odor_new_seeds"]["runs"]
        return sum(r["kc_contra_fraction"] <= 0.2 * r["kc_ipsi_fraction"] for r in runs)

    def specific(intact_ok, values, ok):
        tested = [v for v in values if v is not None]
        if not tested:
            return "not tested"
        return "yes" if intact_ok and not any(ok(v) for v in tested) else "no"

    def rng_specific(value, key, null_values):
        ok = lambda v: in_range(v, ref[key]["p10"], ref[key]["p90"]) == "pass"  # noqa: E731
        return specific(ok(value), null_values, ok)

    rows = []

    def add(category, metric, unit, l1, model, status, shuffle=(None, 0), note="", specific="not tested"):
        rows.append(
            {
                "category": category,
                "metric": metric,
                "unit": unit,
                "l1_p10": l1.get("p10"),
                "l1_median": l1.get("median"),
                "l1_p90": l1.get("p90"),
                "l1_text": l1.get("text"),
                "model": model,
                "shuffle_mean": shuffle[0],
                "shuffle_n": shuffle[1],
                "status": status,
                "connectome_specific": specific,
                "note": note,
            }
        )

    g = lambda k: {a: round(ref[k][a], 2) for a in ("p10", "median", "p90")}  # noqa: E731
    speed = cycles["cycle_speed_um_s_median"]
    add("Crawling", "Crawl speed per cycle", "µm/s", g("crawl_speed_um_s"), speed,
        in_range(speed, ref["crawl_speed_um_s"]["p10"], ref["crawl_speed_um_s"]["p90"]),
        shuffle_mean(nc("spontaneous", "cycle_speed_um_s_median")),
        "GVLI inhibition gates extra brain A6 spikes. The clean-body ceiling is 26.8 µm/s.",
        rng_specific(speed, "crawl_speed_um_s", nc("spontaneous", "cycle_speed_um_s_median")))
    stride = cycles["cycle_stride_um_median"]
    add("Crawling", "Stride per cycle", "µm", g("stride_um"), stride,
        in_range(stride, ref["stride_um"]["p10"], ref["stride_um"]["p90"]),
        shuffle_mean(nc("spontaneous", "cycle_stride_um_median")), "A clean body wave gives 143.7 µm.",
        rng_specific(stride, "stride_um", nc("spontaneous", "cycle_stride_um_median")))
    period = crawl["spontaneous"]["wave_period_s_median"]
    add("Crawling", "Cycle period", "s", g("cycle_period_s"), period,
        in_range(period, ref["cycle_period_s"]["p10"], ref["cycle_period_s"]["p90"]),
        shuffle_mean(nc("spontaneous", "wave_period_s_median")),
        "Set by the body's proprioceptive recovery loop. Shortening it breaks the calibration.",
        rng_specific(period, "cycle_period_s", nc("spontaneous", "wave_period_s_median")))
    wave = round(1.0 / delay, 2)
    add("Crawling", "A1-A6 wave speed", "segments/s", g("a1_a6_wave_speed_segments_s"), wave,
        in_range(wave, ref["a1_a6_wave_speed_segments_s"]["p10"], ref["a1_a6_wave_speed_segments_s"]["p90"]),
        note="Set by the body model's intersegmental delay, not by the brain.")
    add("Crawling", "Resting brain starts forward crawling", "runs of 10",
        {"text": "L1 larvae crawl spontaneously"}, crawl["spontaneous"]["runs_net_forward"],
        "pass" if crawl["spontaneous"]["runs_net_forward"] >= 8 else "fail",
        shuffle_mean(nc("spontaneous", "runs_net_forward")),
        "Shuffles crawl too once their bridge current is reselected on train seeds.",
        specific(crawl["spontaneous"]["runs_net_forward"] >= 8, nc("spontaneous", "runs_net_forward"), lambda v: v >= 8))
    add("Crawling", "Cutting the brain's forward output stops crawling", "runs forward of 10",
        {"text": "control: no brain drive, no crawl"}, crawl["forward_cut"]["runs_net_forward"],
        "pass" if crawl["forward_cut"]["runs_net_forward"] == 0 else "fail")

    vnc = L("crawl_vnc_intact.json")
    brain_only = crawl.get("head_touch", {}).get("backup_after_touch")
    if vnc:
        # Head touch reaches MDN both through the brain and through the body's
        # reduced nerve-cord route (body-wall class III da -> MDN).
        touch = vnc["summary"]["head_touch"]
        null_vnc = [d["summary"]["head_touch"] if d else None for d in (L(f"crawl_vnc_{k}.json") for k in args.shuffles)]
        null_back = [d["backup_after_touch"] if d else None for d in null_vnc]
        add("Reflexes", "Head touch makes the larva back up", "runs of 10",
            {"text": "larvae back up on anterior touch"}, touch["backup_after_touch"],
            "pass" if touch["backup_after_touch"] >= 5 else "fail", shuffle_mean(null_back),
            "Brain plus the body's nerve-cord touch route (C3da, Omamiuda-Ishikawa 2020)"
            + (f"; brain route alone: {brain_only}/10. " if brain_only is not None else ". ") +
            "The route is in the body, so this tests the body, not the brain wiring.",
            specific(touch["backup_after_touch"] >= 5, null_back, lambda v: v >= 5))
        lesion = L("crawl_vnc_mdn_lesion_intact.json")
        if lesion:
            n = lesion["summary"]["head_touch"]["backup_after_touch"]
            add("Reflexes", "Without MDN, head touch does not cause backing up", "runs backing up of 10",
                {"text": "MDN is required (Carreira-Rosario 2018)"}, n, "pass" if n == 0 else "fail",
                note="The body's MDN node is silenced; brain and nerve-cord routes both converge on it.")
        resume = touch.get("forward_resumes_after_backup")
        if resume is not None:
            null_res = [d.get("forward_resumes_after_backup") if d else None for d in null_vnc]
            add("Reflexes", "Forward crawling resumes after backing up", "runs of 10",
                {"text": "larvae resume forward crawling"}, resume, "pass" if resume >= 5 else "fail",
                shuffle_mean(null_res),
                "A forward wave reaching A1 between 3 s and 15 s after the touch.",
                specific(resume >= 5, null_res, lambda v: v >= 5))
    else:
        add("Reflexes", "Head touch makes the larva back up", "runs of 10",
            {"text": "larvae back up on anterior touch"}, brain_only, "pass" if brain_only >= 5 else "fail",
            note="Brain route only. Touch->MDN is about 2-4 Hz against 15 Hz.")
    stop = crawl["pdm_activation"]["waves_to_A5_in_stop_window_mean"]
    add("Reflexes", "PDM-DN activation stops crawling (5 s window)", "waves per run",
        {"text": "deterministic stop (Tastekin 2018)"}, stop, "pass" if stop == 0 else "fail",
        shuffle_mean(nc("pdm_activation", "waves_to_A5_in_stop_window_mean")),
        f"Without activation: {crawl['spontaneous']['waves_to_A5_in_stop_window_mean']} waves per run. "
        "The SEZ-DN1 relay is in the body, so this tests the bridge, not the brain wiring.",
        specific(stop == 0, nc("pdm_activation", "waves_to_A5_in_stop_window_mean"), lambda v: v == 0))

    lat = ipsilateral_seeds(fits["intact"])
    lat_null = [ipsilateral_seeds(f) if f else None for f in (fits[k] for k in args.shuffles)]
    add("Odor", "Mushroom-body odor responses stay ipsilateral", "seeds of 10",
        {"text": "almost entirely ipsilateral (Zimmerman 2026)"}, lat, "pass" if lat >= 8 else "fail",
        shuffle_mean(lat_null), "KC contralateral fraction at most 0.2 x ipsilateral, held-out fit seeds.",
        specific(lat >= 8, lat_null, lambda v: v >= 8))
    add("Odor", "Odor decrease raises PDM-DN", "seeds of 10",
        {"text": "inferred from behaviour (Tastekin 2018)"}, probe["seeds_increase_gt_1hz"],
        "pass" if probe["seeds_increase_gt_1hz"] >= 5 else "fail", shuffle_mean(null_probe),
        (f"PDM-DN input gain {probe_gain} (fitted excitability, chosen on train seeds for a resting rate >= 2 Hz); "
         f"median OFF step {probe['step_response_control_corrected_median']} Hz, odor onset "
         f"{probe['onset_response_control_corrected_median']} Hz."
         if probe_gain and probe_gain != 1.0 else
         "ORNs rest at the measured rate (Hoare 2011), so an odor decrease gives a real OFF signal; "
         "the ORN -> PDM-DN path still does not turn it into a PDM-DN rise."
         if fits["intact"].get("orn_background_hz") else
         "Model ORNs fire only 0.36 Hz at rest, so there is no OFF signal."),
        specific(probe["seeds_increase_gt_1hz"] >= 5, null_probe, lambda v: v >= 5))
    add("Odor", "Turns toward an odor gradient", "runs of 10",
        {"text": "L1 larvae climb odor gradients"}, nav["toward_odor_runs"],
        "pass" if nav["toward_odor_runs"] >= 8 else "fail", shuffle_mean(null_nav),
        f"Mirror-pair test, Wilcoxon p = {nav['wilcoxon_p']}. Steering current reselected on train seeds for every network"
        + ("; cast body." if tag else "."),
        specific(nav["toward_odor_runs"] >= 8, null_nav, lambda v: v >= 8))
    casts = L("cast_intact.json")
    if casts:
        cs = casts["summary"]
        on = cs["pdm_activation"]
        null_cast = [d["summary"]["pdm_activation"]["runs_alternating_during"] if d else None
                     for d in (L(f"cast_{k}.json") for k in args.shuffles)]
        ok = on["runs_alternating_during"] >= 8
        lesion = cs.get("pdm_activation_cast_lesion", {})
        spont = cs.get("spontaneous", {})
        add("Odor", "PDM-DN activation makes the head cast left and right", "runs of 10",
            {"text": "stops and casts (Tastekin 2018); sweeps 53-57° (L2, Lahiri 2011)"},
            on["runs_alternating_during"], "pass" if ok else "fail", shuffle_mean(null_cast),
            f"Cast body; sweep peak median {on['sweep_peak_deg_during_median']}°, "
            f"{on['sweeps_per_min_during_median']} sweeps/min during activation vs "
            f"{spont.get('sweeps_per_min_during_median')} without; cast neurons silenced: "
            f"{lesion.get('runs_alternating_during')}/10. The generator is in the body, so this "
            "tests the body and the PDM-DN gate, not the brain wiring.",
            specific(ok, null_cast, lambda v: v >= 8))
    else:
        add("Odor", "Head casts", "", {"text": "cast after a stop (Tastekin 2018)"}, None, "not built")

    add("Learning", "Odor-sugar conditioning (paired LI)", "LI",
        {"text": "positive: larvae approach the paired odor"}, cond["paired"]["LI_mean"],
        "pass" if cond["paired"]["LI_mean"] > 0.3 else "fail", shuffle_mean(nl("paired")),
        f"{cond['paired']['LI_positive']}/10 seeds positive. Unpaired control {cond['unpaired']['LI_mean']}. "
        "Learning parameters were reselected on train seeds for every network.",
        specific(cond["paired"]["LI_mean"] > 0.3, nl("paired"), lambda v: v > 0.3))
    add("Learning", "Fictive punishment memory", "LI", {"text": "negative: avoidance"},
        cond["fictive_punishment"]["LI_mean"], "pass" if cond["fictive_punishment"]["LI_mean"] < -0.3 else "fail",
        shuffle_mean(nl("fictive_punishment")),
        "A shuffle that learns attraction to punishment has a memory without valence.",
        specific(cond["fictive_punishment"]["LI_mean"] < -0.3, nl("fictive_punishment"), lambda v: v < -0.3))
    m4 = L(f"m4{tag}_intact.json")
    m4_lesion = L("m4_castbody_lesion_intact.json") if tag else None
    if m4:
        m = m4["m4"]
        null_m4 = [d["m4"]["m4_positive_seeds"] if d else None for d in (L(f"m4{tag}_{k}.json") for k in args.shuffles)]
        ok = m["m4_positive_seeds"] >= 8
        add("Learning", "Learned preference changes navigation (M4)", "seeds of 10",
            {"text": "trained larvae approach the sugar-paired odor"}, m["m4_positive_seeds"],
            "pass" if ok else "fail", shuffle_mean(null_m4),
            f"Gradient of odor A after A+ vs B+ training; mean score {m['m4_score_um_mean']} µm, "
            f"Wilcoxon p = {m.get('wilcoxon_p')}."
            + (f" Cast neurons silenced: {m4_lesion['m4']['m4_positive_seeds']}/10, so the effect comes from the "
               "cast body's stronger lateral bending (gain set to cast-sweep size), not from casting; "
               "cast acceptance (Schleyer 2015) is not reproduced." if m4_lesion else ""),
            specific(ok, null_m4, lambda v: v >= 8))
    else:
        add("Learning", "Learned preference changes navigation (M4)", "", {"text": "the goal"}, None, "not built")

    natural_rows(add, L, args.shuffles, specific)
    nav_file = L(f"nav{tag}_intact.json")
    if nav_file and "uniform" in nav_file["summary"]:
        dur = nav_file["parameters"]["duration_s"]
        v = round(nav_file["summary"]["uniform"]["forward_um_mean"] / dur, 1)
        nulls = [round(d["summary"]["uniform"]["forward_um_mean"] / dur, 1) if d and "uniform" in d["summary"] else None
                 for d in (L(f"nav{tag}_{k}.json") for k in args.shuffles)]
        lo, hi = ref["crawl_speed_um_s"]["p10"], ref["crawl_speed_um_s"]["p90"]
        ok = lambda x: x is not None and lo <= x <= hi  # noqa: E731
        add("Natural movement", "Crawl speed of the steering body in odor", "µm/s", g("crawl_speed_um_s"), v,
            "pass" if ok(v) else "fail", shuffle_mean(nulls),
            "Uniform odor (field 0.5), 20 s, net forward displacement / time. Brain steering-DN activity "
            "drives the A1-A3 relays and adds propulsion; crossed inhibition halves it.",
            specific(ok(v), nulls, ok))

    report = {
        "model": f"intact network of shuffle-control run {args.control} + brain-body bridge {L('crawl_intact.json')['parameters']}, held-out seeds 100-109",
        "shuffles_run": [k for k, d in zip(args.shuffles, null_crawl) if d],
        "l1_reference": "Greaney 2026 held-out animals (p10/median/p90); qualitative rows cite the paper",
        "rows": rows,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for r in rows:
        print(f"{r['status']:9s} {r['connectome_specific']:10s} {r['metric']:52s} model={r['model']} shuffle={r['shuffle_mean']}({r['shuffle_n']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
