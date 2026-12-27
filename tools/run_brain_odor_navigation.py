#!/usr/bin/env python3
"""M3 v0: odor gradient -> L1EM ORNs -> fitted brain -> descending groups -> body.

Closed loop, every 1 ms:

    odor field sampled at the current left/right head surface
      -> Poisson rate of the left / right appetitive ORNs (rate = max_hz x F)
      -> fitted 3,066-neuron L1EM brain
      -> MDN -> descending:MDN; neurons descending to A8/A9 -> A27h:A6 (crawl start)
      -> left / right soma-side brain DNs that project to T3+A1
         -> the existing side-resolved steering relay -> A1-A3 premotor -> shared MNs
      -> fibers -> body/contact -> new head position

The body receives no heading, target or turn command. The only placement
choice is that a left-soma steering DN drives the left steering relay
(ipsilateral, fixed a priori; not fitted). Whether the larva turns toward or
away from the odor is therefore decided by the brain's lateralization.

Conditions per sign seed: +y gradient, -y gradient, uniform field. A null
(shuffled-connectome) fit can be given with --fit. Outputs go to data/local/.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import numpy as np  # noqa: E402

from oraclarva.brain_body import BrainContext, OrnTransducer  # noqa: E402
from oraclarva.steering import AxialSteeringLarva, PlanarLinearField, cast_body_config, load_axial_steering_config  # noqa: E402

LOCAL = ROOT / "data" / "local" / "l1em_public_connectome"
STEERING_ANNOTATION = "lv dVNC to T3+A1"
_C: dict = {}


def steering_groups(ctx: BrainContext) -> dict[str, np.ndarray]:
    fit = ctx.fit
    import tarfile  # noqa: PLC0415

    with tarfile.open(fit.SNAPSHOT) as archive:
        raw = json.load(archive.extractfile("annotations_for_skeletons.json"))
    base = ctx.state["base"]
    members = lambda a: set(base.ids(fit._members(raw, a)).tolist())  # noqa: E731
    excluded = set(ctx.groups["MDN"].tolist()) | set(ctx.groups["dVNC_to_A8_A9"].tolist())
    group = members(STEERING_ANNOTATION) - excluded
    return {
        "left": np.array(sorted(group & members("mw left")), dtype=np.int64),
        "right": np.array(sorted(group & members("mw right")), dtype=np.int64),
    }


def _setup(fit_path, bg_hz, bg_mv, pdm_input_gain=1.0):
    ctx = BrainContext.load(fit_path, bg_hz, bg_mv, {"PDM-DN": pdm_input_gain})
    _C["ctx"] = ctx
    _C["steer"] = steering_groups(ctx)


def make_larva(args, lesion_circuit_node_ids=()):
    """Steering body (v1 or cast body) with the brain bridges in ``args``.

    Returns (larva, bridge node ids). With ``sez_current_a`` > 0 the brain's
    PDM-DN spikes also drive the SEZ-DN1 relay, which inhibits posterior A27h
    and so stops new forward waves (Tastekin et al. 2018), as in
    ``run_brain_body_crawl.py``. ``cast_overrides`` updates the cast body.
    """
    overrides = args.get("cast_overrides")
    if overrides and "background_hz" in overrides.get("cast_generator", {}):
        overrides = {**overrides, "cast_generator": {**overrides["cast_generator"], "background_seed": int(args.get("seed", 0)) + 7}}
    config = cast_body_config(overrides) if args.get("cast_body") else None
    research = {k: True for k in ("posterior_calibration", "t1_wave_only") if args.get(k)}
    if research and args.get("body_engine") != "mujoco":
        raise ValueError("posterior calibration and T1 wave-only require mujoco")
    if args.get("body_engine", "xpbd") != "xpbd":
        config = config if config is not None else load_axial_steering_config()
        config["parameters"]["body_engine"] = args["body_engine"]
        config["parameters"].update(research)
        if args.get("thoracic_homolog"):
            config["parameters"]["thoracic_homolog_segments"] = list(args["thoracic_homolog"])
        if args.get("thoracic_forward_wave"):
            config["parameters"]["thoracic_forward_wave"] = True
        if args.get("turn_hold_current_a", 0.0) > 0.0:
            config["parameters"]["turn_hold"] = {"hold_current_a": args["turn_hold_current_a"], "shift": args.get("turn_hold_shift", 2), "recruit_fraction": args.get("turn_hold_fraction", 1.0), "model": args.get("turn_hold_model", "register")}
        if args.get("mujoco_params"):
            config["parameters"].setdefault("mujoco_body_parameters", {}).update(args["mujoco_params"])
    currents = {"descending:MDN": args["mdn_current_a"], "premotor:A27h:A6": args["forward_current_a"]}
    axial = {}
    if args.get("gvli_current_a", 0.0) > 0.0:
        # GVLI (segmental inhibitory gate of the forward wave; model of record
        # since v5, as in run_brain_body_crawl.py).
        axial["gvli_inhibitory_current_a"] = args["gvli_current_a"]
        axial["gvli_gate_tau_s"] = args.get("gvli_tau_s", 1.2)
    if args.get("sez_current_a", 0.0) > 0.0:
        axial["sez_dn1_inhibitory_current_a"] = args.get("sez_inhibition_a", 4e-9)
        if args.get("pdm_tonic_tau_s", 0.0) > 0.0:
            axial["sez_dn1_tonic_tau_s"] = args["pdm_tonic_tau_s"]
            axial["sez_dn1_tonic_fraction"] = args.get("pdm_tonic_fraction", 0.0)
        currents["descending:SEZ-DN1"] = args["sez_current_a"]
    axial.update(args.get("axial_params") or {})
    if args.get("neural_muscle_identity"):
        axial["neural_muscle_identity"] = args["neural_muscle_identity"]
    if args.get("touch_onset_s") is not None:
        # body touch pulses (anterior / posterior) start here instead of t = 0
        axial["touch_onset_s"] = args["touch_onset_s"]
    larva = AxialSteeringLarva(
        config,
        lesion_circuit_node_ids=tuple(lesion_circuit_node_ids),
        lesion_axial_node_ids=tuple(args.get("lesion_axial", ())),
        axial_parameter_overrides=axial,
    )
    larva.config["parameters"]["brain_steering_current_a"] = args["steering_current_a"]
    larva.config["parameters"]["brain_steering_crossed_inhibition_a"] = args.get("steering_crossed_inhibition_a", 0.0)
    larva.axial_config["parameters"]["brain_bridge_current_a_by_node"] = currents
    return larva, tuple(currents)


class BrainLoop:
    """Brain side of the closed loop.

    ORN input is ``orn_max_hz`` x the intensity at each side of the head, or,
    with ``transducer_hz``, the output of an ``OrnTransducer`` per side
    (adaptation and below-rest offset inhibition, Schulze et al. 2015).
    """

    def __init__(self, ctx, seed, steer, orn_max_hz, bridges, transducer_hz=None, transducer_kw=None, *, sign_seed=None):
        self.ctx = ctx
        self.brain = ctx.stepper(seed) if sign_seed is None else ctx.stepper(seed, sign_seed=sign_seed)
        self.steer = steer
        self.orn_max_hz = orn_max_hz
        self.bridges = bridges
        self.left_orn = ctx.state["odor_left"]
        self.right_orn = ctx.state["odor_right"]
        self.side_counts = {"left": 0, "right": 0}
        self.pending_side = {"left": 0, "right": 0}
        self.pending: dict[str, int] = {}
        self.totals = {"left": 0, "right": 0, "MDN": 0, "forward": 0}
        # Optional ``extra_rates(time_s) -> {neuron index: Hz}`` stimulation.
        self.extra_rates = None
        self.seed = seed
        self.transducer_hz = transducer_hz
        # OrnTransducer beta / tau_s / inhibition_scale (None = its defaults).
        self.transducer_kw = {k: v for k, v in (transducer_kw or {}).items() if v is not None}
        self.transducers = None
        # Per-ms PDM-DN spike counts (for run/turn analysis).
        self.pdm_per_ms: list[int] = []
        self.mdn_per_ms: list[int] = []

    def descending(self, time_s, dt_s, field_sample):
        rates = {}
        if self.transducer_hz is None:
            for i in self.left_orn:
                rates[int(i)] = self.orn_max_hz * field_sample.left_intensity
            for i in self.right_orn:
                rates[int(i)] = self.orn_max_hz * field_sample.right_intensity
        else:
            if self.transducers is None:
                self.transducers = (
                    OrnTransducer(self.brain, self.left_orn, gain_hz=self.transducer_hz, seed=self.seed, **self.transducer_kw),
                    OrnTransducer(self.brain, self.right_orn, gain_hz=self.transducer_hz, seed=self.seed + 7919, **self.transducer_kw),
                )
                # Start adapted to the concentration at the start position.
                self.transducers[0].reset(field_sample.left_intensity)
                self.transducers[1].reset(field_sample.right_intensity)
            rates.update(self.transducers[0](field_sample.left_intensity, dt_s))
            rates.update(self.transducers[1](field_sample.right_intensity, dt_s))
        if self.extra_rates is not None:
            rates.update(self.extra_rates(time_s))
        # Deliver the previous brain step's spikes (one-step causal delay).
        previous = self.pending
        counts = self.brain.advance(dt_s * 1000.0, rates)
        g = self.ctx.groups
        self.side_counts = self.pending_side
        self.pending_side = {side: int(counts[idx].sum()) for side, idx in self.steer.items()}
        # PDM-DN spikes gate the optional nerve-cord cast generator (ignored
        # when the steering circuit has none).
        self.pending_side["gate"] = int(counts[self.ctx.groups["PDM-DN"]].sum())
        self.pdm_per_ms.append(self.pending_side["gate"])
        self.totals["gate"] = self.totals.get("gate", 0) + self.pending_side["gate"]
        for side in ("left", "right"):
            self.totals[side] += self.pending_side[side]
        mdn = int(counts[g["MDN"]].sum())
        fwd = int(counts[g["dVNC_to_A8_A9"]].sum())
        self.totals["MDN"] += mdn
        self.mdn_per_ms.append(mdn)
        self.totals["forward"] += fwd
        relays = {"descending:MDN": mdn, "premotor:A27h:A6": fwd, "descending:SEZ-DN1": self.pending_side["gate"]}
        self.pending = {k: v for k, v in relays.items() if k in self.bridges}
        return previous

    def steering(self):
        return self.side_counts


def add_body_args(parser):
    """Body and sensory options shared by the navigation tools."""
    parser.add_argument("--body-engine", choices=("xpbd", "mujoco"), default="xpbd", help="body physics: xpbd (reference) or mujoco (body v1, docs/L1_MUJOCO_BODY_V1.md)")
    parser.add_argument("--cast-body", action="store_true", help="cast body: head-cast generator gated by PDM-DN (steering.cast_body_config)")
    parser.add_argument("--gate-current-a", type=float, default=None, help="cast body: PDM-DN gate current per trace unit (default: cast_body_config)")
    parser.add_argument("--cast-steering-input-a", type=float, default=None, help="cast body: steering-DN spike -> same-side cast neuron current (default: cast_body_config)")
    parser.add_argument("--lateral-slip-tau-s", type=float, default=None, help="cast body: time constant of sideways trunk slip on the ground (default: none = isotropic ground)")
    parser.add_argument("--resist-backward-slip", action="store_true", help="with --lateral-slip-tau-s: resist backward trunk sliding too")
    parser.add_argument("--lateral-free-head-nodes", type=int, default=2, help="head nodes exempt from --lateral-slip-tau-s")
    parser.add_argument("--steering-crossed-inhibition-a", type=float, default=0.0, help="steering-DN spike -> opposite relay inhibition (0 = none)")
    parser.add_argument("--gvli-current-a", type=float, default=0.0, help="GVLI -> MN inhibition (model of record: 1e-9; 0 = no GVLI)")
    parser.add_argument("--gvli-tau-s", type=float, default=1.2, help="GVLI gate decay")
    parser.add_argument("--sez-current-a", type=float, default=0.0, help="PDM-DN spike -> SEZ-DN1 relay current (0 = no stop relay)")
    parser.add_argument("--sez-inhibition-a", type=float, default=4e-9, help="SEZ-DN1 -> posterior A27h inhibition")
    parser.add_argument("--pdm-tonic-tau-s", type=float, default=0.0, help="slow PDM-DN tonic-subtraction interneuron onto SEZ-DN1 and the cast neurons: integration time (0 = off)")
    parser.add_argument("--pdm-tonic-fraction", type=float, default=0.0, help="fraction of the steady PDM-DN drive the tonic-subtraction interneuron cancels")
    parser.add_argument("--mujoco-param", action="append", default=[], metavar="NAME=VALUE", help="mujoco body: override a MujocoBodyParameters field (number), e.g. free_lateral_head_nodes=0")
    parser.add_argument("--neural-muscle-identity", choices=("v1", "v2"), default=None, help="MuJoCo body: neural-muscle identity (v1 = Ib only, default; v2 adds type-Is RP5 -> VL1, step 41)")
    parser.add_argument("--axial-param", action="append", default=[], metavar="NAME=VALUE", help="axial circuit: override a parameter (number), e.g. backward_dorsal_motor_delay_s=0.35")
    parser.add_argument("--posterior-calibration", action="store_true",
                        help="research only: calibrated lengths, derived A7 and delayed A6")
    parser.add_argument("--t1-wave-only", action="store_true",
                        help="research only: omit steering on the T1 forward-wave homolog")
    parser.add_argument("--thoracic-forward-wave", action="store_true", help="mujoco body + thoracic homolog: derived T3/T2 premotor chain joins the forward wave (step 30)")
    parser.add_argument("--turn-hold-current-a", type=float, default=0.0, help="turn hold (src/oraclarva/turn_hold.py): current per hold gate onto its hemisegment MNs; 0 = off")
    parser.add_argument("--turn-hold-fraction", type=float, default=1.0, help="turn hold: fraction of each hemisegment's MNs recruited by a gate")
    parser.add_argument("--turn-hold-model", choices=("register", "lif"), default="register", help="turn hold: rule-like register (placeholder) or LIF circuit (step 31)")
    parser.add_argument("--turn-hold-shift", type=int, default=2, help="turn hold: segments handed back per wave (Lahiri 2011: ~2)")
    parser.add_argument("--thoracic-homolog", nargs="*", default=[], help="mujoco body: thoracic segments given A1-homolog muscles and motor neurons, e.g. T2 T3 (derived)")
    parser.add_argument("--cast-background-hz", type=float, default=0.0, help="cast body: independent Poisson background events per cast neuron (Hz; 0 = off; step 35)")
    parser.add_argument("--cast-background-current-a", type=float, default=2e-11, help="cast body: current per background event")
    parser.add_argument("--cast-background-balanced", action="store_true", help="cast body: add inhibitory Poisson events at the same rate and current, so the background is zero-mean (step 44)")
    parser.add_argument("--cast-tonic-fraction", type=float, default=None, help="tonic-subtraction fraction onto the cast neurons (default: --pdm-tonic-fraction; 0 = SEZ-DN1 only)")
    parser.add_argument("--premotor-levels", type=int, default=1, help="cast body: steering premotor recruitment levels (step 40a; 1 = off)")
    parser.add_argument("--premotor-level-weight-ratio", type=float, default=1.0, help="relay -> premotor level k weight = premotor_current_a * ratio**k")
    parser.add_argument("--cast-tonic-init-gate", type=float, default=0.0, help="initial state of the cast tonic-subtraction interneuron in gate-trace units (0 = start unadapted)")
    parser.add_argument("--cast-tonic-tau-s", type=float, default=None, help="integration time of the cast neurons' tonic-subtraction interneuron (default: --pdm-tonic-tau-s)")
    parser.add_argument("--transducer-hz", type=float, default=None, help="ORN input through OrnTransducer with this gain (default: rate = orn-max-hz x intensity)")
    parser.add_argument("--transducer-beta", type=float, default=None, help="OrnTransducer adaptation depth (default 0.7)")
    parser.add_argument("--transducer-tau-s", type=float, default=None, help="OrnTransducer adaptation time constant (default 1 s)")
    parser.add_argument("--transducer-inhibition", type=float, default=None, help="OrnTransducer offset-inhibition scale (default 0.2)")
    parser.add_argument("--transducer-log-c0", type=float, default=None, help="OrnTransducer Weber compression constant (default: linear)")


def body_params(args):
    out = {
        "body_engine": args.body_engine,
        "cast_body": args.cast_body,
        "steering_crossed_inhibition_a": args.steering_crossed_inhibition_a,
        "gvli_current_a": args.gvli_current_a,
        "gvli_tau_s": args.gvli_tau_s,
        "sez_current_a": args.sez_current_a,
        "sez_inhibition_a": args.sez_inhibition_a,
        "pdm_tonic_tau_s": args.pdm_tonic_tau_s,
        "thoracic_homolog": list(args.thoracic_homolog),
        "posterior_calibration": bool(getattr(args, "posterior_calibration", False)),
        "t1_wave_only": bool(getattr(args, "t1_wave_only", False)),
        "thoracic_forward_wave": bool(getattr(args, "thoracic_forward_wave", False)),
        "turn_hold_current_a": float(getattr(args, "turn_hold_current_a", 0.0)),
        "turn_hold_shift": int(getattr(args, "turn_hold_shift", 2)),
        "turn_hold_fraction": float(getattr(args, "turn_hold_fraction", 1.0)),
        "turn_hold_model": str(getattr(args, "turn_hold_model", "register")),
        "neural_muscle_identity": getattr(args, "neural_muscle_identity", None),
        "axial_params": {k: float(v) for k, v in (x.split("=", 1) for x in getattr(args, "axial_param", None) or [])},
        "mujoco_params": {k: (int(v) if v.lstrip("-").isdigit() else float(v)) for k, v in (x.split("=", 1) for x in args.mujoco_param)},
        "pdm_tonic_fraction": args.pdm_tonic_fraction,
        "transducer_hz": args.transducer_hz,
        "transducer_kw": {
            "beta": args.transducer_beta,
            "tau_s": args.transducer_tau_s,
            "inhibition_scale": args.transducer_inhibition,
            "log_c0": args.transducer_log_c0,
        },
    }
    cast = {}
    if args.gate_current_a is not None:
        cast["gate_current_a"] = args.gate_current_a
    if args.cast_steering_input_a is not None:
        cast["steering_input_current_a"] = args.cast_steering_input_a
    cast_fraction = args.pdm_tonic_fraction if args.cast_tonic_fraction is None else args.cast_tonic_fraction
    cast_tau = args.pdm_tonic_tau_s if getattr(args, "cast_tonic_tau_s", None) is None else args.cast_tonic_tau_s
    if cast_tau > 0.0 and cast_fraction > 0.0:
        cast["tonic_tau_s"] = cast_tau
        cast["tonic_fraction"] = cast_fraction
        if getattr(args, "cast_tonic_init_gate", 0.0):
            cast["tonic_init_gate"] = args.cast_tonic_init_gate
    if getattr(args, "cast_background_hz", 0.0) > 0.0:
        cast["background_hz"] = args.cast_background_hz
        cast["background_current_a"] = args.cast_background_current_a
        if getattr(args, "cast_background_balanced", False):
            cast["background_balanced"] = True
    if cast:
        out["cast_overrides"] = {"cast_generator": cast}
    if getattr(args, "premotor_levels", 1) > 1:
        out.setdefault("cast_overrides", {}).update(
            premotor_levels=args.premotor_levels, premotor_level_weight_ratio=args.premotor_level_weight_ratio)
    if args.lateral_slip_tau_s is not None:
        out.setdefault("cast_overrides", {}).update(
            lateral_slip_tau_s=args.lateral_slip_tau_s,
            lateral_free_head_nodes=args.lateral_free_head_nodes,
            resist_backward_slip=args.resist_backward_slip,
        )
    return out


def run_one(job):
    seed, condition, args = job
    ctx, steer = _C["ctx"], _C["steer"]
    gy = {"plus_y": args["gradient"], "minus_y": -args["gradient"], "uniform": 0.0}[condition]
    field = PlanarLinearField(baseline=0.5, gradient_y_per_m=gy)
    larva, bridges = make_larva(args)
    loop = BrainLoop(ctx, seed, steer, args["orn_max_hz"], bridges, args.get("transducer_hz"), args.get("transducer_kw"))
    result = larva.run(
        field,
        posterior_touch=False,
        duration_s=args["duration_s"],
        record_trajectory_interval_s=None,
        descending_spike_source=loop.descending,
        steering_spike_source=loop.steering,
    )
    sign = float(np.sign(gy)) if gy else 0.0
    return {
        "seed": seed,
        "condition": condition,
        "heading_change_deg": round(result.heading_change_deg, 3),
        "displacement_y_um": round(result.displacement_y_um, 2),
        "displacement_up_gradient_um": round(sign * result.displacement_y_um, 2) if sign else None,
        "forward_displacement_um": round(result.anatomical_forward_displacement_um, 2),
        "steering_dn_spikes_left": loop.totals["left"],
        "steering_dn_spikes_right": loop.totals["right"],
        "brain_mdn_spikes": loop.totals["MDN"],
        "brain_forward_dn_spikes": loop.totals["forward"],
        "relay_spikes": {k: v for k, v in result.steering_spike_counts.items() if k.startswith("field_sensory")},
    }


def run_jobs(pool, fn, jobs, out: Path) -> list:
    """``pool.map(fn, jobs)`` that also appends each row to ``<out>.partial.jsonl``
    as soon as its run ends, so an interrupted batch keeps its finished runs.
    Rows come back in job order; the first failed run is raised after the rest
    have finished."""
    partial = out.with_name(out.name + ".partial.jsonl")
    partial.parent.mkdir(parents=True, exist_ok=True)
    futures = [pool.submit(fn, job) for job in jobs]
    with partial.open("w", encoding="utf-8") as stream:
        for future in as_completed(futures):
            if future.exception() is None:
                stream.write(json.dumps(future.result()) + "\n")
                stream.flush()
    return [future.result() for future in futures]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--fit", default=str(LOCAL / "runs" / "celltype_motor_fit_v3b.json"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[100, 101, 102, 103, 104])
    parser.add_argument("--conditions", nargs="+", default=["plus_y", "minus_y", "uniform"])
    parser.add_argument("--duration-s", type=float, default=20.0)
    parser.add_argument("--gradient", type=float, default=5000.0, help="field gradient per metre (steering-v1 fixture)")
    parser.add_argument("--orn-max-hz", type=float, default=150.0)
    parser.add_argument("--steering-current-a", type=float, default=4e-10)
    parser.add_argument("--forward-current-a", type=float, default=3e-10)
    parser.add_argument("--mdn-current-a", type=float, default=2e-10)
    add_body_args(parser)
    parser.add_argument("--bg-hz", type=float, default=100.0)
    parser.add_argument("--bg-mv", type=float, default=6.0)
    parser.add_argument("--pdm-input-gain", type=float, default=1.0, help="scale every synapse onto the PDM-DNs (fitted excitability; 1 = fit as is)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=LOCAL / "runs" / "odor_navigation_v0.json")
    args = parser.parse_args(argv)
    params = {k: getattr(args, k) for k in ("duration_s", "gradient", "orn_max_hz", "steering_current_a", "forward_current_a", "mdn_current_a")}
    params.update(body_params(args))
    jobs = [(seed, c, params) for c in args.conditions for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_setup, initargs=(args.fit, args.bg_hz, args.bg_mv, args.pdm_input_gain)) as pool:
        rows = run_jobs(pool, run_one, jobs, args.out)
    summary = {}
    for c in args.conditions:
        sel = [r for r in rows if r["condition"] == c]
        h = np.array([r["heading_change_deg"] for r in sel])
        summary[c] = {
            "n": len(sel),
            "heading_change_deg_mean": round(float(h.mean()), 2),
            "displacement_y_um_mean": round(float(np.mean([r["displacement_y_um"] for r in sel])), 1),
            "forward_um_mean": round(float(np.mean([r["forward_displacement_um"] for r in sel])), 1),
            "steering_lr_spike_diff_mean": round(float(np.mean([r["steering_dn_spikes_left"] - r["steering_dn_spikes_right"] for r in sel])), 1),
        }
    paired = {}
    if {"plus_y", "minus_y"} <= set(args.conditions):
        by = {(r["seed"], r["condition"]): r for r in rows}
        d = np.array([by[(s, "plus_y")]["displacement_y_um"] - by[(s, "minus_y")]["displacement_y_um"] for s in args.seeds])
        paired = {
            "y_plus_minus_y_minus_um": d.round(1).tolist(),
            "toward_odor_runs": int((d > 0).sum()),
            "n": int(d.size),
        }
        try:
            from scipy.stats import wilcoxon  # noqa: PLC0415

            paired["wilcoxon_p"] = round(float(wilcoxon(d).pvalue), 4) if np.any(d) else 1.0
        except Exception:  # noqa: BLE001
            pass
    report = {"fit": args.fit, "pdm_input_gain": args.pdm_input_gain, "parameters": params, "summary": summary, "mirror_pairs": paired, "runs": rows}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"summary": summary, "mirror_pairs": paired}, indent=2))
    return 0


if __name__ == "__main__":
    from oraclarva.determinism import pin_hash_seed  # noqa: PLC0415

    pin_hash_seed()  # same seed -> same run (see src/oraclarva/determinism.py)
    raise SystemExit(main())
