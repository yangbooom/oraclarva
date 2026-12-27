"""Step 98 fixed-fit controls. Default audit does not advance any simulator.

Run from the repository root. Per-seed behavioral runs require an explicit
subcommand. No tuning, distributed execution, or publication is performed.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import replace
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
from scipy import sparse

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tools")]
import run_brain_crawl as crawl  # noqa: E402
import run_l1em_conditioning as cond  # noqa: E402
from oraclarva import research_baseline  # noqa: E402
from oraclarva.brain_sim import BrainStepper, Plasticity, shuffle_targets  # noqa: E402

LOCAL = ROOT / "data/local/l1em_public_connectome/runs/control"
STEP = LOCAL / "mujoco_v1/crawl_v98.json"
CONDITIONS = ("paired", "unpaired", "learning_off", "fictive_punishment")
GROUPS = ("dVNC_to_A8_A9", "PDM-DN", "MDN")
SHUFFLES = ("shuffle1", "shuffle2", "shuffle3")
ARMS = ("intact", *SHUFFLES, *(f"{op}:{group}" for group in GROUPS for op in ("cut", "lesion")))


def digest(path):
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def shuffle(graph, groups, seed, rounds=3):
    """Pair equal-contact edges within a pre/post class × hemisphere block.

    Keep self-edges fixed. Reject swaps that create self-edges or duplicates.
    This is a constrained perturbation, not uniform sampling of all graphs.
    """
    n = graph.shape[0]
    if graph.shape != (n, n) or groups.shape != (n,) or rounds < 1:
        raise ValueError("invalid graph, labels or rounds")
    coo = graph.tocoo()
    if not graph.has_canonical_format or np.any(coo.data <= 0) or not np.isfinite(coo.data).all():
        raise ValueError("expected canonical positive contact counts")
    rows, cols, counts = coo.row.tolist(), coo.col.tolist(), coo.data.tolist()
    occupied = set(zip(rows, cols))
    blocks = defaultdict(list)
    for i, (r, c, v) in enumerate(zip(rows, cols, counts)):
        if r != c:
            blocks[groups[r], groups[c], v].append(i)
    rng = np.random.default_rng(seed)
    for _ in range(rounds):
        for block in blocks.values():
            rng.shuffle(block)
            for i, j in zip(block[::2], block[1::2]):
                a, b, x, y = rows[i], rows[j], cols[i], cols[j]
                if a == y or b == x or (a, y) in occupied or (b, x) in occupied:
                    continue
                occupied.remove((a, x))
                occupied.remove((b, y))
                occupied.update(((a, y), (b, x)))
                cols[i], cols[j] = y, x
    return sparse.csr_matrix((counts, (rows, cols)), shape=graph.shape, dtype=graph.dtype)


def graph_delta(before, after, groups):
    """Counts of violations on the realized sparse matrix, after any merging."""
    g = sparse.csr_matrix((np.ones(len(groups)), (np.arange(len(groups)), groups)))
    result = {"changed_targets": int(before.nnz - before.sign().multiply(after.sign()).nnz),
              "diagonal": int(np.count_nonzero(before.diagonal() != after.diagonal())),
              "block_contacts": int((g.T @ (after - before) @ g).nnz)}
    for axis, direction in enumerate(("in", "out")):
        result[direction + "_degree"] = int(np.count_nonzero(before.getnnz(axis) != after.getnnz(axis)))
        result[direction + "_contacts"] = int(np.count_nonzero(before.sum(axis) != after.sum(axis)))
    return result


def cut_outputs(weights, indices):
    """Functional output lesion. Keep external events and all other rows fixed."""
    if not len(indices) or min(indices) < 0 or max(indices) >= weights.shape[0]:
        raise ValueError("empty or invalid lesion")
    masked = weights.copy()
    for i in indices:
        masked.data[masked.indptr[i]:masked.indptr[i + 1]] = 0
    masked.eliminate_zeros()
    return masked


def bridge_groups(groups, target):
    if target not in GROUPS or not len(groups[target]):
        raise ValueError("unknown or empty descending group")
    return {**groups, target: np.empty(0, dtype=np.int64)}


def check_li(rows, seeds):
    values = {(r["seed"], r["condition"]): r for r in rows}
    if len(values) != len(rows) or set(values) != {(s, c) for s in seeds for c in CONDITIONS}:
        raise ValueError("incomplete, duplicated or unmatched conditioning results")
    for (_, condition), row in values.items():
        estimate = (row["pref_A_after_A+"] - row["pref_A_after_B+"]) / 2
        if not np.isfinite(estimate) or not abs(estimate - row["LI"]) <= .00100001:
            raise ValueError("inconsistent rounded LI")
        if condition == "learning_off" and row["LI"] != 0:
            raise ValueError("memory present with plasticity off")
    return {c: float(np.mean([values[s, c]["LI"] for s in seeds])) for c in CONDITIONS}


def pilot(rows):
    cycles = [r["all_cycles"] for r in rows if r["all_cycles"]]
    strides = sum(140 <= c["stride_um"] <= 179 for c in cycles)
    periods = sum(3.75 <= c["period_s"] <= 6.12 for c in cycles)
    amplitudes = sum(all(41 <= c["contraction_percent"][s] <= 54 for s in crawl.SEGS) for c in cycles)
    return dict(strides=strides, periods=periods, contractions=amplitudes,
                passed=len(rows) == 6 and strides >= 5 and periods == amplitudes == 6)


def load_reference():
    ref = json.loads(STEP.read_text())
    p = ref["parameters"]
    research_baseline.verify_fit(ROOT / ref["fit"])
    if research_baseline.compare(p):
        raise ValueError("Step 98 parameter mismatch")
    if not (p["posterior_calibration"] and p["t1_wave_only"] and p["body_engine"] == "mujoco"
            and p["duration_s"] == 120 and p["sign_seed"] is None
            and sorted(r["seed"] for r in ref["runs"]) == list(range(6))):
        raise ValueError("expected the Step 98 training reference")
    ctx = crawl.BrainContext.load(ROOT / ref["fit"], p["bg_hz"], p["bg_mv"], {"PDM-DN": p["pdm_input_gain"]})
    if ctx.fitted["shuffle"] is not None:
        raise ValueError("expected intact fit")
    with tarfile.open(ctx.fit.SNAPSHOT) as archive:
        raw = json.load(archive.extractfile("annotations_for_skeletons.json"))
    base = ctx.state["base"]
    side = np.zeros(len(base.skids), dtype=int)
    for bit, label in enumerate(("mw left", "mw right")):
        side[base.ids(ctx.fit._members(raw, label))] |= 1 << bit
    return ref, ctx, 4 * ctx.state["cls"] + side


def shuffled_context(ctx, labels, arm):
    original = ctx.state["base"]
    contacts = shuffle(original.contacts, labels, int(arm[-1]))
    checks = graph_delta(original.contacts, contacts, labels)
    if not checks["changed_targets"] or any(v for k, v in checks.items() if k != "changed_targets"):
        raise ValueError(f"invalid null model {checks}")
    # BrainContext.network reconstructs weights from contacts, signs and gains.
    base = replace(original, contacts=contacts).reweighted(signs=original.signs)
    return replace(ctx, state={**ctx.state, "base": base})


def compare_crawl(reference, controls):
    """Control minus intact, with no listwise deletion of stationary trials."""
    def ordered(rows):
        rows = sorted(rows, key=lambda r: r["seed"])
        if [(r["seed"], r["sign_seed"]) for r in rows] != [(i, i) for i in range(6)]:
            raise ValueError("expected six paired noise and sign seeds")
        return rows

    a, b = ordered(reference), ordered(controls)
    result = dict(intact_gate=pilot(a), control_gate=pilot(b))
    for key, name in (("signed_speed_um_s", "signed_speed_delta_um_s"), ("coverage", "coverage_delta")):
        result[name] = [
            y["full_motion"][key] - x["full_motion"][key] for x, y in zip(a, b)]
    result["stride_delta_um"] = [
        y["all_cycles"]["stride_um"] - x["all_cycles"]["stride_um"]
        if y["all_cycles"] and x["all_cycles"] else None for x, y in zip(a, b)]
    return result


def check_trace(row, path=None):
    """Recompute eligible time and rejection reasons and bound 10 ms readout error."""
    path = path or STEP.with_suffix("") / f"seed{row['seed']}.npz"
    with np.load(path) as z:
        spikes = {s: z["spikes_" + s] for s in crawl.SEGS}
        casts = z["casts"]
        if len(casts) != row["cast_spikes"] or {k: len(v) for k, v in spikes.items()} != row["a27h_spikes"]:
            raise ValueError("saved event counts disagree")
        for events in (*spikes.values(), casts):
            if (not np.issubdtype(events.dtype, np.integer) and events.size) or (
                    np.any(events < 0) or np.any(events >= 120000) or np.any(np.diff(events) <= 0)):
                raise ValueError("invalid event times")
        cycles, reasons = crawl.interval_audit(spikes)
        xy = z["center_um"].astype(float)
        heading = z["heading_deg"]
        angles = np.deg2rad(heading[:-1].astype(float))
        nodes, lengths = z["nodes_um"], z["lengths_um"]
        if (xy.shape != (12000, 2) or heading.shape != (12000,) or nodes.shape != (12000, 13, 2)
                or lengths.shape != (12000, 12) or np.any(lengths <= 0)
                or not all(np.isfinite(x).all() for x in (xy, heading, nodes, lengths))
                or not np.allclose(xy, nodes.astype(float).mean(axis=1), atol=.001, rtol=1e-6)):
            raise ValueError("invalid trajectory")
    if reasons != row["rejection_reasons"] or len(cycles) != (row["all_cycles"] or {}).get("cycles", 0):
        raise ValueError("interval audit mismatch")
    coverage = sum(j-i for i, j in cycles) / 120000
    if abs(coverage - row["full_motion"]["coverage"]) > 1e-12 or len(xy) != 12000:
        raise ValueError("coverage or duration mismatch")
    signed = (np.diff(xy, axis=0) * np.column_stack((np.cos(angles), np.sin(angles)))).sum()
    return float(signed / 120 - row["full_motion"]["signed_speed_um_s"])


def audit(ref, ctx, labels):
    graph = ctx.state["base"].contacts
    previous, strict, archived = {}, {}, {}
    for k in (1, 2, 3):
        old = shuffle_targets(graph, k, ctx.state["cls"])
        previous[k] = graph_delta(graph, old, ctx.state["cls"])
        strict[k] = graph_delta(graph, shuffled_context(ctx, labels, f"shuffle{k}").state["base"].contacts, labels)
    for key in ("intact", "1", "2", "3"):
        path = LOCAL / f"joint_v7_orn/cond_{key}.json"
        log = json.loads(path.read_text())
        expected = None if key == "intact" else {"mode": "block", "seed": int(key)}
        if log["shuffle"] != expected:
            raise ValueError("archive shuffle mismatch")
        archived[key] = dict(sha256=digest(path), eta=log["eta"], threshold=log["da_threshold"],
                             means=check_li(log["runs"], range(100, 110)))
    cond._setup(ROOT / ref["fit"], .002, da_threshold=8.)
    s = cond._S
    lesions, reconstruction = {}, []
    for seed in range(6):
        net = ctx.network(seed)
        p = Plasticity(s["kc"], s["mbon"], s["dan"], s["modulation"], learn=False)
        rebuilt = p.bake(p.attach(net))
        if (rebuilt.weights != net.weights).nnz:
            raise ValueError("attach/bake changed untouched weights")
        reconstruction.append(int(np.count_nonzero(p.km)))
        for group in GROUPS:
            idx = ctx.groups[group]
            cut = cut_outputs(net.weights, idx)
            lesions.setdefault(group, []).append(int(net.weights.nnz - cut.nnz))
    residuals = [check_trace(row) for row in ref["runs"]]
    return dict(speed_residuals_um_s=residuals, step98_sha256=digest(STEP), fit_sha256=digest(ROOT / ref["fit"]),
                snapshot_sha256=digest(ctx.fit.SNAPSHOT), subnet_cells=graph.shape[0], edges=graph.nnz,
                contacts=int(graph.sum()), old_shuffle=previous, strict_shuffle=strict,
                output_edges_removed=lesions, kc_mbon_unchanged_edges=reconstruction,
                archive_LI=archived, step98_pilot=pilot(ref["runs"]))


def controlled_context(ctx, arm, seed, labels, steering):
    """Freeze pre-gain neuron identities before masking a bridge readout."""
    if arm not in ARMS:
        raise ValueError("unknown control")
    if arm in SHUFFLES:
        ctx = shuffled_context(ctx, labels, arm)
    net = ctx.network(seed)
    if ":" in arm:
        op, group = arm.split(":")
        idx = ctx.groups[group]
        if op == "lesion":
            net = replace(net, weights=cut_outputs(net.weights, idx))
            steering = {key: np.setdiff1d(ids, idx) for key, ids in steering.items()}
        ctx = replace(ctx, groups=bridge_groups(ctx.groups, group))
    # Bind this trial's already gained matrix. Background spikes keep their
    # original ordering even when a group's outputs are cut.
    trial = replace(ctx)

    def stepper(noise, *, sign_seed=None):
        if noise != seed or sign_seed not in (None, seed):
            raise ValueError("unpaired seed")
        return BrainStepper(net, seed=noise, background_hz=ctx.background_hz, background_weight_mv=ctx.background_mv)

    trial.stepper = stepper
    return trial, steering, net


def crawl_trial(ref, ctx, labels, arm, seed, folder):
    trial, steer, _ = controlled_context(ctx, arm, seed, labels, crawl.nav.steering_groups(ctx))
    crawl._C.update(ctx=trial, steer=steer)
    row = crawl.run_one((seed, dict(ref["parameters"], trace_dir=str(folder))))
    if arm == "intact":
        name = f"seed{seed}.npz"
        with np.load(STEP.with_suffix("") / name) as expected, np.load(folder / name) as got:
            if set(got.files) != set(expected.files) or any(not np.array_equal(got[k], expected[k]) for k in got.files):
                raise ValueError("Step 98 trace mismatch")
    return row


MEMORY_CONDITIONS = ("paired", "unpaired", "learning_off")
PROBE_S = 20.0
GRADIENT = 5000.0  # original learned-navigation assay, per metre
ETA, THRESHOLD = .002, 8.0  # intact joint_v7_orn fit, fixed across all arms


def paired_sugar_windows(sugar, second, *, omit=False):
    """Reserve identical random draw slots in both odor windows."""
    return tuple(({int(i): 150. if not omit and j == int(second) else 0. for i in sorted(sugar)}, window)
                 for j, window in enumerate(((0., 2000.), (7000., 9000.))))


def train_memory(net, ctx, state, seed, group, condition, *, second=False, match_draws=False, omit_sugar=False):
    """Equal-duration odor/reward schedules. No actuator or navigation reward."""
    if condition not in MEMORY_CONDITIONS or group not in ("A+", "B+"):
        raise ValueError("invalid training condition")
    kc, mbon, dan = (state[k] for k in ("kc", "mbon", "dan"))
    links = net.contacts[dan][:, mbon].toarray()
    modulation = links / np.maximum(links.sum(axis=1, keepdims=True), 1.)
    plastic = Plasticity(kc, mbon, dan, modulation, eta=ETA, da_threshold=THRESHOLD,
                         learn=condition != "learning_off")
    stripped = plastic.attach(net)
    reward = (3500., 5500.) if condition == "unpaired" else (0., 2000.)
    a, b = state["odor_a"], state["odor_b"]
    if second and condition != "paired":
        raise ValueError("second slot is an additional paired arm only")
    if second:
        reward = (7000., 9000.)
    first, last = (a, b) if (group == "A+") != second else (b, a)

    def rates(ids):
        return {int(i): 150. for i in sorted(ids)}

    if match_draws and condition != "paired":
        raise ValueError("Matched training applies only to reciprocal paired reward")
    if omit_sugar and not match_draws:
        raise ValueError("Omission requires a matched schedule")
    sugar = (paired_sugar_windows(state["sugar"], second, omit=omit_sugar) if match_draws else
             ((rates(state["sugar"]), reward),))
    for cycle in range(3):
        cond.simulate(stripped, 10000., rates(first), (0., 2000.),
                      extra_inputs=(*sugar, (rates(last), (7000., 9000.))),
                      seed=seed * 100 + cycle, plasticity=plastic,
                      background_hz=ctx.background_hz, background_weight_mv=ctx.background_mv)
    plastic.learn = False
    trained = plastic.bake(stripped)
    changed = int((trained.weights != net.weights).nnz)
    if condition == "learning_off" and changed:
        raise ValueError("learning_off changed the network")
    return trained, changed


def memory_score(values):
    """A is the old M4 contrast. B reverses group order, then average both."""
    if set(values) != {(g, o, sign) for g in ("A+", "B+") for o in ("A", "B") for sign in (-1, 1)}:
        raise ValueError("incomplete reciprocal matrix")
    if not all(np.isfinite(v) for v in values.values()):
        raise ValueError("invalid displacement")

    def toward(group, odor):
        return values[group, odor, 1] - values[group, odor, -1]

    a = toward("A+", "A") - toward("B+", "A")
    b = toward("B+", "B") - toward("A+", "B")
    return {"A": a, "B": b, "reciprocal_um": (a + b) / 2}


def memory_trial(ref, ctx, labels, arm, seed, condition):
    """Train once per group. Each readout starts from the same untrained body."""
    p = ref["parameters"]
    cond._setup(ROOT / ref["fit"], ETA, da_threshold=THRESHOLD)
    state = cond._S
    if state["state"]["base"].skids != ctx.state["base"].skids:
        raise ValueError("cell identity mismatch")
    if arm in SHUFFLES:
        ctx = shuffled_context(ctx, labels, arm)
    elif arm != "intact":
        raise ValueError("learning controls use only intact or shuffled networks")
    steer = crawl.nav.steering_groups(ctx)
    net = ctx.network(seed)
    trials, values, changes = [], {}, {}
    for group in ("A+", "B+"):
        trained, changes[group] = train_memory(net, ctx, state, seed, group, condition)
        for odor in ("A", "B"):
            ids = state["odor_" + odor.lower()]
            sides = [np.sort(ids[(labels[ids] % 4) == bit]) for bit in (1, 2)]
            if [len(side) for side in sides] != [3, 3] or len(ids) != 6:
                raise ValueError("expected three ORNs on each side")
            for sign in (-1, 1):
                larva, bridges = crawl.nav.make_larva(dict(p, seed=seed))
                loop = crawl.nav.BrainLoop(ctx, seed, steer, p["orn_max_hz"], bridges,
                                           p["transducer_hz"], p["transducer_kw"])
                loop.brain = BrainStepper(trained, seed=seed, background_hz=ctx.background_hz,
                                         background_weight_mv=ctx.background_mv)
                loop.left_orn, loop.right_orn = sides
                field = crawl.PlanarLinearField(baseline=p["baseline"], gradient_y_per_m=sign * GRADIENT)
                result = larva.run(field, posterior_touch=False, duration_s=PROBE_S,
                                   record_trajectory_interval_s=None, descending_spike_source=loop.descending,
                                   steering_spike_source=loop.steering)
                y = float(result.displacement_y_um)
                values[group, odor, sign] = y
                trials.append(dict(group=group, odor=odor, sign=sign, displacement_y_um=y))
    if condition == "learning_off" and any(values["A+", o, k] != values["B+", o, k]
                                           for o in ("A", "B") for k in (-1, 1)):
        raise ValueError("learning_off training groups diverged")
    return dict(seed=seed, condition=condition, eta=ETA, threshold=THRESHOLD, gradient=GRADIENT,
                changed_weights=changes, trials=trials, score=memory_score(values))


def memory_panel(rows, seeds=None):
    """Require complete same-seed counterfactuals before scoring an arm."""
    values = {(r["seed"], r["condition"]): r["score"]["reciprocal_um"] for r in rows}
    target_seeds = list(range(6)) if seeds is None else list(seeds)
    if len(target_seeds) < 6:
        raise ValueError("memory panel requires at least 6 seeds")
    required = {(s, c) for s in target_seeds for c in MEMORY_CONDITIONS}
    if len(values) != len(rows) or set(values) != required or not np.isfinite(list(values.values())).all():
        raise ValueError("incomplete or invalid memory panel")
    if any(values[s, "learning_off"] != 0 for s in target_seeds):
        raise ValueError("nonzero learning_off score")
    paired = [values[s, "paired"] for s in target_seeds]
    gaps = [values[s, "paired"] - values[s, "unpaired"] for s in target_seeds]
    min_pos = 5 if len(target_seeds) == 6 else math.ceil(5 * len(target_seeds) / 6)
    passed = all(sum(v > 0 for v in series) >= min_pos and sum(series) > 0 for series in (paired, gaps))
    return dict(paired=paired, paired_minus_unpaired=gaps, passed=passed)


def trial_folder(protocol, arm, seed):
    """One namespace per assay, intervention and seed, shared by writer and reader."""
    return LOCAL / "mujoco_v1/track_d" / protocol / arm.replace(":", "_") / f"seed{seed}"


def read_reports(arm, condition, seeds=range(6)):
    rows = []
    for seed in seeds:
        result = json.loads((trial_folder(condition, arm, seed) / "result.json").read_text())
        r, p = result["run"], result["parameters"]
        if (result["arm"] != arm or r["seed"] != seed or result["step98_sha256"] != digest(STEP)
                or result["fit_sha256"] != research_baseline.baseline()["fit_sha256"]
                or research_baseline.compare(p, protocol_keys=("duration_s",))):
            raise ValueError("incompatible control report")
        if condition == "crawl":
            if p["duration_s"] != 120:
                raise ValueError("invalid crawl duration")
            check_trace(r, trial_folder(condition, arm, seed) / f"seed{seed}.npz")
        else:
            if (p["duration_s"], r["condition"], r["eta"], r["threshold"], r["gradient"]) != (
                    PROBE_S, condition, ETA, THRESHOLD, GRADIENT):
                raise ValueError("incompatible memory protocol")
            cells = {(t["group"], t["odor"], t["sign"]): t["displacement_y_um"] for t in r["trials"]}
            if len(cells) != len(r["trials"]) or memory_score(cells) != r["score"]:
                raise ValueError("invalid reciprocal grid or score")
            if condition == "learning_off" and (any(r["changed_weights"].values()) or any(
                    cells["A+", o, k] != cells["B+", o, k] for o in ("A", "B") for k in (-1, 1))):
                raise ValueError("plasticity-off integrity failure")
        rows.append(r)
    return rows


def single_crawl(ref, arm, seed):
    """Descriptive check against stored Step 98 data. Never score a partial panel."""
    reference = next(r for r in ref["runs"] if r["seed"] == seed)
    control, = read_reports(arm, "crawl", [seed])
    if control["sign_seed"] != reference["sign_seed"] or reference["sign_seed"] != seed:
        raise ValueError("mismatched sign seed")
    path = trial_folder("crawl", arm, seed) / f"seed{seed}.npz"
    residuals = [check_trace(reference), check_trace(control, path)]

    def metrics(row):
        c = row["all_cycles"]
        return dict(signed_speed_um_s=row["full_motion"]["signed_speed_um_s"],
                    coverage=row["full_motion"]["coverage"], cast_spikes=row["cast_spikes"],
                    cycles=c["cycles"] if c else 0, stride_um=c["stride_um"] if c else None,
                    period_s=c["period_s"] if c else None,
                    min_contraction=min(c["contraction_percent"].values()) if c else None,
                    max_contraction=max(c["contraction_percent"].values()) if c else None)

    a, b = metrics(reference), metrics(control)
    delta = {k: b[k]-a[k] if a[k] is not None and b[k] is not None else None for k in a}
    return dict(arm=arm, seed=seed, saved_step98=a, control=b, delta=delta, speed_residual_um_s=residuals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "crawl", "memory", "compare", "score-memory"))
    parser.add_argument("--arm", choices=ARMS, default="intact")
    parser.add_argument("--seed", type=int, choices=range(6))
    parser.add_argument("--condition", choices=MEMORY_CONDITIONS)
    args = parser.parse_args()
    if (args.mode == "memory") != (args.condition is not None):
        parser.error("--condition is required only for memory")
    if args.mode == "memory" and ":" in args.arm:
        parser.error("memory expects intact or shuffled wiring")
    if os.getenv("PYTHONHASHSEED") != "0":
        parser.error("set PYTHONHASHSEED=0")
    ref, ctx, labels = load_reference()
    if args.mode == "audit":
        print(json.dumps(audit(ref, ctx, labels), indent=2))
        return
    if args.mode == "compare":
        if args.seed is not None:
            comparison = single_crawl(ref, args.arm, args.seed)
        else:
            comparison = compare_crawl(read_reports("intact", "crawl"), read_reports(args.arm, "crawl"))
        print(json.dumps(comparison, indent=2))
        return
    if args.mode == "score-memory":
        panels = {arm: memory_panel([r for c in MEMORY_CONDITIONS for r in read_reports(arm, c)])
                  for arm in ("intact", *SHUFFLES)}
        specific = panels["intact"]["passed"] and not any(panels[a]["passed"] for a in SHUFFLES)
        print(json.dumps(dict(panels=panels, specific_in_panel=specific), indent=2))
        return
    if args.seed is None:
        parser.error("behavioral trials require an explicit training seed")
    folder = trial_folder(args.condition or args.mode, args.arm, args.seed)
    if folder.exists():
        raise FileExistsError(f"refusing to overwrite an existing trial: {folder}")
    folder.parent.mkdir(parents=True, exist_ok=True)
    # Publish traces and metadata together. An interrupted job cannot occupy
    # the completed trial's name or be mistaken for a complete pair.
    with TemporaryDirectory(dir=folder.parent, prefix=f".seed{args.seed}-") as tmp:
        if args.mode == "crawl":
            row = crawl_trial(ref, ctx, labels, args.arm, args.seed, Path(tmp))
        else:
            row = memory_trial(ref, ctx, labels, args.arm, args.seed, args.condition)
        params = dict(ref["parameters"], duration_s=120. if args.mode == "crawl" else PROBE_S,
                      trace_dir=str(folder) if args.mode == "crawl" else None)
        result = dict(arm=args.arm, step98_sha256=digest(STEP), fit_sha256=digest(ROOT / ref["fit"]),
                      parameters=params, run=row)
        (Path(tmp) / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        Path(tmp).rename(folder)
        print(folder / "result.json", flush=True)


if __name__ == "__main__":
    main()
