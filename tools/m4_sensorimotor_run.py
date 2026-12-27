#!/usr/bin/env python3
"""M4 Sensorimotor candidate runner for crawl, touch_v5, and chemotaxis (step 39).

Loads frozen Step 98 baseline parameters from ``oraclarva.research_baseline``,
applies explicit JSON parameter overrides, logs ``research_baseline.compare()``
diffs and exporter/native parity status, enforces training-seed-only governance
(seeds 0..5) and a strict ``workers <= 4`` cap, and executes ``run_brain_crawl``,
``run_brain_touch_mujoco``, and ``run_brain_chemotaxis`` cleanly via
``run_brain_odor_navigation.make_larva``.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, median
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import m4_sensorimotor_screen as m4  # noqa: E402
import run_brain_chemotaxis as chemo  # noqa: E402
import run_brain_crawl as crawl  # noqa: E402
import run_brain_odor_navigation as nav  # noqa: E402
import run_brain_touch_mujoco as touch  # noqa: E402
from oraclarva import research_baseline  # noqa: E402
from oraclarva.brain_body import BrainContext  # noqa: E402

MAX_WORKERS = 4
ALL_ASSAYS = ("crawl", "touch_v5", "chemotaxis", "gate_off")
CHEMO_BEARINGS = (0.0, 90.0, 180.0, 270.0)


def _setup_worker(fit_path: str, bg_hz: float, bg_mv: float, pdm_input_gain: float) -> None:
    ctx = BrainContext.load(fit_path, bg_hz, bg_mv, {"PDM-DN": pdm_input_gain})
    steer = nav.steering_groups(ctx)
    for mod in (crawl, chemo, touch):
        mod._C.update(ctx=ctx, steer=steer)


def _run_job(job: tuple[str, Any]) -> dict[str, Any]:
    kind, payload = job
    if kind == "crawl":
        return crawl.run_one(payload)
    if kind == "touch_v5":
        return touch.run_one(payload)
    if kind in ("chemotaxis", "gate_off"):
        return chemo.run_one(payload)
    raise ValueError(f"Unknown job kind: {kind!r}")


def validate_workers(workers: int) -> int:
    if isinstance(workers, bool) or not isinstance(workers, int) or not (1 <= workers <= MAX_WORKERS):
        raise ValueError(f"workers must be in 1..{MAX_WORKERS} (global cap 4+2=6), got {workers!r}")
    return workers


def load_overrides(override_arg: str | None) -> dict[str, Any]:
    if not override_arg:
        return {}
    p = Path(override_arg)
    if p.exists():
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, Mapping) and "parameter_patch" in data:
            return dict(data["parameter_patch"])
        if isinstance(data, Mapping) and "parameters" in data:
            return dict(data["parameters"])
        if isinstance(data, Mapping):
            return dict(data)
        raise ValueError(f"Override file {p} must contain a JSON object")
    parsed = json.loads(override_arg)
    if not isinstance(parsed, Mapping):
        raise ValueError("--override must be a JSON object or path to a JSON object")
    return dict(parsed)


def build_candidate_params(override_patch: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    ref = research_baseline.baseline()
    base_params = copy.deepcopy(ref["parameters"])
    merged = m4._deep_merge(base_params, override_patch)
    m4.validate_candidate_params(merged)

    diff_keys = research_baseline.compare(merged)
    flat_base = m4._flatten_dict(base_params)
    flat_cand = m4._flatten_dict(merged)
    diff_values = {
        k: {"baseline": flat_base.get(k, "<missing>"), "candidate": flat_cand.get(k, "<missing>")}
        for k in diff_keys
    }
    issues = m4.check_exporter_compatibility(merged)
    meta = {
        "fit": ref["fit"],
        "fit_sha256": ref["fit_sha256"],
        "baseline_diff_keys": diff_keys,
        "baseline_diff_values": diff_values,
        "cpp_parity_ready": not any(i.severity == "blocker" for i in issues),
        "exporter_issues": [
            {
                "component": i.component,
                "severity": i.severity,
                "parameter": i.parameter,
                "reason": i.reason,
                "sync_targets": list(i.sync_targets),
            }
            for i in issues
        ],
    }
    return merged, meta


def build_jobs(
    params: Mapping[str, Any],
    *,
    assays: Sequence[str],
    crawl_seeds: Sequence[int],
    touch_seeds: Sequence[int],
    chemo_seeds: Sequence[int],
    gate_off_seeds: Sequence[int],
    save_crawl_traces: bool = False,
    out_dir: Path | None = None,
) -> list[tuple[str, str, Any]]:
    """Return list of (job_id, kind, payload) tuples."""
    jobs: list[tuple[str, str, Any]] = []
    if "crawl" in assays:
        cp = copy.deepcopy(dict(params))
        cp["duration_s"] = 120.0
        cp["baseline"] = 0.5
        if save_crawl_traces and out_dir is not None:
            trace_dir = out_dir / "crawl_traces"
            trace_dir.mkdir(parents=True, exist_ok=True)
            cp["trace_dir"] = str(trace_dir)
        for s in crawl_seeds:
            jobs.append((f"crawl_s{s}", "crawl", (s, cp)))

    if "touch_v5" in assays:
        tp = copy.deepcopy(dict(params))
        tp.update(
            duration_s=40.0,
            touch_at=12.0,
            touch_s=0.5,
            touch_hz=150.0,
            backup_window_s=10.0,
            resume_window_s=15.0,
        )
        for cond in touch.CONDITIONS:
            for s in touch_seeds:
                jobs.append((f"touch_{cond}_s{s}", "touch_v5", (s, cond, tp)))

    if "chemotaxis" in assays:
        chp = copy.deepcopy(dict(params))
        chp.update(duration_s=120.0, gradient=100.0, turn_gap_s=2.0)
        for b in CHEMO_BEARINGS:
            for s in chemo_seeds:
                jobs.append((f"chemo_b{int(b)}_s{s}", "chemotaxis", (s, b, chp)))

    if "gate_off" in assays:
        gop = copy.deepcopy(dict(params))
        gop.update(duration_s=120.0, gradient=100.0, turn_gap_s=2.0)
        gop.setdefault("cast_overrides", {}).setdefault("cast_generator", {})["gate_current_a"] = 0.0
        for b in CHEMO_BEARINGS:
            for s in gate_off_seeds:
                jobs.append((f"gate_off_b{int(b)}_s{s}", "gate_off", (s, b, gop)))

    return jobs


def summarize_crawl(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    base = crawl.summarize(list(rows))
    per_seed = []
    for r in sorted(rows, key=lambda x: x["seed"]):
        ac = r.get("all_cycles")
        sc = r.get("straight_cycles")
        contr = ac["contraction_percent"] if ac else {}
        per_seed.append(
            {
                "seed": r["seed"],
                "cycles": ac["cycles"] if ac else 0,
                "period_s": round(ac["period_s"], 3) if ac else None,
                "stride_um": round(ac["stride_um"], 2) if ac else None,
                "contraction_min_pct": round(min(contr.values()), 2) if contr else None,
                "contraction_max_pct": round(max(contr.values()), 2) if contr else None,
                "contraction_percent": {k: round(v, 2) for k, v in contr.items()},
                "straight_cycles": sc["cycles"] if sc else 0,
                "straight_stride_um": round(sc["stride_um"], 2) if sc else None,
                "cast_spikes": r["cast_spikes"],
                "cast_bouts_per_min": r["cast_bouts_per_min"],
                "rejected_intervals": r["rejected_intervals"],
                "in_band_period": bool(ac and crawl.in_band("period_s", ac["period_s"])),
                "in_band_stride": bool(ac and crawl.in_band("stride_um", ac["stride_um"])),
                "in_band_contr_pilot_41_54": bool(ac and all(41.0 <= v <= 54.0 for v in contr.values())),
                "in_band_contr_final_39_54": bool(ac and all(39.0 <= v <= 54.0 for v in contr.values())),
            }
        )
    pilot_contr_count = sum(1 for x in per_seed if x["in_band_contr_pilot_41_54"])
    return {
        "summary": base,
        "pilot_41_54_contraction_runs": pilot_contr_count,
        "final_39_54_contraction_runs": sum(1 for x in per_seed if x["in_band_contr_final_39_54"]),
        "per_seed": per_seed,
    }


def summarize_touch(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    base = touch.summarize(list(rows))
    per_seed: dict[str, list[dict[str, Any]]] = {}
    for cond in touch.CONDITIONS:
        cond_rows = sorted((r for r in rows if r["condition"] == cond), key=lambda x: x["seed"])
        per_seed[cond] = [
            {
                "seed": r["seed"],
                "backup_um": round(r["backup_displacement_um"], 2),
                "resume_um": round(r["resume_displacement_um"], 2),
                "backup": bool(r["backup"]),
                "forward_resumes": bool(r["forward_resumes"]),
                "axial_mdn_spikes": r["axial_mdn_spikes"],
                "brain_mdn_spikes": r["brain_mdn_spikes"],
                "max_speed_0_5s_um_s": r.get("max_speed_0_5s_um_s"),
            }
            for r in cond_rows
        ]
    return {"summary": base, "per_seed": per_seed}


def summarize_chemotaxis(
    chemo_rows: Sequence[Mapping[str, Any]],
    gate_off_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not chemo_rows:
        return {}
    by_bearing = chemo.summarize(list(chemo_rows))
    for b_key, entry in by_bearing.items():
        rs = [r for r in chemo_rows if str(r["start_bearing_deg"]) == b_key and r["seed"] < 4]
        if rs:
            entry["late_abs_bearing_deg_median_s0_3"] = round(
                float(median(r["late_abs_bearing_deg"] for r in rs)), 1
            )
            entry["late_abs_bearing_lt45_s0_3"] = sum(r["late_abs_bearing_deg"] < 45.0 for r in rs)

    chem = {(r["seed"], r["start_bearing_deg"]): r for r in chemo_rows if r["seed"] < 4}
    gate = {(r["seed"], r["start_bearing_deg"]): r for r in gate_off_rows}
    paired = [k for k in chem if k in gate and k[1] != 0.0]
    angled = [r for (_, b), r in chem.items() if b != 0.0]
    h1 = round(float(mean(r["navigation_index_1s"] for r in chem.values())), 5) if chem else None
    p1 = sum(chem[k]["navigation_index_1s"] > gate[k]["navigation_index_1s"] for k in paired)
    l1 = sum(r["late_abs_bearing_deg"] < 45.0 for r in angled)
    complete = len(chem) == 16 and len(paired) == 6 and len(angled) == 12
    per_bearing_s0_3 = {}
    for b in CHEMO_BEARINGS:
        rs = [r for r in chemo_rows if r["start_bearing_deg"] == b and r["seed"] < 4]
        if rs:
            per_bearing_s0_3[str(int(b))] = {
                "n": len(rs),
                "ni_1s_mean": round(float(mean(r["navigation_index_1s"] for r in rs)), 4),
                "late_abs_bearing_deg": [r["late_abs_bearing_deg"] for r in sorted(rs, key=lambda x: x["seed"])],
                "late_abs_bearing_lt45": sum(r["late_abs_bearing_deg"] < 45.0 for r in rs),
                "cast_spikes_lr": [(r["cast_spikes"]["left"], r["cast_spikes"]["right"]) for r in sorted(rs, key=lambda x: x["seed"])],
                "turns_per_min": round(float(sum(len(r["turns"]) for r in rs) / (sum(r["duration_s"] for r in rs) / 60.0)), 2),
            }
    return {
        "step39_gates": {
            "H1_ni_1s_mean": h1,
            "H1_n": len(chem),
            "H1_pass": (h1 > 0.15) if h1 is not None else None,
            "P1_gate_beats_off": p1,
            "P1_pairs": len(paired),
            "P1_pass": (p1 >= 5) if len(paired) == 6 else None,
            "L1_late_bearing_lt45": l1,
            "L1_angled": len(angled),
            "L1_pass": (l1 >= 9) if len(angled) == 12 else None,
            "all_pass": (h1 > 0.15 and p1 >= 5 and l1 >= 9) if complete else None,
        },
        "per_bearing_s0_3": per_bearing_s0_3,
        "by_bearing_summary": by_bearing,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidate-id", required=True)
    parser.add_argument("--override", help="JSON string or path to JSON parameter patch / candidate file")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--assays", nargs="+", default=["crawl", "touch_v5"], choices=ALL_ASSAYS)
    parser.add_argument("--crawl-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--touch-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    parser.add_argument("--chemo-seeds", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--gate-off-seeds", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--save-crawl-traces", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    workers = validate_workers(args.workers)
    out_dir = m4.validate_output_dir(args.out_dir)

    if "crawl" in args.assays:
        crawl_seeds = m4.validate_seeds(args.crawl_seeds)
    else:
        crawl_seeds = ()
    if "touch_v5" in args.assays:
        touch_seeds = m4.validate_seeds(args.touch_seeds)
    else:
        touch_seeds = ()
    if "chemotaxis" in args.assays:
        chemo_seeds = m4.validate_seeds(args.chemo_seeds)
    else:
        chemo_seeds = ()
    if "gate_off" in args.assays:
        gate_off_seeds = m4.validate_seeds(args.gate_off_seeds)
    else:
        gate_off_seeds = ()

    patch = load_overrides(args.override)
    params, meta = build_candidate_params(patch)
    research_baseline.verify_fit(meta["fit"])

    jobs = build_jobs(
        params,
        assays=args.assays,
        crawl_seeds=crawl_seeds,
        touch_seeds=touch_seeds,
        chemo_seeds=chemo_seeds,
        gate_off_seeds=gate_off_seeds,
        save_crawl_traces=args.save_crawl_traces,
        out_dir=out_dir,
    )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry_run",
                    "candidate_id": args.candidate_id,
                    "out_dir": str(out_dir),
                    "workers": workers,
                    "assays": list(args.assays),
                    "job_count": len(jobs),
                    "job_ids": [jid for jid, _, _ in jobs],
                    "meta": meta,
                },
                indent=2,
            )
        )
        return 0

    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("PYTHONHASHSEED=0 is required for deterministic execution")

    out_dir.mkdir(parents=True, exist_ok=True)
    jobs_dir = out_dir / "jobs"
    jobs_dir.mkdir(parents=True, exist_ok=True)

    config_path = out_dir / "candidate_config.json"
    config_payload = {
        "candidate_id": args.candidate_id,
        "parameters": params,
        "meta": meta,
    }
    config_path.write_text(json.dumps(config_payload, indent=2) + "\n", encoding="utf-8")

    results_by_id: dict[str, dict[str, Any]] = {}
    pending_jobs: list[tuple[str, str, Any]] = []
    for jid, kind, payload in jobs:
        jpath = jobs_dir / f"{jid}.json"
        if jpath.exists():
            results_by_id[jid] = json.loads(jpath.read_text(encoding="utf-8"))
        else:
            pending_jobs.append((jid, kind, payload))

    if pending_jobs:
        with ProcessPoolExecutor(
            max_workers=workers,
            initializer=_setup_worker,
            initargs=(meta["fit"], params["bg_hz"], params["bg_mv"], params["pdm_input_gain"]),
        ) as pool:
            fut_map = {
                pool.submit(_run_job, (kind, payload)): (jid, kind)
                for jid, kind, payload in pending_jobs
            }
            for fut in as_completed(fut_map):
                jid, kind = fut_map[fut]
                row = fut.result()
                results_by_id[jid] = row
                tmp = jobs_dir / f"{jid}.tmp"
                tmp.write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
                tmp.replace(jobs_dir / f"{jid}.json")
                print(f"[done] {jid} ({kind})", flush=True)

    crawl_rows = [results_by_id[jid] for jid, kind, _ in jobs if kind == "crawl"]
    touch_rows = [results_by_id[jid] for jid, kind, _ in jobs if kind == "touch_v5"]
    chemo_rows = [results_by_id[jid] for jid, kind, _ in jobs if kind == "chemotaxis"]
    gate_off_rows = [results_by_id[jid] for jid, kind, _ in jobs if kind == "gate_off"]

    summary: dict[str, Any] = {
        "candidate_id": args.candidate_id,
        "meta": meta,
        "workers": workers,
        "assays": list(args.assays),
    }
    if crawl_rows:
        summary["crawl"] = summarize_crawl(crawl_rows)
        (out_dir / "crawl.json").write_text(
            json.dumps({"fit": meta["fit"], "parameters": params, "summary": summary["crawl"]["summary"], "runs": crawl_rows}, indent=2) + "\n",
            encoding="utf-8",
        )
    if touch_rows:
        summary["touch_v5"] = summarize_touch(touch_rows)
        (out_dir / "touch_v5.json").write_text(
            json.dumps({"fit": meta["fit"], "parameters": params, "summary": summary["touch_v5"]["summary"], "runs": touch_rows}, indent=2) + "\n",
            encoding="utf-8",
        )
    if chemo_rows or gate_off_rows:
        summary["chemotaxis"] = summarize_chemotaxis(chemo_rows, gate_off_rows)
        (out_dir / "chemotaxis.json").write_text(
            json.dumps(
                {
                    "fit": meta["fit"],
                    "parameters": params,
                    "summary": summary["chemotaxis"],
                    "runs": chemo_rows,
                    "gate_off_runs": gate_off_rows,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    from oraclarva.determinism import pin_hash_seed  # noqa: PLC0415

    pin_hash_seed()
    raise SystemExit(main())
