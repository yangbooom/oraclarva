"""Fixed Step 98 C++ controls, with a separate two-worker restricted-shuffle extension."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import numpy as np

import check_native_research as native
import track_d_controls as d
from export_mobile_brain import export_channels, export_graph
from export_research_bundle import seal, verify

ARMS = ("shuffle1", "lesion:PDM-DN")
EXTENSION = ("shuffle2", "shuffle3")
N = 120000
DEST = d.STEP.parent / "track_d_native98"


def extract(trace):
    if trace.ndim != 2 or trace.shape[1] != 46 or not len(trace) or not np.isfinite(trace).all():
        raise ValueError("invalid trajectory")
    if not np.isin(trace[:, 39:], (0, 1)).all():
        raise ValueError("invalid event channel")
    xyz = trace[:, :39].reshape(-1, 13, 3)
    xy = xyz[:, :, :2]*1e6
    lengths = np.linalg.norm(np.diff(xyz, axis=1), axis=2)*1e6
    center = xy.mean(axis=1)
    axis = xy[:, 6] - xy[:, -1]
    heading = np.degrees(np.unwrap(np.arctan2(axis[:, 1], axis[:, 0])))
    arrays = {key: value[::10].astype(np.float32) for key, value in
              dict(lengths_um=lengths, center_um=center, heading_deg=heading, nodes_um=xy).items()}
    for i, key in enumerate([f"spikes_A{k}" for k in range(1, 7)]+["casts"]):
        arrays[key] = np.flatnonzero(trace[:, 39+i])
    return arrays, lengths, center, heading


def require_pair(results):
    if len(results) != 2 or any(r["steps"] != N or not r["exact"] for r in results):
        raise ValueError("both 120 s Python controls must match before extending the panel")


def metrics(seed, initial, arrays, lengths, center, heading):
    spikes = {s: arrays["spikes_"+s].tolist() for s in d.crawl.SEGS}
    casts = arrays["casts"].tolist()
    cycles, reasons = d.crawl.interval_audit(spikes)
    axis = initial[6] - initial[-1]
    before = np.degrees(np.arctan2(axis[1], axis[0]))
    motion = d.crawl.full_motion(np.vstack((initial.mean(0), center)), np.r_[before, heading], cycles)

    def read(seq):
        return d.crawl.cycle_metrics(seq, lengths, center, spikes)

    mask = [any(a <= t < b for t in casts) for a, b in cycles]
    thirds = [read([c for c in cycles if lo <= c[0] < lo+40000]) for lo in range(0, N, 40000)]
    return dict(seed=seed, sign_seed=seed, full_motion=motion, all_cycles=read(cycles),
                straight_cycles=read([c for c, cast in zip(cycles, mask) if not cast]),
                cast_cycles=read([c for c, cast in zip(cycles, mask) if cast]),
                stride_by_third_um=[x["stride_um"] if x else None for x in thirds],
                rejected_intervals=sum(reasons.values()), rejection_reasons=reasons,
                a6_spikes_per_cycle=round(len(spikes["A6"])/max(1, len(spikes["A5"])), 2),
                a27h_spikes={s: len(v) for s, v in spikes.items()}, cast_spikes=len(casts),
                cast_bouts_per_min=(1+int((np.diff(casts) > 2000).sum()))/2 if casts else 0.,
                net_heading_change_deg=round(float(heading[-1]-heading[0]), 1),
                heading_path_5s_deg=round(float(np.abs(np.diff(heading[::5000])).sum()), 1),
                net_um=round(float(np.linalg.norm(center[-1]-center[0])), 1),
                path_1s_um=round(float(np.linalg.norm(np.diff(center[::1000], axis=0), axis=1).sum()), 1))


def bundle(folder, ref, ctx, labels, arm, seed):
    source = d.ROOT / f"data/local/research98/seed{seed}"
    spec = verify(source)
    if spec["seed"] != seed:
        raise ValueError("wrong bundle seed")
    trial, steer, net = d.controlled_context(ctx, arm, seed, labels, d.crawl.nav.steering_groups(ctx))
    folder.mkdir()
    for name in spec["files"]:
        if name not in ("brain.olb", "brain.orn"):
            shutil.copyfile(source/name, folder/name)
    export_graph(folder/"brain.olb", net, trial.background_hz, trial.background_mv, seed)
    export_channels(folder/"brain.orn", trial, steer, ref["parameters"], seed)
    seal(folder, seed, [p.name for p in folder.iterdir()])
    return verify(folder)


def run(exe, ref, ctx, labels, arm, seed, dest):
    final = dest/arm.replace(":", "_")/f"seed{seed}"
    final.parent.mkdir(parents=True, exist_ok=True)
    if final.exists():
        raise FileExistsError(final)
    with TemporaryDirectory(dir=final.parent) as tmp:
        folder = Path(tmp)
        spec = bundle(folder/"bundle", ref, ctx, labels, arm, seed)
        raw = subprocess.check_output([exe, folder/"bundle", str(N)])
        trace = np.frombuffer(raw, dtype=np.float64).reshape(N, 46)
        arrays, lengths, center, heading = extract(trace)
        body, _ = d.crawl.nav.make_larva(dict(ref["parameters"], seed=seed))
        initial = body.body.mujoco.node_positions_m()[:, :2]*1e6
        row = metrics(seed, initial, arrays, lengths, center, heading)
        out = folder/f"seed{seed}.npz"
        np.savez_compressed(out, **arrays)
        residual = d.check_trace(row, out)
        result = dict(arm=arm, run=row, bundle=spec, trace_sha256=d.digest(out),
                      step98_sha256=d.digest(d.STEP), speed_residual_um_s=residual)
        if seed == 0 and arm in ARMS:
            original = d.trial_folder("crawl", arm, 0)
            expected, = d.read_reports(arm, "crawl", [0])
            with np.load(original/"seed0.npz") as z:
                parity = native.compare_trace(trace, z)
                parity["array_mismatches"] = [k for k in z.files if not np.array_equal(z[k], arrays[k])]
            parity["metric_mismatches"] = [k for k in expected if expected[k] != row.get(k)]
            result.update(parity=parity, python_sha256=d.digest(original/"seed0.npz"))
            print(arm, parity, flush=True)
        (folder/"result.json").write_text(json.dumps(result, indent=2))
        folder.rename(final)
        print(arm, seed, row["full_motion"], flush=True)
        return result


def verify_panel(dest, ref, arms=ARMS):
    """Validate archived outputs and derive the paired scores without advancing time."""
    results = {}
    for arm in arms:
        rows = []
        for seed in range(6):
            folder = dest/arm.replace(":", "_")/f"seed{seed}"
            result = json.loads((folder/"result.json").read_text())
            trace = folder/f"seed{seed}.npz"
            row = result["run"]
            spec = verify(folder/"bundle")
            if (result["arm"] != arm or row["seed"] != seed or row["sign_seed"] != seed
                    or result["step98_sha256"] != d.digest(d.STEP)
                    or spec != result["bundle"] or spec["seed"] != seed
                    or d.digest(trace) != result["trace_sha256"]
                    or d.check_trace(row, trace) != result["speed_residual_um_s"]):
                raise ValueError(f"incompatible saved result {folder}")
            if seed == 0 and arm in ARMS:
                original = d.trial_folder("crawl", arm, 0)/"seed0.npz"
                expected, = d.read_reports(arm, "crawl", [0])
                with np.load(original) as old, np.load(trace) as new:
                    if (result["python_sha256"] != d.digest(original) or row != expected
                            or set(old.files) != set(new.files)
                            or any(not np.array_equal(old[k], new[k]) for k in old.files)):
                        raise ValueError("seed 0 archive mismatch")
            rows.append(row)
        results[arm] = d.compare_crawl(ref["runs"], rows)
    if results != json.loads((dest/"comparison.json").read_text()):
        raise ValueError("saved score mismatch")
    return results


def verify_combined(dest, ref, ctx, labels):
    """Re-encode the inputs, never the dynamics. Check every stored bundle byte."""
    combined = {}
    for folder, arms in ((DEST, ARMS), (dest, EXTENSION)):
        combined.update(verify_panel(folder, ref, arms))
        for arm in arms:
            for seed in range(6):
                source = folder/arm.replace(":", "_")/f"seed{seed}"/"bundle"
                with TemporaryDirectory() as tmp:
                    fresh = bundle(Path(tmp)/"bundle", ref, ctx, labels, arm, seed)
                    if verify(source) != fresh:
                        raise ValueError(f"re-encoded input mismatch for {source}")
    for seed in range(6):
        sources = [root/arm/f"seed{seed}"/"bundle" for root, arm in
                   ((DEST, "shuffle1"), (dest, "shuffle2"), (dest, "shuffle3"))]
        hashes = [verify(source)["files"] for source in sources]
        if len({spec["brain.olb"] for spec in hashes}) != 3:
            raise ValueError("duplicated shuffle matrices")
        if any({k: v for k, v in spec.items() if k != "brain.olb"} !=
               {k: v for k, v in hashes[0].items() if k != "brain.olb"} for spec in hashes[1:]):
            raise ValueError("non-graph inputs changed between shuffles")
    return combined


def extension(dest, ref, ctx, labels):
    """One serial queue per new graph. Never regenerate the existing controls."""
    verify_panel(DEST, ref)
    dest.mkdir(parents=True)
    with TemporaryDirectory() as tmp:
        exe = native.build(Path(tmp))

        def panel(arm):
            rows = [run(exe, ref, ctx, labels, arm, seed, dest)["run"] for seed in range(6)]
            return arm, d.compare_crawl(ref["runs"], rows)

        with ThreadPoolExecutor(max_workers=2) as pool:
            scores = dict(pool.map(panel, EXTENSION))
    with (dest/"comparison.json").open("x") as out:
        json.dump(scores, out, indent=2)
    print(verify_panel(dest, ref, EXTENSION))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--verify", action="store_true")
    modes.add_argument("--extend", action="store_true")
    modes.add_argument("--verify-extension", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    default = DEST.with_name("track_d_native98_shuffles23") if args.extend or args.verify_extension else DEST
    dest = (args.output or default).resolve()
    if (d.ROOT/"data/local").resolve() not in dest.parents:
        raise ValueError("expected a new local output directory")
    ref, ctx, labels = d.load_reference()
    if args.extend:
        extension(dest, ref, ctx, labels)
        return
    if args.verify_extension:
        print(json.dumps(verify_combined(dest, ref, ctx, labels), indent=2))
        return
    if args.verify:
        print(json.dumps(verify_panel(dest, ref), indent=2))
        return
    dest.mkdir(parents=True)
    with TemporaryDirectory() as tmp:
        exe = native.build(Path(tmp))
        results = {arm: [run(exe, ref, ctx, labels, arm, 0, dest)] for arm in ARMS}
        require_pair([results[a][0]["parity"] for a in ARMS])
        for seed in range(1, 6):
            for arm in ARMS:
                results[arm].append(run(exe, ref, ctx, labels, arm, seed, dest))
    scores = {arm: d.compare_crawl(ref["runs"], [r["run"] for r in rr]) for arm, rr in results.items()}
    (dest/"comparison.json").write_text(json.dumps(scores, indent=2))
    print(scores)


if __name__ == "__main__":
    main()
