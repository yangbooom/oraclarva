"""Export Step 98 conditioning inputs, then independently train and compare one host case."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import tarfile
from types import SimpleNamespace

import numpy as np

from export_mobile_brain import DEFAULT, LOCAL, ROOT, export_channels, export_graph
from oraclarva.brain_sim import BrainStepper

CONDITIONS = ("paired", "learning_off", "fictive_punishment", "unpaired")
GROUPS = ("kc", "mbon", "dan", "odor_a", "odor_b", "sugar", "punish")


def write_config(path, spec, seed, group, training, neurons):
    if (seed not in range(6) or group not in ("A+", "B+") or training not in CONDITIONS
            or spec["eta"] != .002 or spec["da_threshold"] != 8.):
        raise ValueError("expected a Step 98 conditioning protocol")
    lines = [f"OLTRAIN1 {neurons} {seed} {group} {training} 0.002 8"]
    for key in GROUPS:
        ids = np.asarray(spec[key])
        if (ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu" or ids.min() < 0
                or ids.max() >= neurons or np.unique(ids).size != ids.size):
            raise ValueError(f"invalid {key} indices")
        lines.append(" ".join(map(str, [ids.size, *ids])))
    modulation = np.asarray(spec["modulation"])
    if (modulation.shape != (len(spec["dan"]), len(spec["mbon"]))
            or not np.all((modulation >= 0) & (modulation <= 1))):
        raise ValueError("invalid modulation matrix")
    lines.extend(" ".join(format(x, ".17g") for x in row) for row in modulation)
    path.write_text("\n".join(lines)+"\n", encoding="ascii")


def build(directory, *, android_debug_syntax=False):
    exe = directory/"conditioning_probe"
    flags = (["-D__ANDROID__", "-DORACLARVA_MUJOCO_PROBE", "-DORACLARVA_MATCHED_DEBUG"]
             if android_debug_syntax else [])
    subprocess.run(["c++", "-std=c++17", "-O3", "-ffp-contract=off", "-Wall", "-Wextra",
                    "-Werror", *flags, *(ROOT/f"native/{s}.cpp" for s in
                                 ("mobile_brain", "mobile_plasticity", "mobile_conditioning_probe")),
                    "-o", exe], check=True)
    return exe


def compare(raw, expected):
    if len(raw) != sum(x.nbytes for x in expected.values()):
        raise ValueError("wrong native output length")
    offset, differences = 0, {}
    digest = hashlib.sha256()
    for name, x in expected.items():
        got = np.frombuffer(raw, dtype=x.dtype, count=x.size, offset=offset).reshape(x.shape)
        digest.update(x.tobytes())
        offset += x.nbytes
        if not np.isfinite(got).all() or not np.isfinite(x).all():
            raise ValueError(f"non-finite value in {name}")
        if got.tobytes() != x.tobytes():
            mismatch = got.view(np.uint8).reshape(-1,x.itemsize) != np.ascontiguousarray(x).view(np.uint8).reshape(-1,x.itemsize)
            index = np.unravel_index(np.flatnonzero(mismatch.any(axis=1))[0], x.shape)
            differences[name] = dict(index=list(map(int,index)), native=got[index].item(),
                                     python=x[index].item(), count=int(mismatch.any(axis=1).sum()))
    return dict(exact=not differences, differences=differences, python_sha256=digest.hexdigest(),
                native_sha256=hashlib.sha256(raw).hexdigest(), fields=len(expected))


def prepare(directory, seed, group, training):
    from run_track_b import learned, research_baseline, setup
    source = json.loads(DEFAULT.read_text())
    p = source["parameters"]
    fit = ROOT/source["fit"]
    research_baseline.verify_fit(fit)
    if research_baseline.compare(p):
        raise ValueError("different Step 98 reference")
    setup(fit, p)
    ctx, spec = learned._C["ctx"], learned.cond._S
    graph = ctx.network(seed)
    if (not np.array_equal(ctx.background_hz, spec["bg"]["background_hz"])
            or ctx.background_mv != spec["bg"]["background_weight_mv"]):
        raise ValueError("different conditioning and probe background inputs")
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError("choose an empty directory separate from research bundles")
    write_config(directory/"training.cfg", spec, seed, group, training, len(graph.skids))
    export_graph(directory/"brain.olb", graph, ctx.background_hz, ctx.background_mv, seed)
    channels = SimpleNamespace(state={"odor_left": learned._C["a_left"],
                                      "odor_right": learned._C["a_right"]}, groups=ctx.groups)
    export_channels(directory/"brain.orn", channels, learned._C["steer"], p, seed)
    # Use the same annotation and ordering convention as the original odor A probe.
    with tarfile.open(ctx.fit.SNAPSHOT) as archive:
        annotations = json.load(archive.extractfile("annotations_for_skeletons.json"))
    sides = {}
    for side in ("left", "right"):
        ids = set(ctx.state["base"].ids(ctx.fit._members(annotations, "mw "+side)))
        sides["odor_"+side] = [int(i) for i in spec["odor_b"] if i in ids]
    if any(len(group)!=3 for group in sides.values()) or len(set(sum(sides.values(), [])))!=6:
        raise ValueError("expected three distinct odor B ORNs per side")
    export_channels(directory/"brain_b.orn", SimpleNamespace(state=sides, groups=ctx.groups),
                    learned._C["steer"], p, seed)
    files = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in directory.iterdir()}
    metadata = dict(schema="OLTRAIN1", seed=seed, group=group, training=training, files=files,
                    neurons=len(graph.skids), populations={k:len(spec[k]) for k in GROUPS},
                    reference_sha256=hashlib.sha256(DEFAULT.read_bytes()).hexdigest(),
                    fit_sha256=hashlib.sha256(fit.read_bytes()).hexdigest())
    (directory/"training.json").write_text(json.dumps(metadata,indent=2)+"\n")
    return metadata, graph, ctx, spec, learned.cond


def oracle(graph, ctx, spec, cond, seed, group, training, matched=None):
    a, b = spec["odor_a"], spec["odor_b"]
    x, y = (a,b) if group=="A+" else (b,a)
    if matched is None:
        plastic, stripped = cond.train(graph, x, y, training, seed)
        trained = plastic.bake(stripped)
        km = plastic.km.copy()
    else:
        from track_d_controls import train_memory
        trained, _ = train_memory(graph, ctx, spec, seed, group, training,
                                  second=matched.endswith("second"), match_draws=True,
                                  omit_sugar=matched.startswith("omit"))
        km = trained.weights[spec["kc"]][:, spec["mbon"]].toarray()
    brain = BrainStepper(trained, seed=seed, background_hz=ctx.background_hz,
                         background_weight_mv=ctx.background_mv)
    expected = {"km": km}
    for step, ids in enumerate((a, (), b, ())):
        counts = brain.advance(100., {int(i):150. for i in ids})
        for name, value in zip(("counts","voltage","conductance","refractory","ring","background_next"),
                               (counts,*brain.state[:5]), strict=True):
            expected[f"{(step+1)*100}ms/{name}"] = value.copy()
    return expected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, required=True, choices=range(6))
    parser.add_argument("--group", required=True, choices=("A+","B+"))
    parser.add_argument("--training", required=True, choices=CONDITIONS)
    parser.add_argument("--export-only", action="store_true", help="inspect the initial matrix without training")
    parser.add_argument("--matched", choices=("matched-first", "matched-second", "omit-first", "omit-second"),
                        help="Host-only 10 s paired schedule with sugar draws reserved in both windows")
    args = parser.parse_args()
    if args.matched and (args.training != "paired" or args.export_only):
        parser.error("--matched requires paired training without --export-only")
    directory = args.directory.resolve()
    if os.environ.get("PYTHONHASHSEED") != "0" or LOCAL.resolve() not in directory.parents:
        parser.error("set PYTHONHASHSEED=0 and choose a new directory under data/local/")
    case = args.seed, args.group, args.training
    metadata, graph, ctx, spec, cond = prepare(directory, *case)
    with tempfile.TemporaryDirectory() as tmp:
        exe = build(Path(tmp))
        initial = graph.weights[spec["kc"]][:,spec["mbon"]].toarray()
        report = compare(subprocess.check_output([exe,directory,"--inspect"]), {"km":initial})
        phase = "initial"
        if report["exact"] and not args.export_only:
            phase = "trained"
            flags = ["--"+args.matched] if args.matched else []
            raw = subprocess.check_output([exe,directory,*flags])
            expected = oracle(graph,ctx,spec,cond,*case,matched=args.matched)
            report = compare(raw, expected)
            report["changed_weights"] = int(np.count_nonzero(expected["km"] != initial))
            report["increased_weights"] = int(np.count_nonzero(expected["km"] > initial))
    if args.matched:
        report["matched_schedule"] = args.matched
    report.update(phase=phase, matrix_shape=list(initial.shape), case=metadata)
    result = json.dumps(report, indent=2)
    (directory/"comparison.json").write_text(result+"\n")
    print(result)
    if not report["exact"] or report.get("increased_weights",0):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
