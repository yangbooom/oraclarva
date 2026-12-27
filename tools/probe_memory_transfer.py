"""Step 98 memory transfer under matched, open-loop bilateral odor histories."""
import argparse
import json
import os
from statistics import mean
import tarfile
from types import SimpleNamespace

import numpy as np

from run_track_b import ROOT, learned, research_baseline, setup


def intensity(ms):
    return .5 + .0001 * max(0, 1000 - abs(ms - 1999))


def square_rates(ms, ids, rate=150., width=2000):
    return {int(i):rate for i in ids} if 1000 <= ms < 1000+width else {}


def contrast(rows, key, direction):
    pairs = {(r["seed"], r["group"]): r[key] for r in rows}
    expected = {(s, g) for s in range(6) for g in ("A+", "B+")}
    if len(pairs) != len(rows) or set(pairs) != expected:
        raise ValueError("Incomplete or duplicate training trials")
    delta = [pairs[s, "A+"] - pairs[s, "B+"] for s in range(6)]
    count = sum(direction * value > 0 for value in delta)
    return dict(delta=delta, mean=mean(delta), expected=count,
                passed=count >= 5 and direction * mean(delta) > 0)


def readout(seed, group, condition, params, groups, *, square=False, odor="A"):
    ctx = learned._C["ctx"]
    state = learned.cond._S
    x, y = state["odor_a"], state["odor_b"]
    if group == "B+":
        x, y = y, x
    plastic, stripped = learned.cond.train(ctx.network(seed), x, y, condition, seed)
    return read_snapshot(seed, group, condition, params, groups, plastic.bake(stripped), square=square, odor=odor)


def read_snapshot(seed, group, condition, params, groups, network, *, square=False, odor="A", receptors=None, kc_counts=None, indexed=False, blank=False, group_ms=None, duration_ms=4000, pulse=(150.,2000)):
    ctx = learned._C["ctx"]
    loop = learned.nav.BrainLoop(ctx, seed, learned._C["steer"], params["orn_max_hz"], (),
                                 params["transducer_hz"], params["transducer_kw"])
    loop.brain = learned.BrainStepper(network, seed=seed,
                                     background_hz=ctx.background_hz, background_weight_mv=ctx.background_mv)
    if indexed:
        loop.brain.enable_indexed_retrieval()
    if odor == "B" and not square and receptors is None:
        raise ValueError("A dynamic odor B probe needs explicit B receptors")
    loop.left_orn, loop.right_orn = receptors if receptors is not None else (learned._C["a_left"], learned._C["a_right"])
    if square and not blank:
        loop.extra_rates = lambda t: square_rates(round(1000*t), learned.cond._S["odor_"+odor.lower()], *pulse)
    bins = []
    before = loop.brain.total_counts.copy()
    if duration_ms < 4000 or duration_ms % 1000:
        raise ValueError("Expected at least four whole seconds")
    if group_ms is not None:
        if group_ms.shape != (duration_ms,len(groups)) or group_ms.dtype != np.int64:
            raise ValueError("Expected int64 group counts for the requested duration")
        idx = np.concatenate(list(groups.values()))
        offsets = np.r_[0,np.cumsum([len(v) for v in groups.values()])[:-1]]
        previous = np.zeros(len(groups),dtype=np.int64)
    for step in range(duration_ms):
        level = .5 if square or blank else intensity(step)
        loop.descending(step * .001, .001, SimpleNamespace(left_intensity=level, right_intensity=level))
        if group_ms is not None:
            now = np.add.reduceat(loop.brain.total_counts[idx],offsets)
            group_ms[step] = now - previous
            previous = now
        if step % 1000 == 999:
            counts = loop.brain.total_counts - before
            if kc_counts is not None and step in (1999, 2999):
                kc_counts += counts[learned.cond._S["kc"]]
            bins.append({name: float(counts[ids].mean()) for name, ids in groups.items()})
            before = loop.brain.total_counts.copy()
    values = {k: (bins[1][k] + bins[2][k]) / 2. for k in groups}
    values["valence"] = values["app"] - values["av"]
    return dict(seed=seed, group=group, condition=condition, bins_hz=bins, **values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--square", action="store_true")
    parser.add_argument("--odor", choices=("A", "B"), default="A")
    args = parser.parse_args()
    if args.odor == "B" and not args.square:
        parser.error("B probe requires --square")
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise RuntimeError("Set PYTHONHASHSEED=0")
    ref = research_baseline.baseline()
    research_baseline.verify_fit(ref["fit"])
    setup(ref["fit"], ref["parameters"])
    ctx, state = learned._C["ctx"], learned.cond._S
    with tarfile.open(ctx.fit.SNAPSHOT) as archive:
        annotations = json.load(archive.extractfile("annotations_for_skeletons.json"))
    groups = {name: ctx.state["base"].ids(ctx.fit._members(annotations, name))
              for name in ("CN-33", "MBON-m1")}
    groups.update(orn_left=learned._C["a_left"], orn_right=learned._C["a_right"], kc=state["kc"],
                  app=state["mbon"][state["app_local"]], av=state["mbon"][state["av_local"]])
    groups.update(learned._C["steer"])
    groups["PDM-DN"] = ctx.groups["PDM-DN"]
    assert all(len(ids) for ids in groups.values())
    out = ROOT / ("memory_square98" if args.square else "memory_transfer98")
    if args.odor == "B":
        out = ROOT / "memory_square_b98"
    out.mkdir(exist_ok=False)
    for condition, sign in [("learning_off", 0), ("paired", 1), ("fictive_punishment", -1)]:
        rows = []
        with (out / f"{condition}.jsonl").open("x") as stream:
            for s in range(6):
                for group in ("A+", "B+"):
                    row = readout(s, group, condition, ref["parameters"], groups, square=args.square, odor=args.odor)
                    rows.append(row)
                    print(json.dumps(row), file=stream, flush=True)
                if not sign and rows[-1]["bins_hz"] != rows[-2]["bins_hz"]:
                    raise ValueError("Plasticity-off mismatch")
        report = {name: contrast(rows, name, (sign if name == "valence" else -sign) * (1 if args.odor == "A" else -1))
                  for name in ("PDM-DN", "valence")} if sign else {"matched": True}
        print(condition, report, flush=True)
        (out/f"{condition}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
