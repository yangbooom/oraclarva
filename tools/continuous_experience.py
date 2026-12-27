"""One uninterrupted Step 98 brain and body for sensory training and movement."""
import argparse
import hashlib
import json
import os
from statistics import mean

import numpy as np

from run_track_b import ROOT, learned, research_baseline, setup

DEST = ROOT/"continuous98"


class Field:
    def __init__(self, sign):
        if sign not in (-1, 1):
            raise ValueError("Expected mirrored gradient")
        self.probe = learned.PlanarLinearField(baseline=.5, gradient_y_per_m=5000.*sign)

    def sample(self, point, time_s):
        return .5 if round(time_s*1000) < 18000 else self.probe.sample(point, time_s)

    def as_mapping(self):
        return dict(baseline=.5, switch_ms=18000, probe=self.probe.as_mapping())


def stimulus(ms, group, ids):
    if not 0 <= ms < 18000:
        return {}
    t = ms % 6000
    label = "a" if t < 2000 else "b" if 3000 <= t < 5000 else None
    if not label:
        return {}
    rates = {int(i):150. for i in ids["odor_"+label]}
    if group == label.upper()+"+":
        rates.update({int(i):150. for i in ids["sugar"]})
    return rates


def contrast(v):
    if set(v) != {(a,g,k) for a in (True,False) for g in ("A+","B+") for k in (-1,1)}:
        raise ValueError("Incomplete trial set")
    if not all(map(np.isfinite, v.values())):
        raise ValueError("Nonfinite movement")
    def toward(a,g):
        return v[a,g,1] - v[a,g,-1]
    on, off = (toward(a,"A+") - toward(a,"B+") for a in (True,False))
    return dict(on=on, off=off, corrected=on-off)


def trial(p, seed, group, learn, sign):
    state = learned.cond._S
    ctx = learned._C["ctx"]
    plastic = learned.cond.Plasticity(state["kc"], state["mbon"], state["dan"], state["modulation"],
                                      eta=.002, da_threshold=8., learn=learn)
    net = plastic.attach(ctx.network(seed))
    larva, bridges = learned.nav.make_larva(dict(p, seed=seed, duration_s=38.))
    loop = learned.nav.BrainLoop(ctx, seed, learned._C["steer"], p["orn_max_hz"], bridges,
                                 p["transducer_hz"], p["transducer_kw"])
    loop.left_orn, loop.right_orn = learned._C["a_left"], learned._C["a_right"]
    loop.brain = learned.BrainStepper(net, seed=seed, background_hz=ctx.background_hz,
                                      background_weight_mv=ctx.background_mv, plasticity=plastic)
    loop.extra_rates = lambda time: stimulus(round(time*1000), group, state)
    saved = {}
    def step(time, dt, sample):
        ms = round(time*1000)
        if ms == 18000:
            plastic.learn = False
            saved.update(y=larva._center(larva.body).y, km=plastic.km.copy(),
                         pose=np.array(larva.body.mujoco.node_positions_m()),
                         counts=loop.brain.total_counts.copy())
        return loop.descending(time, dt, sample)

    larva.run(Field(sign), posterior_touch=False, duration_s=38., record_trajectory_interval_s=None,
              descending_spike_source=step, steering_spike_source=loop.steering)
    if loop.brain.step != 380000 or not np.array_equal(plastic.km, saved["km"]):
        raise ValueError("Clock or frozen probe mismatch")
    changed = int(np.count_nonzero(saved["km"] != plastic.km_initial))
    if not learn and changed:
        raise ValueError("Weights changed in control")
    hashes = {k:hashlib.sha256(saved[k].tobytes()).hexdigest() for k in ("km","pose","counts")}
    y = larva._center(larva.body).y
    return dict(seed=seed, group=group, learn=learn, sign=sign, changed=changed,
                training=hashes, start_um=saved["y"]*1e6, delta_um=(y-saved["y"])*1e6,
                pdm=sum(loop.pdm_per_ms[18000:]))


def one(seed, run=False):
    root = DEST/str(seed)
    values = {}
    if run:
        ref = research_baseline.baseline()
        research_baseline.verify_fit(ref["fit"])
        setup(ref["fit"],ref["parameters"])
        root.mkdir(parents=True, exist_ok=True)
    for learn in (True,False):
        for group in ("A+","B+"):
            training = None
            for sign in (1,-1):
                path = root/f"{int(learn)}_{group}_{sign}.json"
                if run and not path.exists():
                    row = trial(ref["parameters"],seed,group,learn,sign)
                    temp = path.with_suffix(".tmp")
                    temp.write_text(json.dumps(row, indent=2))
                    temp.replace(path)
                    print(seed, learn, group, sign, row["changed"], row["delta_um"], flush=True)
                row = json.loads(path.read_text())
                if (row["seed"],row["learn"],row["group"],row["sign"]) != (seed,learn,group,sign):
                    raise ValueError(path)
                if not learn and row["changed"]:
                    raise ValueError("Invalid off condition")
                if training is not None and training != row["training"]:
                    raise ValueError("Pre-probe state differs")
                training = row["training"]
                values[learn,group,sign] = row["delta_um"]
    return contrast(values)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=range(6))
    args = parser.parse_args()
    if args.seed is not None:
        if os.environ.get("PYTHONHASHSEED") != "0":
            parser.error("Set PYTHONHASHSEED=0")
        print(one(args.seed, True))
    else:
        rows = [one(i) for i in range(6)]
        print(json.dumps(rows))
        for key in ("on","off","corrected"):
            v = [row[key] for row in rows]
            print(key, sum(x>0 for x in v), mean(v))
