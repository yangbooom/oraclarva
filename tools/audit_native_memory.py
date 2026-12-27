"""Read-only independent audit of native memory results. No training or movement."""
from collections import defaultdict
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
from statistics import mean
import tempfile
from types import SimpleNamespace

import numpy as np

import track_d_controls as d
from export_mobile_brain import export_channels, export_graph

ARMS = ("intact", "shuffle1", "shuffle2", "shuffle3")
KINDS = ("paired", "unpaired", "learning_off")
GROUPS = ("A+", "B+")
ROOT = d.STEP.parent/"equal_memory98"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(trials, off):
    values = {(x["group"], x["odor"], x["sign"]): x["displacement_y_um"] for x in trials}
    grid = set(itertools.product(GROUPS, "AB", (-1, 1)))
    if len(trials) != 8 or set(values) != grid or not all(map(math.isfinite, values.values())):
        raise ValueError("missing, duplicate or invalid probe")
    if off and any(values["A+", o, s] != values["B+", o, s] for o in "AB" for s in (-1, 1)):
        raise ValueError("divergent off-group movements")
    score = {}
    for odor, first, second in (("A", "A+", "B+"), ("B", "B+", "A+")):
        positive = values[first, odor, 1] - values[first, odor, -1]
        negative = values[second, odor, 1] - values[second, odor, -1]
        score[odor] = positive - negative
    score["reciprocal_um"] = (score["A"]+score["B"])*.5
    return score


def audit():
    ref, ctx, labels = d.load_reference()
    d.cond._setup(d.ROOT/ref["fit"], d.ETA, da_threshold=d.THRESHOLD)
    baseline = sha(d.STEP), sha(d.ROOT/ref["fit"])
    scores, channels, graphs, changes = {}, {}, {}, defaultdict(list)
    expected = {ROOT/a/k/f"{s}.json" for a, k, s in itertools.product(ARMS, KINDS, range(6))}
    if set(ROOT.glob("*/*/*.json")) != expected:
        raise ValueError("unexpected file panel")
    for path in sorted(expected):
        a, k, filename = path.relative_to(ROOT).parts
        s = int(Path(filename).stem)
        r = json.loads(path.read_text())
        if (r["arm"], r["condition"], r["seed"], r["step98"], r["fit"]) != (a, k, s, *baseline):
            raise ValueError(f"metadata mismatch {path}")
        score = evaluate(r["trials"], k == "learning_off")
        if score != r["score"]:
            raise ValueError(f"score mismatch {path}")
        scores[a, s, k] = score["reciprocal_um"]
        if set(r["changed_weights"]) != set(GROUPS):
            raise ValueError("missing change count")
        for count in r["changed_weights"].values():
            if type(count) is not int or count < 0 or (count == 0) != (k == "learning_off"):
                raise ValueError("unexpected weight changes")
            changes[a, k].append(count)
        for t in r["trials"]:
            if channels.setdefault((s, t["odor"]), t["channels"]) != t["channels"]:
                raise ValueError("unmatched channels across graphs")
            if graphs.setdefault((a, s, k, t["group"]), t["graph"]) != t["graph"]:
                raise ValueError("graph changed across probes")
    for s, k, group in itertools.product(range(6), KINDS, GROUPS):
        if len({graphs[a, s, k, group] for a in ARMS}) != 4:
            raise ValueError("duplicate graph across arms")
    if len(set(graphs.values())) != 120 or len(set(channels.values())) != 12:
        raise ValueError("unexpected duplicate hashes")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for s, odor in itertools.product(range(6), "AB"):
            ids = d.cond._S["odor_"+odor.lower()]
            sides = [sorted(int(i) for i in ids if labels[i] % 4 == side) for side in (1, 2)]
            if list(map(len, sides)) != [3, 3] or len(set(sides[0]+sides[1])) != 6:
                raise ValueError("incorrect ORN membership")
            ch = SimpleNamespace(state=dict(zip(("odor_left", "odor_right"), sides)), groups=ctx.groups)
            export_channels(tmp/"brain.orn", ch, d.crawl.nav.steering_groups(ctx), ref["parameters"], s)
            if sha(tmp/"brain.orn") != channels[s, odor]:
                raise ValueError("incorrect receptor or channel mapping")
        for a in ARMS:
            trial = ctx if a == "intact" else d.shuffled_context(ctx, labels, a)
            for s in range(6):
                source = (d.ROOT/"data/local/research98"/f"seed{s}" if a == "intact" else
                          d.STEP.parent/("track_d_native98" if a == "shuffle1" else
                                         "track_d_native98_shuffles23")/a/f"seed{s}"/"bundle")
                export_graph(tmp/"brain.olb", trial.network(s), trial.background_hz, trial.background_mv, s)
                ids = {sha(tmp/"brain.olb"), sha(source/"brain.olb"),
                       *(graphs[a, s, "learning_off", g] for g in GROUPS)}
                if len(ids) != 1:
                    raise ValueError(f"incorrect off graph {a} {s}")
    result = {}
    for a in ARMS:
        paired = [scores[a, s, "paired"] for s in range(6)]
        gap = [v-scores[a, s, "unpaired"] for s, v in enumerate(paired)]
        result[a] = dict(positive=[sum(x > 0 for x in series) for series in (paired, gap)],
                         means=list(map(mean, (paired, gap))),
                         passed=all(sum(x > 0 for x in series) >= 5 and mean(series) > 0
                                    for series in (paired, gap)),
                         change_ranges={k: [min(changes[a, k]), max(changes[a, k])] for k in KINDS})
    return dict(files=len(expected), movements=len(expected)*8, channels=len(channels),
                distinct_graph_hashes=len(set(graphs.values())), scores=result)


if __name__ == "__main__":
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("set PYTHONHASHSEED=0")
    print(json.dumps(audit(), indent=2))
