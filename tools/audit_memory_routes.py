"""Inspect archived open-loop probes and Step 98 anatomy without simulating."""
import json
import tarfile

import track_d_controls as controls


def contrasts(rows, condition, keys):
    pairs = {(r["seed"], r["group"]): r for r in rows}
    if len(rows) != 12 or set(pairs) != {(s, g) for s in range(6) for g in ("A+", "B+")}:
        raise ValueError("missing or duplicate probe")
    for r in rows:
        bins = r["bins_hz"]
        if r["condition"] != condition or len(bins) != 4 or any(
                r[k] != (bins[1][k] + bins[2][k]) / 2 for k in keys):
            raise ValueError("invalid condition or bin mean")
        if condition == "learning_off" and bins != pairs[r["seed"], "B+"]["bins_hz"]:
            raise ValueError("unmatched learning-off probes")
    return {k: [pairs[s, "A+"][k] - pairs[s, "B+"][k] for s in range(6)] for k in keys}


def routes(graph, sources, targets, threshold):
    ends = set(targets)
    for i in sources:
        for j in graph[i:i+1].indices:
            if i == j or graph[i, j] < threshold:
                continue
            if j in ends:
                yield i, j
            for k in sorted(ends.intersection(graph[j:j+1].indices)):
                if k != i and k != j and graph[j, k] >= threshold:
                    yield i, j, k


def audit():
    folder = controls.ROOT / "data/local/l1em_public_connectome/runs/control/mujoco_v1/memory_transfer98"
    probes = {}
    for arm in ("paired", "learning_off", "fictive_punishment"):
        rows = [json.loads(line) for line in (folder / f"{arm}.jsonl").read_text().splitlines()]
        probes[arm] = contrasts(rows, arm, ["CN-33", "MBON-m1", "PDM-DN", "left", "right"])
    _, ctx, _ = controls.load_reference()
    nets = [ctx.network(s) for s in range(6)]
    n = nets[0]
    with tarfile.open(ctx.fit.SNAPSHOT) as archive:
        annotations = json.load(archive.extractfile("annotations_for_skeletons.json"))
    metadata = {r["skid"]: r for r in json.loads(ctx.fit.COMPILED.read_text())["neurons"]}
    groups = {name: n.ids(ctx.fit._members(annotations, name))
              for name in ("CN-33", "MBON-m1", "MBON-e1", "MBON-e2", "MBON-i1", "MBON-h1")}
    targets = {"PDM-DN": ctx.groups["PDM-DN"], **controls.crawl.nav.steering_groups(ctx)}
    nodes = {}

    def node(i):
        skid = n.skids[i]
        if skid not in nodes:
            r = metadata[skid]
            nodes[skid] = dict(name=r["name"], evidence=r["sign_evidence"], fast_sign=r["fast_sign"],
                               fitted=bool(i in ctx.state["free_idx"]),
                               signs=[int(net.signs[i]) for net in nets])
        return skid

    sources = {key: groups[key] for key in ("CN-33", "MBON-m1")}
    paths = []
    for name, ids in groups.items():
        for i in ids:
            node(i)
        for end, dest in (targets if name in sources else sources).items():
            for path in routes(n.contacts, ids, dest, 1):
                if name not in sources and len(path) != 2:
                    continue
                edges = list(zip(path, path[1:]))
                paths.append(dict(source=name, target=end, cells=list(map(node, path)),
                                  contacts=[int(n.contacts[i, j]) for i, j in edges],
                                  signs=[[int(net.weights[i, j] > 0) - int(net.weights[i, j] < 0)
                                          for i, j in edges] for net in nets]))
    strong = {}
    for name in sources:
        eligible = [p for p in paths if p["source"] == name and p["target"] in ("left", "right")
                    and len(p["cells"]) == 3 and min(p["contacts"]) >= 3]
        annotated = [p["cells"] for p in eligible if all(
            nodes[k]["fast_sign"] in (-1, 1) and not nodes[k]["fitted"] for k in p["cells"][:-1])]
        strong[name] = dict(two_hop_count=len(eligible), annotated_paths=annotated)
    return dict(delta_hz=probes, dVNC_min3=strong, nodes=nodes, paths=paths)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
