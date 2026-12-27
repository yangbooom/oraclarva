"""Enumerate direct and two-edge L1 contacts without inferring signs or new edges."""
import json
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parents[1] / "data/local/l1em_public_connectome"
data = json.loads((root / "compiled/l1em_connectome_v0.json").read_text())
group = json.loads((root / "runs/control/mujoco_v1/recast_lesion98/cells.json").read_text())["skids"]
cells = {n["skid"]: n for n in data["neurons"]}
edges = defaultdict(dict)
for e in data["edges"]:
    edges[e["pre"]][e["post"]] = sum(e["contacts_by_confidence"])
a27 = {i for i, n in cells.items() if "a27h" in n["name"].lower()}
a6 = {i for i in a27 if "A6" in cells[i]["segments"]}
assert len(set(group)) == len(group) == 29 and a6 == {"15695112", "15696654"}
print("unknown", sum(cells[i]["fast_sign"] is None for i in group), "A27h labels", len(a27))
for i in group:
    print(i, cells[i]["name"], cells[i]["fast_sign"])
    for j, w in edges[i].items():
        label = cells[j]["name"]
        if j in a27 or label.startswith(("gorogoro ", "A02o_")) or "A6" in cells[j]["segments"]:
            print("  direct", j, label, w)
        for k in a6.intersection(edges.get(j, {})):
            print("  indirect", j, label, w, k, edges[j][k])
for i, outputs in edges.items():
    for j in a6.intersection(outputs):
        print("input", i, cells[i]["name"], cells[i]["fast_sign"], j, outputs[j])
for i in ("13671419", "6195521"):
    outputs = edges[i]
    print("stretch", cells[i]["name"], len(outputs), sum(outputs.values()),
          "direct", sorted(a6.intersection(outputs)),
          "two-step", [(j, k) for j in outputs for k in a6.intersection(edges.get(j, {}))])
