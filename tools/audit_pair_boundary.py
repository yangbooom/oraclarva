"""Cross-check exported matrices and Pair1 boundary edges, without advancing any model."""
import json
import struct
from collections import Counter
import numpy as np
from export_mobile_brain import DEFAULT, LOCAL, context

ctx, params = context(DEFAULT)
data = json.loads((LOCAL / "l1em_public_connectome/compiled/l1em_connectome_v0.json").read_text())
cells = {x["skid"]: x for x in data["neurons"]}
ids = tuple(ctx.state["base"].skids)
assert len(ids) == 3066 and set(ids) == {k for k,v in cells.items() if v["winding_2023"]}
pair = ("5308485", "17350421")
a08 = ("4060628", "6755064")
assert not set(ids).intersection(pair+a08)
for seed in range(6):
    d = LOCAL / f"research98/seed{seed}"
    w = ctx.network(seed if params.get("sign_seed") is None else params["sign_seed"]).weights.tocsr()
    with (d / "brain.olb").open("rb") as f:
        assert struct.unpack("<8sIIIdd", f.read(36))[:4] == (b"OLBRAIN1",len(ids),w.nnz,seed)
        for vec, dtype in [(w.indptr,"<u4"),(w.indices,"<u2"),(w.data,"<f8")]:
            np.testing.assert_array_equal(vec,np.fromfile(f,dtype,len(vec)))
    with (d / "brain.orn").open("rb") as f:
        assert struct.unpack("<8sI4d",f.read(44))[:2] == (b"OLORN001", seed)
        groups = [{ids[j] for j in np.fromfile(f,"<u4",struct.unpack("<I",f.read(4))[0])}
                  for _ in range(7)]
    mdn,pdm = groups[4],groups[6]
    assert mdn == {"10728328","10728333","13557064","18464581"}
    assert pdm == {"5462159","6446394"}
print("Six fitted matrices and channels match")
brain = set(ids)
for k in pair+a08:
    for source,target in (("pre","post"),("post","pre")):
        counts = Counter()
        for e in data["edges"]:
            if e[source] != k:
                continue
            j = e[target]
            group = ("MDN" if j in mdn else "PDM" if j in pdm else "A08m" if j in a08
                     else "Pair1" if j in pair else "brain" if j in brain else "outside")
            if group == "brain" and source == "post":
                group += str(cells[j]["fast_sign"])
            counts[group,"edges"] += 1
            counts[group,"contacts"] += sum(e["contacts_by_confidence"])
        print(cells[k]["name"],source,dict(counts))
