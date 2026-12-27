"""Offline MBON-j1 annotation, effective output and readout coverage audit."""
from collections import Counter
import json
import struct
import tarfile

import numpy as np
from audit_matched_routes import local, runs, root, ids, cells, data, mb, folder

with tarfile.open(local/"l1em-public-snapshot-2026-11-25.tar") as archive:
    raw = json.load(archive.extractfile("annotations_for_skeletons.json"))
    names = json.load(archive.extractfile("neuron_names.json"))["names"]


def tags(k):
    return {raw["annotations"][str(a["id"])] for a in raw["skeletons"].get(k,[])}


pair = ("15421363","3299214")
assert {k for k in raw["skeletons"] if "MBON-j1" in tags(k)} == set(pair)
for s in range(6):
    with (root/f"research98/seed{s}/brain.orn").open("rb") as f:
        assert struct.unpack("<8sI4d",f.read(44))[:2] == (b"OLORN001",s)
        groups = {g:set(np.fromfile(f,"<u4",struct.unpack("<I",f.read(4))[0]).tolist())
                  for g in ("oL","oR","L","R","MDN","F","PDM")}
    if not s:
        reference = groups
    assert groups == reference
channels = set.union(*(groups[g] for g in ("L","R","MDN","F","PDM")))
all_edges = {(ids[e["pre"]],ids[e["post"]]):sum(e["contacts_by_confidence"]) for e in data["edges"]
             if e["pre"] in ids and e["post"] in ids}
paths = [p for directory in (folder,runs/"matched_delay98",runs/"sugar_cross98")
         for p in directory.glob("*.olb")]
assert len(paths)==72
for k in pair:
    i = ids[k]
    assert {"mw MBON","mw MBON subclass_neither","mw glutamatergic"} <= tags(k)
    assert not {"mw MBON subclass_appetitive","mw MBON subclass_aversive"} & tags(k)
    out = {j:w for (a,j),w in all_edges.items() if a==i}
    assert len(out)==sum(e["pre"]==k for e in data["edges"])
    assert not set(out)&channels
    print(k,names[k],i,mb.index(i),len(out),sum(out.values()))
    for j,w in sorted(out.items(),key=lambda t:-t[1]):
        t = tags(cells[j]["skid"])
        if w>=12 or any(a.startswith("mw MBON subclass_") for a in t):
            print(j,cells[j]["name"],w,sorted(a for a in t if a.startswith(("MBON-","mw MBON subclass_"))))
    rows = set()
    for p in paths:
        with p.open("rb") as f:
            tag,n,m,*_ = struct.unpack("<8sIIIdd",f.read(36))
            assert (tag,n)==(b"OLBRAIN1",len(ids))
            ptr = np.fromfile(f,"<u4",n+1)
            col = np.fromfile(f,"<u2",m)
            val = np.fromfile(f,"<f8",m)
        r = slice(ptr[i],ptr[i+1])
        assert set(col[r])==set(out) and (val[r]<0).all()
        rows.add(tuple(zip(col[r],val[r])))
    assert len(rows)==1
    two = [(j,h,w,all_edges[j,h]) for j,w in out.items() for h in channels if (j,h) in all_edges]
    for threshold in (1,2,5):
        print("both >=",threshold,Counter(g for j,h,w,v in two if min(w,v)>=threshold
                                       for g in ("L","R","MDN","F","PDM") if h in groups[g]))
    print("strongest",sorted(two,key=lambda x:-min(x[2:]))[:4])
