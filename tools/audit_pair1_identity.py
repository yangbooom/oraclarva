"""Verify exact Pair1 annotations and bidirectionally queried L1 contacts, offline."""
from pathlib import Path
import json
import tarfile

ROOT = Path(__file__).resolve().parents[1] / "data/local"
LOCAL = ROOT / "l1em_public_connectome"


def main():
    with tarfile.open(LOCAL / "l1em-public-snapshot-2026-11-25.tar") as archive:
        raw = json.load(archive.extractfile("annotations_for_skeletons.json"))
        names = json.load(archive.extractfile("neuron_names.json"))["names"]
        batches = json.load(archive.extractfile("connectivity.json"))
    data = json.loads((LOCAL/"compiled/l1em_connectome_v0.json").read_text())
    cells = {n["skid"]:n for n in data["neurons"]}
    edges = {(e["pre"],e["post"]):e["contacts_by_confidence"] for e in data["edges"]}

    def exact(label):
        tag, = [i for i,name in raw["annotations"].items() if name == label]
        ids = {k for k,v in raw["skeletons"].items() if any(str(a["id"]) == tag for a in v)}
        print(label,tag,len(ids))
        return ids

    pair = exact("Pair1")
    a27 = exact("A27h")
    mdn = exact("MDNs")
    gaba = exact("mw GABAergic")
    pdm = {k for k,name in names.items() if name in {"PDM-DN_left","PDM-DN_right"}}
    assert pair == {"5308485","17350421"} and pair <= gaba
    assert len(a27)==11 and len(pdm)==2 and len(mdn)==4
    assert pair == {k for k,name in names.items() if name in {"SEZ-DN1_left","SEZ-DN1_right"}}
    query = {str(k):b["result"] for b in batches for k in b["query_skids"]}

    def contacts(pre,post):
        out = query[pre]["outgoing"].get(post,{}).get("skids",{}).get(pre)
        inc = query[post]["incoming"].get(pre,{}).get("skids",{}).get(post)
        assert out == inc == edges.get((pre,post)), (pre,post,out,inc)
        return sum(out or [])

    order = sorted(pair,key=int)
    for k in order:
        assert not cells[k]["winding_2023"] and cells[k]["fast_sign"] == -1
        assert cells[k]["name"] == names[k]
        print(k,names[k],"MDN",sum(contacts(j,k) for j in mdn),
              "PDM",sum(contacts(j,k) for j in pdm))
    print("A27h target, SKID, contacts from Pair1 L/R")
    for k in sorted(a27,key=names.get):
        print(names[k],k,*(contacts(j,k) for j in order))
    for s in range(6):
        directory = ROOT / f"research98/seed{s}"
        syn = [line.split() for line in (directory/"axial").read_text().splitlines()
               if line.startswith("synapse ")]
        for i,posts in [(3,set(range(13,19))),(43,{17,18})]:
            assert {int(a[2]) for a in syn if int(a[1])==i} == posts
            assert all(a[3:]==["4e-09","inhibitory","0"] for a in syn if int(a[1])==i)
        assert (directory/"axial.bridge").read_text().splitlines()[4].split()==["3","2.0","4e-09"]
    print("Six exported axial graphs checked")


if __name__ == "__main__":
    main()
