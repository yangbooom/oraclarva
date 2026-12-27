"""Independent offline audit of two-odor, same-sugar paired and gap recall files."""
import hashlib
import json
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]/"data/local/l1em_public_connectome/runs/control/mujoco_v1"
T, G, X, A, B = [ROOT/name for name in (
    "matched_training98", "matched_delay98", "sugar_cross98", "matched_a98", "matched_movement98")]


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def logs(root, s):
    return json.loads((root/f"{s}.json").read_text())


def audit():
    values = {}
    counts = Counter()
    slots, graphs, channels = {}, {}, {}
    for s in range(6):
        refs = logs(B, s)
        for o in ("AB", "BA"):
            for g in ("A+", "B+"):
                tag = f"{s}-{o}-{g}"
                slot = o.index(g[0])
                with np.load(G/f"{tag}.npz") as z:
                    hits = z["hits"]
                    assert hits.shape == (3,20000,4) and np.isin(hits,[0,1]).all()
                    h = hashlib.sha256(hits).hexdigest()
                    assert slots.setdefault((s,slot),h) == h
                parent = digest(T/f"{s}-{slot+1}-{g}.olb")
                for root in (T,G,X):
                    if root == T:
                        graph, e = parent, slot
                    else:
                        row, = [r for r in logs(root,s) if (r["order"],r["group"]) == (o,g)]
                        graph = digest(root/f"{tag}.olb")
                        assert graph == row["graph"] and parent == row["paired"]
                        e = slot if root == G else 1-slot
                        if root == X:
                            assert row["donor"] == o[e]+"+"
                            with np.load(G/f"{s}-{o}-{o[e]}+.npz") as z:
                                assert hashlib.sha256(z["hits"]).hexdigest() == row["events"]
                    arm = "gap" if root == G else g
                    key = (s,o,e,arm)
                    assert key not in graphs
                    graphs[key] = graph
                    for k in (-1,1):
                        ref, = [r for r in refs if (r["order"],r["arm"],r["sign"])==(o,g,k)]
                        assert ref["graph"] == parent
                        for odor,base,subdir in (("A",A,"movement"),("B",B,"movement_b")):
                            p = (base if root==T else root/subdir)/f"{tag}-{k}.npz"
                            if not p.exists():
                                counts["missing "+odor] += 1
                                continue
                            with np.load(p) as z:
                                trace = z["trace"]
                                assert trace.shape == (20000,46) and np.isfinite(trace).all()
                                end = float(trace[-1,1:39:3].mean()*1e6)
                                if root==T and odor=="B":
                                    assert abs(ref["metrics"]["center"]-end)<1e-8
                                    ch = ref["channels"]
                                else:
                                    assert z["graph"].item()==graph and z["gy"].item()==k*5000
                                    ch = z["channels"].item()
                                assert channels.setdefault((s,odor),ch)==ch
                                values[key+(odor,k)] = end
                                counts[odor]+=1
        assert slots[s,0]!=slots[s,1] and channels[s,"A"]!=channels[s,"B"]
    print("graphs, distinct hashes, files",len(graphs),len(set(graphs.values())),counts)
    assert len(graphs)==72 and len(values)==288, "panel incomplete"
    def contrast(s, o, e, g, x):
        return sum(k*(values[s,o,e,g,x,k]-values[s,o,e,"gap",x,k]) for k in (-1,1))
    for g in ("A+","B+"):
        v = np.array([[np.mean([contrast(s,o,e,g,x) for o in ("AB","BA") for e in (0,1)])
                       for x in "AB"] for s in range(6)])
        print(g,"mean A,B",v.mean(0),"selectivity",v[:,int(g=="B+")]-v[:,int(g=="A+")])


if __name__ == "__main__":
    audit()
