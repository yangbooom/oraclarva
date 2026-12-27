"""Offline independent audit of matched Pre-goro3 readout removal. Never writes data."""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import struct
import numpy as np
from audit_movement_exposure import concentrations

LOCAL = Path(__file__).resolve().parents[1] / "data/local"
ROOT = LOCAL / "l1em_public_connectome/runs/control/mujoco_v1"
CROSS = ROOT / "matched_odor_cross98"
OUT = CROSS / "pair_cut"
TRAIN = ROOT / "matched_training98"
ARMS = ("A+", "B+", "omit")
ORDERS = ("AB", "BA")


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def channels(seed, odor):
    # Repack the 7 original groups independently, preserving the frozen noise tables.
    blob = (LOCAL/f"research98/seed{seed}/brain.orn").read_bytes()
    assert struct.unpack_from("<8sI", blob) == (b"OLORN001",seed)
    groups = []
    offset = 44
    for n in (6,6,46,46,4,29,2):
        assert struct.unpack_from("<I",blob,offset)[0] == n
        groups.append(struct.unpack_from(f"<{n}I",blob,offset+4))
        offset += 4+4*n
    def pack():
        return sha(blob[:44]+b"".join(struct.pack(f"<{len(g)+1}I",len(g),*g)
                                      for g in groups)+blob[offset:])
    groups[:2] = (((228,206,199),(105,288,294)) if odor=="A" else
                  ((2,200,786),(298,301,330)))
    original = pack()
    ids = groups[5]
    assert len(set(ids))==29 and {234,326} <= set(ids)
    groups[5] = tuple(i for i in ids if i not in (234,326))
    return original, pack(), ids


def graph_hash(s,o,g):
    if g=="omit":
        a,b = [(TRAIN/"omission"/f"{s}-{j+1}-{v}+.olb").read_bytes()
               for j,v in enumerate(o)]
        assert a==b
        return sha(a)
    return sha((TRAIN/f"{s}-{o.index(g[0])+1}-{g}.olb").read_bytes())


def check_trial(s,o,g,k,a,record):
    name=f"{s}-{o}-{g}-{k}.npz"
    base=ROOT/("matched_a98" if a=="A" else "matched_movement98")
    original,cut,ids=channels(s,a)
    digest=graph_hash(s,o,g)
    assert record["graph"]==digest and record["seed"]==s
    with np.load(base/name) as z:
        y=z["trace"]
        if a=="A":
            assert str(z["graph"])==digest and str(z["channels"])==original and z["gy"]==5000*k
        else:
            assert record["channels"]==original
            np.testing.assert_allclose(y[-1,1:39:3].mean()*1e6,record["metrics"]["center"],rtol=0,atol=1e-8)
    with np.load(OUT/f"{a}-{name}") as z:
        x=z["trace"]
        assert str(z["graph"])==digest and str(z["channels"])==cut
    assert x.shape==(20000,53) and y.shape==(20000,46)
    assert np.isfinite(x).all() and np.isfinite(y).all()
    assert np.isin(x[:,39:46],[0,1]).all() and np.isin(x[:,51:],[0,1]).all()
    assert np.all(x[:,46:51]>=0) and np.all(x[:,46:51]==np.floor(x[:,46:51]))
    np.testing.assert_array_equal(x[:,45],x[:,51:].any(1))
    np.testing.assert_array_equal(x[0,:46],y[0])
    # The independent cell traces were collected on omission trajectories for ALL arms.
    with np.load(base/f"{s}-{o}-omit-{k}.npz") as z:
        donor=z["trace"]
    stem=f"{s}-{o}-{k}-{g}-{a}-{a}.npz"
    with np.load(CROSS/stem) as z:
        assert str(z["graph"])==digest
        assert str(z["history"])==sha(concentrations(donor,k,84.5e-6).tobytes())
        events=z["events"][:,:7].astype(int)
    with np.load(CROSS/"forward_cells"/stem) as z:
        np.testing.assert_array_equal(z["ids"],ids)
        cells=z["cells"]
        np.testing.assert_array_equal(cells.sum(1),events[:,3])
        events[:,3]=cells[:,~np.isin(ids,[234,326])].sum(1)
    diff=np.flatnonzero((x[:,:39]!=donor[:,:39]).any(1))
    # Positions follow the body update; descending output is delayed by another ms.
    end=min(20000,int(diff[0])+2) if diff.size else 20000
    np.testing.assert_array_equal(x[:end,46:],events[:end])
    return x[-1,1:39:3].mean()*1e6,end


def scores(v,sign):
    # [seed,order,arm,odor,gradient]; signed mirror sum, no factor of 1/2.
    z=(v[...,1] if sign>=0 else 0)-(v[...,0] if sign<=0 else 0)
    m=z[:,:,0,0]-z[:,:,1,0]
    n=z[:,:,1,1]-z[:,:,0,1]
    d=z[:,:,:,0]-z[:,:,:,1]
    a,b=d[:,:,0]-d[:,:,2],d[:,:,2]-d[:,:,1]
    np.testing.assert_allclose(a+b,m+n,rtol=0,atol=1e-9)
    joint=int(((a.mean(1)>0)&(b.mean(1)>0)).sum())
    return dict(A=a,B=b,M4=m,reciprocal_B=n,sum=m+n),joint


def main(partial):
    vals=np.full((6,2,3,2,2),np.nan)
    lengths=[]
    expected=set()
    for s in range(6):
        rows=json.loads((ROOT/f"matched_movement98/{s}.json").read_text())
        records={(r["order"],r["arm"],r["sign"]):r for r in rows}
        assert len(records)==len(rows)==12
        for j,h,i,l in itertools.product(range(2),range(3),range(2),range(2)):
            o,g,k,a=ORDERS[j],ARMS[h],2*l-1,"AB"[i]
            f=OUT/f"{a}-{s}-{o}-{g}-{k}.npz"
            expected.add(f)
            if partial and not f.exists():
                continue
            vals[s,j,h,i,l],end=check_trial(s,o,g,k,a,records[o,g,k])
            lengths.append(end)
    assert lengths and not set(OUT.glob("[AB]-*.npz")).difference(expected) - set(OUT.glob("*.partial.npz"))
    print("verified",len(lengths),"of 144, common prefix ms min/median/max",min(lengths),np.median(lengths),max(lengths))
    if partial:
        return
    assert np.isfinite(vals).all()
    report=json.loads((OUT/"report.json").read_text())
    assert set(report)=={"0","-1","1"}
    for sign in (0,-1,1):
        q,joint=scores(vals,sign)
        ref=report[str(sign)]
        assert ref["joint"]==joint and ref["supported"]==(joint>=5 and q["A"].mean()>0 and q["B"].mean()>0)
        for key,x in q.items():
            r=ref[key]
            avg=x.mean(1)
            for label,v in (("orders",x),("seed",avg),("means",x.mean(0)),("mean",x.mean())):
                np.testing.assert_allclose(r[label],v,rtol=0,atol=1e-9)
            assert r["positive"]==int((avg>0).sum()) and r["both"]==int((x>0).all(1).sum())
            assert r["supported"]==((avg>0).sum()>=5 and avg.mean()>0)
        print(sign,q["A"].mean(),q["B"].mean(),joint)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser=argparse.ArgumentParser()
    parser.add_argument("--partial",action="store_true",help="Check available files only, without scoring")
    main(parser.parse_args().partial)
