"""Paired forced choice, leaving a complete training seed out in every fold."""
from itertools import product
import json
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]/"data/local/l1em_public_connectome/runs/control/mujoco_v1"
SOURCE=ROOT/"indexed_steering98"
MODES=("square","triangle")
VIEWS=("cells","sides","residual")


def load():
    data=[]
    identities=None
    for seed in range(6):
        with np.load(SOURCE/f"{seed}.npz") as z,np.load(ROOT/f"indexed_cast_time98/{seed}.npz") as old:
            skids=z["skids"].tolist()
            if identities is None:
                identities=skids
            if skids!=identities or len(set(skids))!=92:
                raise ValueError("Inconsistent neuron ordering")
            np.testing.assert_array_equal(z["keys"],old["keys"])
            c=z["counts"]
            for n,side in enumerate(("left","right")):
                np.testing.assert_array_equal(c[:,:,46*n:46*(n+1)].sum(-1),
                                              old["counts"][:,:,old["names"].tolist().index(side)])
            d=dict(zip(map(tuple,z["keys"].tolist()),c,strict=True))
            if len(d)!=20 or c.shape!=(20,4000,92):
                raise ValueError("Incomplete panel")
            data.append(d)
    return data


def features(data,mode,lo,hi):
    # Graph order A+, B+ is fixed regardless of the test odor.
    # Only paired scoring and train labels use which graph was rewarded.
    cells=np.zeros((6,2,2,2,92),np.int64)
    cancelled=[]
    for i,d in enumerate(data):
        for order in range(2):
            for o,odor in enumerate("AB"):
                vectors=[]
                for g,(slot,group) in enumerate(((1+order,"A+"),(2-order,"B+"))):
                    def raw(kind,name):
                        return d[str(slot),group,kind,name][lo:hi].astype(np.int16)
                    net=raw(mode,odor)-raw("blank","A")
                    cells[i,order,o,g]=net.sum(0)
                    vectors.append(net)
                delta=(vectors[0]-vectors[1]).reshape(-1,2,46)
                active=np.any(delta!=0,axis=2)
                hidden=active & (delta.sum(2)==0)
                two=delta.sum(0)
                cancelled.append(dict(seed=i,order=("AB","BA")[order],odor=odor,
                                      active_side_ms=int(active.sum()),hidden_side_ms=int(hidden.sum()),
                                      active_sides=int(np.any(two!=0,axis=1).sum()),
                                      hidden_sides=int((np.any(two!=0,axis=1)&(two.sum(1)==0)).sum())))
    sides=cells.reshape(6,2,2,2,2,46).sum(-1)
    # Multiply residuals by 46 to preserve exact integer ties.
    residual=46*cells-np.repeat(sides,46,axis=-1)
    np.testing.assert_array_equal(residual.reshape(-1,46).sum(1),0)
    return (cells,sides,residual),cancelled


def fit(x,fold,labels):
    train=np.arange(6)!=fold
    delta=x[train,:,:,0]-x[train,:,:,1]
    return (delta*labels[train,None,None,None]*np.array([1,-1])[None,None,:,None]).sum((0,1,2))


def predict(x,labels):
    chosen=[]
    for i in range(6):
        direction=fit(x,i,labels)
        scores=x[i]@direction
        chosen.append(np.sign(scores[:,:,0]-scores[:,:,1]))
    return np.array(chosen)


def score(x,labels):
    pred=predict(x,labels)
    target=labels[:,None,None]*np.array([1,-1])[None,None,:]
    return (1+pred*target)/2


def summarize(points):
    return dict(folds=points.mean((1,2)).tolist(),mean=float(points.mean()),
                by_odor=points.mean((0,1)).tolist(),by_order=points.mean((0,2)).tolist(),
                correct=int((points==1).sum()),ties=int((points==.5).sum()),
                wins=int((points.mean((1,2))>.5).sum()),scores=points.tolist())


def audit():
    data=load()
    prepared=[]
    result={}
    labels=np.ones(6,dtype=np.int64)
    for mode in MODES:
        controls,_=features(data,mode,0,1000)
        for x in controls:
            np.testing.assert_array_equal(score(x,labels),.5)
        views,counts=features(data,mode,1000,3000)
        prepared.append(views)
        info={}
        for name,x in zip(VIEWS,views,strict=True):
            points=score(x,labels)
            info[name]=summarize(points)
            for i in range(6):
                flipped=labels.copy()
                flipped[i]=-1
                np.testing.assert_array_equal(fit(x,i,labels),fit(x,i,flipped))
                changed=x.copy()
                changed[i]=0
                np.testing.assert_array_equal(fit(x,i,labels),fit(changed,i,labels))
        totals={k:sum(r[k] for r in counts) for k in ("active_side_ms","hidden_side_ms","active_sides","hidden_sides")}
        diff=np.array(info["cells"]["folds"])-info["sides"]["folds"]
        info.update(cancellation=totals,by_pair=counts,advantage=diff.tolist(),advantage_mean=float(diff.mean()),
                    advantage_wins=int((diff>0).sum()))
        result[mode]=info
    null=[]
    for signs in product((-1,1),repeat=6):
        means=np.array([[score(x,np.array(signs)).sum() for x in views[:2]] for views in prepared])
        null.append([max(means[:,0]),max(means[:,0]-means[:,1])])
    null=np.array(null)
    np.testing.assert_array_equal(null,null[::-1])
    for mode in MODES:
        r=result[mode]
        metrics=[np.sum(r["cells"]["scores"]),np.sum(r["cells"]["scores"])-np.sum(r["sides"]["scores"])]
        r["p_max"]=np.mean(null>=metrics,axis=0).tolist()
        r["candidate"]=bool(r["cells"]["wins"]>=5 and r["cells"]["mean"]>.5 and
                            r["advantage_wins"]>=5 and r["advantage_mean"]>0)
        r["supported"]=bool(r["candidate"] and max(r["p_max"])<=.05)
    result["null_max_scores_of_24"]=null.tolist()
    return result


if __name__=="__main__":
    result=audit()
    (SOURCE/"loso.json").write_text(json.dumps(result,indent=2))
    for mode in MODES:
        r=result[mode]
        for k in VIEWS:
            print(mode,k,{n:v for n,v in r[k].items() if n!="scores"})
        print({k:r[k] for k in ("cancellation","advantage","advantage_mean","advantage_wins","p_max","candidate","supported")})
