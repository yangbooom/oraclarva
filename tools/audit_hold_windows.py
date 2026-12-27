"""Cross observed detector trains and observed bend windows, no replay."""
import json
from collections import Counter
import numpy as np
from audit_turn_transfer import ROOT, arc_point, angle, wrap, head_sweeps

base,cut=[ROOT/name for name in ("matched_movement98","matched_hold_cut98")]


def observe(path):
    with np.load(path) as z:
        x=z["trace"]
    assert x.shape==(20000,46) and np.isin(x[:,45],[0,1]).all()
    p=x[:,:39].reshape(-1,13,3)[:,:,:2]
    mid=arc_point(p,.5)
    bend=wrap(angle(p[:,0]-mid)-angle(mid-p[:,-1]))
    sw=head_sweeps(bend)
    if len(sw)<2:
        return None
    start,end,_=sw[0]
    peak=int(start+np.argmax(abs(bend[start:end])))
    return dict(window=[peak,int(sw[1][0])],same=bool(sw[0][2]*sw[1][2]>0),
                events=np.flatnonzero(x[:,45]).tolist())


def main():
    result={}
    prior=json.loads((cut/"report.json").read_text())["panel"]
    assert len(prior)==72
    for row in prior:
        name="-".join(map(str,row["key"]))+".npz"
        a,b=[observe(folder/name) for folder in (base,cut)]
        def hits(src,win):
            p,q=win["window"]
            return [t for t in src["events"] if p<t<q]
        chosen=a and b and a["same"] and not hits(a,a) and hits(b,b)
        assert bool(chosen)==(row["metrics"][0]["status"] in ("eligible","unbracketed") and
                             row["metrics"][1]["status"]=="detected")
        if chosen:
            cross=[[hits(src,win) for win in (a,b)] for src in (a,b)]
            result[name]=dict(original=a,cut=b,cross=cross)
            print(name,a,b,cross)
    assert len(result)==8
    print(Counter((bool(r["cross"][0][1]),bool(r["cross"][1][0])) for r in result.values()))
    (cut/"window_cross.json").write_text(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
