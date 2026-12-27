"""Independent endpoint audit of paired versus inter-odor reinforcement."""
import json
import numpy as np


def contrast(panel):
    if panel.shape != (2,6,2,2,2,2) or not np.isfinite(panel).all():
        raise ValueError("expected complete 192-trial panel")
    result=np.zeros((2,6,2))
    for m,s,i,b,a,j in np.ndindex(panel.shape):
        sign=(-1 if m else 1)*(1 if a==b else -1)*(1 if j else -1)
        result[m,s,a]+=sign*panel[m,s,i,b,a,j]/2
    return result


def summary(v):
    means=v.mean(1)
    joint=int((v>0).all((0,2)).sum())
    return dict(seed=v.tolist(),mean=means.tolist(),joint=joint,
                positive=(v>0).sum(1).tolist(),supported=bool(joint>=5 and (means>0).all()))


def read(folder, channels):
    panel=np.empty((2,6,2,2,2,2,2))
    graphs={}
    for key in np.ndindex(panel.shape[:-1]):
        m,s,i,b,a,j=key
        with np.load(folder/('-'.join(map(str,key))+'.npz')) as z:
            assert z['gy']==(-5000,5000)[j]
            assert channels.setdefault((s,a),str(z['channels']))==str(z['channels'])
            assert graphs.setdefault((m,s,i,b),str(z['graph']))==str(z['graph'])
            trace=z['trace']
            assert trace.shape==(20000,46) and np.isfinite(trace).all()
            y=trace[-1,1:39:3]*1e6
            panel[key]=y.mean(),y[6:].mean()
    np.testing.assert_allclose(panel[...,0],np.load(folder/'center.npy'),atol=1e-8,rtol=0)
    score=json.loads((folder/'score.json').read_text())
    center=contrast(panel[...,0])
    np.testing.assert_allclose(center,[r['seed'] for r in score['arms']],atol=1e-8,rtol=0)
    assert summary(center)['joint']==score['joint']
    return (center,contrast(panel[...,1])),graphs


def main():
    from balanced_motion import OUT,DEST
    channels={}
    paired,p=read(OUT,channels)
    gap,g=read(DEST/'motion_gap',channels)
    report={'same_graphs':sum(p[k]==g[k] for k in p)}
    for name,x,y in zip(('center','posterior'),paired,gap):
        delta=x-y
        report[name]=dict(paired=summary(x),gap=summary(y),adjusted=summary(delta),
                          reversed=int((x*delta<0).sum()))
        print(name,report[name]['reversed'],[(summary(v)['joint'],v.mean(1).round(4).tolist()) for v in (x,y,delta)])
    (DEST/'motion_gap'/'comparison.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
