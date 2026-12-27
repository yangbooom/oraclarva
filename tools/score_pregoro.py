"""Disjoint forward trains and paired physical effects after A6 readout ablation."""
from collections import Counter,deque
import json
import numpy as np
from pregoro_loop import OUT,DEST,FIRST,read,first
from recast_lesion import classify
from score_recast_lesion import contrast


def trains(x):
    # Earliest feasible events preserve later options. A spike belongs to one train.
    paths=deque((int(t),) for t in np.flatnonzero(x[:,43]))
    for col in range(42,38,-1):
        extended=deque()
        for tick in np.flatnonzero(x[:,col]):
            while paths and tick-paths[0][-1]>900:
                paths.popleft()
            if paths and tick-paths[0][-1]>=300:
                extended.append(paths.popleft()+(int(tick),))
        paths=extended
    return list(paths)


def measure(x,k):
    h=classify(x[:,:46],k)
    seq=trains(x)
    return dict(**h,waves=len(seq),paths=seq,a6=int(x[:,44].sum()),a5=int(x[:,43].sum()),
                casts=int(x[:,45].sum()),tail_um=float(x[-1,37]*1e6*k),
                forward=int(x[:,49].sum()))


def score():
    records=[]
    for r in json.loads((DEST/'panel.json').read_text()):
        tag=r['tag']
        with np.load(OUT/('-'.join(map(str,tag))+'.npz')) as z:
            assert str(z['graph'])==r['graph']
            y=z['trace']
        x=read(tag)
        a,b=[measure(v,tag[-1]) for v in (x,y)]
        assert all(a[key]==value for key,value in r['original'].items())
        records.append(dict(tag=tag,original=a,cut=b,xyz=first((x[:,:39]!=y[:,:39]).any(1)),
                            wave=first((x[:,39:45]!=y[:,39:45]).any(1))))
    assert len(records)==48
    scores={}
    for arm in ('original','cut'):
        values={tuple(r['tag']):r[arm]['y_um'] for r in records}
        scores[arm]=contrast(values).tolist()
    ref=json.loads((FIRST.parent/'indexed_second98/report.json').read_text())['B']['values']
    np.testing.assert_allclose(scores['original'],ref,atol=1e-10,rtol=0)
    return dict(rows=records,B=scores)


if __name__=='__main__':
    result=score()
    rows=result['rows']
    for label in (None,1,-1,0):
        sub=[r for r in rows if label is None or r['original']['first5']==label]
        print(label,len(sub),{k:[sum(r[a][k] for r in sub) for a in ('original','cut')]
              for k in ('a6','a5','waves','casts')})
    print(Counter((r['original']['center'],r['cut']['center']) for r in rows))
    print('first5 changes',sum(r['original']['first5']!=r['cut']['first5'] for r in rows))
    print('B',result['B'])
    (OUT/'scores.json').write_text(json.dumps(result,indent=2))
