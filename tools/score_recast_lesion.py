"""Check causal prefixes and separate existing recoveries from new ones."""
import json
from collections import Counter
import numpy as np
from recast_lesion import DEST,FIRST,read,classify,first,GRAPHS,base


def contrast(data):
    expected={(s,l,g,k) for s in range(6) for l in (1,2) for g in ('A+','B+') for k in (-1,1)}
    if set(data)!=expected:
        raise ValueError('missing trial')
    return np.array([sum(k*(data[s,l,'B+',k]-data[s,l,'A+',k]) for k in (-1,1) for l in (1,2))/2
                     for s in range(6)])


def score():
    rows=json.loads((DEST/'panel.json').read_text())
    if len(rows)!=48:
        raise ValueError('invalid panel')
    baseline,lesion={},{}
    transitions=Counter()
    for r in rows:
        key=tuple(r['tag'])
        s,l,g,k=key
        x=read(key)
        assert r['graph']==base.digest(GRAPHS/f'{s}-{l}-{g}.olb')
        orig=classify(x[:,:46],k)
        assert orig==r['original']
        t=r['tick']
        if t>=0:
            with np.load(DEST/f'{s}-{l}-{g}-{k}.npz') as z:
                y=z['trace']
            np.testing.assert_array_equal(x[:t],y[:t])
            np.testing.assert_array_equal(x[t,46:51],y[t,46:51])
            assert first((x[:,51:]!=y[:,51:]).any(1))==t
            assert first((x[:,:39]!=y[:,:39]).any(1))==r['xyz']
            cut=classify(y[:,:46],k)
            assert cut==r['cut']
        else:
            assert t==-1 and 'cut' not in r
            cut=orig
        assert (orig['ms5'],orig['first5'])==(cut['ms5'],cut['first5'])
        transitions[orig['first5'],orig['center'],cut['center']]+=1
        baseline[key]=orig['y_um']
        lesion[key]=cut['y_um']
    before,after=contrast(baseline),contrast(lesion)
    ref=json.loads((FIRST.parent/'indexed_second98/report.json').read_text())['B']['values']
    np.testing.assert_allclose(before,ref,atol=1e-10,rtol=0)
    return dict(transitions=[[*key,n] for key,n in sorted(transitions.items())],
                B_original=before.tolist(),B_cut=after.tolist(),
                B_means=[float(before.mean()),float(after.mean())],
                physical_runs=sum(r['tick']>=0 for r in rows))


if __name__=='__main__':
    result=score()
    print(result)
    (DEST/'score.json').write_text(json.dumps(result,indent=2))
