"""Audit 72 matched gradients and attribute the two prespecified contrasts."""
import json
import numpy as np
from matched_movement import DEST,OUT,OMIT,ix,components,classify
from score_pregoro import trains

ARMS=('B+','A+','omit')
ORDERS=('AB','BA')


def graph_for(s,o,arm):
    if o not in ORDERS or arm not in ARMS:
        raise ValueError('invalid condition')
    if arm=='omit':
        a,b=[OMIT/f'{s}-{i+1}-{g}+.olb' for i,g in enumerate(o)]
        if a.read_bytes()!=b.read_bytes():
            raise ValueError('omission differs across labels')
        return a
    return OUT/f'{s}-{o.index(arm[0])+1}-{arm}.olb'


def paired(values):
    if set(values)!={(s,o,g,k) for s in range(6) for o in ORDERS for g in ARMS for k in (-1,1)}:
        raise ValueError('not a full matched panel')
    result={}
    for arm in ARMS:
        result[arm]=np.array([[sum(k*values[s,o,arm,k] for k in (-1,1)) for o in ORDERS]
                              for s in range(6)])
    result['reciprocal_B']=result['B+']-result['A+']
    result['reward_vs_blank']=result['B+']-result['omit']
    return result


def stats(x):
    avg=x.mean(axis=1)
    return dict(orders=x.tolist(),means=x.mean(0).tolist(),seed=avg.tolist(),mean=float(avg.mean()),
                positive=int((avg>0).sum()),both=int((x>0).all(1).sum()),
                supported=bool((avg>0).sum()>=5 and avg.mean()>0))


def verify():
    values={}
    for s in range(6):
        records=json.loads((DEST/f'{s}.json').read_text())
        assert len(records)==12
        expected={t['channels'] for root in (ix.FIRST,ix.SECOND)
                  for t in json.loads((root/'intact/paired'/f'{s}.json').read_text())['trials']
                  if t['odor']=='B'}
        for r in records:
            o,g,k=r['order'],r['arm'],r['sign']
            key=s,o,g,k
            assert key not in values and r['seed']==s and expected=={r['channels']}
            assert r['graph']==ix.base.digest(graph_for(s,o,g))
            with np.load(DEST/f'{s}-{o}-{g}-{k}.npz') as z:
                x=z['trace']
            h=classify(x,k)
            assert components(x)==r['metrics'] and h==r['heading']
            assert np.isin(x[:,39:],[0,1]).all()
            values[key]=dict(**r['metrics'],first5=h['first5']*k,choice=h['center']*k,
                             waves=len(trains(x))*k)
    saved=json.loads((DEST/'report.json').read_text())
    out={}
    for name in next(iter(values.values())):
        m=paired({k:v[name] for k,v in values.items()})
        if name=='center':
            for key,v in m.items():
                np.testing.assert_array_equal(v,saved[key])
        out[name]={k:stats(v) for k,v in m.items()}
        print(name,[round(out[name][k]['mean'],3) for k in m])
    for key in ('reciprocal_B','reward_vs_blank'):
        print(key,out['center'][key])
    (DEST/'verified.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    verify()
