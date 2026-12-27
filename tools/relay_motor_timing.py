"""Compare relay lesion motor divergence against first axial, cast and turn events."""
from collections import Counter
import json
import numpy as np
from audit_first_heading import ROOT,classify
from audit_hjk_sensory import first
from score_pregoro import trains

SOURCE=ROOT/'relay_movement98'


def turns(x,k):
    r=classify(x,k)
    angle=np.degrees(np.arctan2(x[:,1]-x[:,4],x[:,3]-x[:,0]))
    opposite=None
    if r['ms5'] is not None:
        hit=np.flatnonzero(angle[r['ms5']:]*k*r['first5']<=-5)
        if hit.size:
            opposite=int(hit[0])+r['ms5']
    return dict(heading=r['first5'],turn=None if r['ms5'] is None else r['ms5']-1,
                opposite=opposite,center=r['center'],y=r['y_um'],waves=len(trains(x)),
                A6=int(x[:,44].sum()),casts=int(x[:,45].sum()))


def read(r):
    s,l,g,k=[r[j] for j in ('seed','slot','group','sign')]
    tag=f'{s}-{l}-{g}-{k}'
    folder=ROOT/('indexed_memory98' if l==1 else 'indexed_second98')/'intact/paired'
    with np.load(folder/f'seed{s}/{g}B_{k}.npz') as z:
        a=z['trace']
    with np.load(SOURCE/f'{tag}.npz') as z:
        b=z['trace']
    t=first((a[:,:39]!=b[:,:39]).any(1))
    assert t==r['first_ms']
    n=t+1 if t is not None else len(a)
    with np.load(ROOT/f'relay_feedback98/{tag}.npz') as z:
        x,y=z['original_path'],z['cut_path']
        np.testing.assert_array_equal(x[:n],y[:n])
        x,y=x[:,0],y[:,1]
    for d,h in [(a,x),(b,y)]:
        np.testing.assert_array_equal(d[:,45],h[:,5:7].any(1))
    mic=first((np.linalg.norm((a[:,:39]-b[:,:39]).reshape(-1,13,3),axis=2)>=1e-6).any(1))
    events={f'A{j+1}':first(a[:,39+j]!=b[:,39+j]) for j in range(6)}
    events.update(cast=first((x[:,5:7]!=y[:,5:7]).any(1)),forward=first(x[:,3]!=y[:,3]),
                  steer=first((x[:,:2]!=y[:,:2]).any(1)),pdm=first(x[:,4]!=y[:,4]),mdn=first(x[:,2]!=y[:,2]))
    axial=first((a[:,39:45]!=b[:,39:45]).any(1))
    changes=(axial is not None and axial<n,events['cast'] is not None and events['cast']<n)
    kind={(False,False):'neither',(True,True):'both',(True,False):'axial',(False,True):'cast'}[changes]
    if t is None:
        kind='same'
    if kind=='axial':
        assert axial==events['A6'] and events['forward']<axial
    old,new=turns(a,k),turns(b,k)
    return dict(seed=s,tag=tag,kind=kind,xyz=t,micron=mic,axial=axial,**events,
                original=old,cut=new,contribution=(new['y']-old['y'])*k*(1 if g=='B+' else -1)/12)


def report(rows):
    print(Counter(r['kind'] for r in rows),len(rows))
    print('micron',sum(r['micron'] is not None for r in rows))
    print('changed', {k:sum(r['original'][k]!=r['cut'][k] for r in rows)
                     for k in ('A6','casts','waves','turn','heading','opposite','center')})
    print('opposite presence',sum((r['original']['opposite'] is None)!=(r['cut']['opposite'] is None) for r in rows))
    print('first differences',Counter((r['xyz']-r['axial'] if r['axial'] is not None and r['axial']<=r['xyz'] else None,
                                       r['xyz']-r['cast'] if r['cast'] is not None and r['cast']<=r['xyz'] else None)
                                      for r in rows if r['xyz'] is not None))
    print('contrib',{k:sum(r['contribution'] for r in rows if r['kind']==k) for k in set(r['kind'] for r in rows)})


if __name__=='__main__':
    data=[read(r) for s in range(6) for r in json.loads((SOURCE/f'{s}.json').read_text())]
    assert len(data)==len({r['tag'] for r in data})==48
    scores=json.loads((SOURCE/'report.json').read_text())['scores']['center']
    np.testing.assert_allclose(sum(r['contribution'] for r in data),
                               np.mean(scores['cut'])-np.mean(scores['original']),atol=1e-10,rtol=0)
    for sub in ([2,4],[0,1,3,5],[2],[4]):
        print(sub)
        report([r for r in data if r['seed'] in sub])
    (SOURCE/'motor_timing.json').write_text(json.dumps(data,indent=2))
