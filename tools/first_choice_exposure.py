"""Link exact pre-cast input events to matched odor and uniform body histories."""
import json
import numpy as np
from audit_first_heading import ROOT,classify
from audit_hjk_sensory import first


def read(s,l,g):
    src=ROOT/('indexed_memory98' if l==1 else 'indexed_second98')/'intact/paired'
    tag=f'{s}-{l}-{g}'
    with np.load(ROOT/f'uniform_order98/{s}_{l}_{g}.npz') as z:
        u=z['trace']
        graph=str(z['graph'])
    meta=json.loads((src/f'{s}.json').read_text())
    assert {r['graph'] for r in meta['trials'] if r['group']==g}=={graph}
    h=classify(u,1)
    n=h['ms5'] or len(u)
    stop=h['cast_tick']+1 if h['cast_tick'] is not None else len(u)
    with np.load(ROOT/f'hjk_precast98/{tag}.npz') as z:
        v,e=z['sensory'],z['events']
        assert v.shape==(stop,2,8) and e.shape==(stop,10,6,3)
        assert not e[:,:,:,0].any() and (v[:,:,[4,7]]==1).all()
        counts=e.sum((0,1,2)).tolist()
        drive=float(abs(v[:,:,[3,6]]).max())
    with np.load(ROOT/f'hjk_replay98/{tag}-0.npz') as z:
        blank=z['original']
    rows=[]
    for k in (-1,1):
        with np.load(src/f'seed{s}/{g}B_{k}.npz') as z:
            x=z['trace']
        with np.load(ROOT/f'hjk_replay98/{tag}-{k}.npz') as z:
            y,c=z['original'],z['concentration']
        q=classify(x,1)
        assert all(q[j]==h[j] for j in ('first5','ms5','cast_tick'))
        np.testing.assert_array_equal(blank[:stop],y[:stop])
        np.testing.assert_array_equal(x[:n,:39],u[:n,:39])
        np.testing.assert_allclose(c[:stop],v[:,int(k>0),:2],atol=1e-12,rtol=0)
        clip=((c==0).all(1)|(c==1).all(1))
        rows.append(dict(sign=k,dn=first((blank[:,:5]!=y[:,:5]).any(1)),
                         xyz=first((x[:,:39]!=u[:,:39]).any(1)),clip=first(clip),
                         clip_before_turn=int(clip[:n].sum()),head=first(abs(x[:,1])>=1e-6),
                         concentration=first((abs(c-c[0])>=.005).any(1))))
    return dict(seed=s,slot=l,group=g,stop=stop,cast=h['cast_tick'],turn=h['ms5']-1 if h['ms5'] else None,
                direction=h['first5'],events=counts,max_drive=drive,
                head_x_span_um=float(np.ptp(u[:stop,0])*1e6),max_y_um=float(abs(u[:stop-1,1]).max()*1e6),
                head_x_turn_um=float(np.ptp(u[:n,0])*1e6),head_y_turn_um=float(abs(u[:n,1]).max()*1e6),
                fields=rows)


if __name__=='__main__':
    result=[read(s,l,g) for s in range(6) for l in (1,2) for g in ('A+','B+')]
    for s in range(6):
        sub=[r for r in result if r['seed']==s]
        print(s,'direction',[r['direction'] for r in sub], 'cast',[r['cast'] for r in sub],
              'x',[round(r['head_x_span_um'],3) for r in sub],'maxY',max(r['max_y_um'] for r in sub),
              'events',np.sum([r['events'] for r in sub],axis=0))
        for key in ('turn','head','concentration','dn','xyz','clip'):
            a=[(r if key=='turn' else f)[key]-r['cast'] for r in sub for f in r['fields']
               if (r if key=='turn' else f)[key] is not None]
            if a:
                print(key,len(a),min(a),max(a),end=' ')
        print()
    for k in ('dn','xyz','clip','head','concentration'):
        print(k,sum(f[k] is not None and f[k]<r['turn'] for r in result for f in r['fields'] if r['turn'] is not None))
    (ROOT/'first_choice_exposure98.json').write_text(json.dumps(result,indent=2))
