"""Decompose matched movement at first shared censor time, without dropping trials."""
from matched_a import SOURCE,DEST,ORDERS,ARMS,ix,json,np
from audit_movement_exposure import concentrations,adaptation_drive
from verify_matched_movement import paired
from score_matched_a import contrasts
from pathlib import Path
import struct

OUT=SOURCE.parent/'matched_saturation98'


def masks(c):
    d=adaptation_drive(c)
    p=np.maximum(d,0)*48000*.1/1000
    return np.column_stack(((c==1).all(1)|(c==0).all(1),(p>=1).any(1),
                            (p>=1).all(1),(c==1).all(1),(c==0).all(1)))


def first(m):
    t=np.flatnonzero(m)
    return int(t[0]) if t.size else len(m)


def before(y,t):
    return float(y[t-1]) if t else 0.


def main():
    OUT.mkdir(exist_ok=True)
    data={}
    for s in range(6):
        base=ix.base.ROOT/f'data/local/research98/seed{s}'
        assert ix.base.verify(base)['seed']==s
        assert struct.unpack('<8sI4d',(base/'brain.orn').read_bytes()[:44])==(b'OLORN001',s,48000.,1.,1.,.05)
        width=float((base/'body.params').read_text().split()[21])/1000
        for odor,folder in zip('AB',(DEST,SOURCE)):
            for o in ORDERS:
                for k in (-1,1):
                    xs={}
                    for g in ARMS:
                        with np.load(folder/f'{s}-{o}-{g}-{k}.npz') as z:
                            xs[g]=z['trace']
                    m={g:masks(concentrations(x,k,width)) for g,x in xs.items()}
                    stops=[first(np.logical_or.reduce([v[:,j] for v in m.values()])) for j in range(2)]
                    for g,x in xs.items():
                        y=x[:,1:39:3].mean(1)*1e6
                        diff=first((x[:,:39]!=xs['omit'][:,:39]).any(1))
                        data[odor,s,o,g,k]=dict(duration=m[g].sum(0).tolist(),stops=stops,
                            diff=diff,center=float(y[-1]),field=before(y,stops[0]),rate=before(y,stops[1]))
    assert len(data)==144
    for odor in 'AB':
        rows=[v for key,v in data.items() if key[0]==odor]
        d=np.array([r['duration'] for r in rows])
        print(odor,d.mean(0).round(2),(d==0).sum(0))
        for arm in ('A+','B+'):
            q=[v for key,v in data.items() if key[0]==odor and key[3]==arm]
            print(arm,'before',[(sum(r['diff']<r['stops'][j] for r in q),sum(r['stops'][j]==20000 for r in q)) for j in range(2)],
                  'identical',sum(r['diff']==20000 for r in q))
    for name in ('field','rate','center'):
        a,b=[paired({key[1:]:v[name] for key,v in data.items() if key[0]==odor}) for odor in 'AB']
        result=contrasts(a,b)
        print(name,[(key,round(result[key]['mean'],3),result[key]['positive']) for key in ('A','B','sum')])
        for odor,panel in zip('AB',(a,b)):
            print(odor,(panel[odor+'+']-panel['omit']).mean(1).round(2))
        if name=='center':
            ref=json.loads((DEST/'report.json').read_text())['center']
            for key in ('A','B','sum'):
                np.testing.assert_allclose(result[key]['orders'],ref[key]['orders'],rtol=0,atol=1e-8)
    (OUT/'rows.json').write_text(json.dumps([dict(key=k,**v) for k,v in data.items()],indent=2))


if __name__=='__main__':
    main()
