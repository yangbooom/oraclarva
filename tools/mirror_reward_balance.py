"""Within-seed cancellation of uniform drift in paired mirrored displacement."""
import json
import numpy as np
from audit_first_heading import ROOT


def y(x):
    assert x.shape[0]==20000 and x.shape[1] in (46,53) and np.isfinite(x).all()
    return sum(map(float,x[-1,1:39:3]))/13*1e6


def measure(s,slot,g,o,mode):
    root=ROOT/('indexed_memory98' if slot==1 else 'indexed_second98')/'intact/paired'
    trials=json.loads((root/f'{s}.json').read_text())['trials']
    with np.load(ROOT/f'uniform_order98/{s}_{slot}_{g}.npz') as z:
        graph,u=str(z['graph']),y(z['trace'])
    pair=[]
    for k in (1,-1):
        trial,=[r for r in trials if (r['group'],r['odor'],r['sign'])==(g,o,k)]
        assert graph==trial['graph']
        if mode=='onset':
            with np.load(ROOT/f'odor_onset98/{s}-{slot}-{g}-{k}.npz') as z:
                assert graph==str(z['graph']) and int(z['onset'])==1000 and o=='B'
                pair.append(y(z['trace']))
        else:
            with np.load(root/f'seed{s}/{g}{o}_{k}.npz') as z:
                pair.append(y(z['trace']))
                assert pair[-1]==trial['displacement_y_um']
    return np.array([*pair,u])


def panel(o,mode):
    rows=[]
    for s in range(6):
        for i in (1,2):
            a=measure(s,i,'A+',o,mode)
            b=measure(s,3-i,'B+',o,mode)
            p,m,u=(a-b if o=='A' else b-a)
            plus,minus=p-u,u-m
            rows.append(dict(seed=s,order='AB' if i==1 else 'BA',A=a.tolist(),B=b.tolist(),
                             uniform=u,raw_plus=p,raw_minus=-m,plus=plus,minus=minus,
                             mirror=p-m,error=abs((p-m)-(plus+minus))))
    assert max(r['error'] for r in rows)<1e-10
    return rows


def controls():
    for kind in ('learning_off','unpaired'):
        values=[]
        root=ROOT/'indexed_memory98/intact'/kind
        for s in range(6):
            meta=json.loads((root/f'{s}.json').read_text())
            if kind=='learning_off':
                assert len({t['graph'] for t in meta['trials']})==1
            d={}
            for r in meta['trials']:
                g,o,k=(r[name] for name in ('group','odor','sign'))
                with np.load(root/f'seed{s}/{g}{o}_{k}.npz') as z:
                    d[g,o,k]=y(z['trace'])
                    assert d[g,o,k]==r['displacement_y_um']
            values.append([(1 if o=='A' else -1)*((d['A+',o,1]-d['A+',o,-1])-
                           (d['B+',o,1]-d['B+',o,-1])) for o in 'AB'])
        print(kind,np.round(values,3),np.mean(values,0))
        yield kind,values


if __name__=='__main__':
    out={**dict(controls()),'A':panel('A','static'),'B':panel('B','static'),'onset':panel('B','onset')}
    for name in ('A','B','onset'):
        rows=out[name]
        vals=np.array([[r[k] for k in ('uniform','raw_plus','raw_minus','plus','minus','mirror')] for r in rows])
        print(name,'means',vals.mean(0),'max error',max(r['error'] for r in rows))
        print('pairs',np.round(vals[:,[0,3,4,5]],3))
        for v in (vals,vals.reshape(6,2,-1).mean(1)):
            for i in (1,3):
                print('both pos,neg,opposite',sum(v[:,i:i+2].min(1)>0),sum(v[:,i:i+2].max(1)<0),sum(v[:,i]*v[:,i+1]<0))
            print('mirror positive',sum(v[:,-1]>0))
    (ROOT/'mirror_reward_balance98.json').write_text(json.dumps(out,indent=2))
