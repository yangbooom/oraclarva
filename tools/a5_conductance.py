"""Frozen upstream events. Stop inference at the first inconsistent A5 spike."""
from longitudinal_a5 import DEST,inputs,json,np

MODES=('current','gate','all')
GAPS=(5.,10.,15.)


def compare(currents,observed):
    # mV relative to rest. R=100 MOhm, dt/tau=.05. Currents in nA.
    n=len(observed)
    if currents.shape!=(n,5) or not np.isfinite(currents).all() or (currents[:,1:]>0).any():
        raise ValueError('invalid currents')
    gaps=np.array([1.,*GAPS,*GAPS])
    v=np.zeros(7)
    low=np.zeros(7)
    changed=np.full(7,-1)
    ready=0
    total=5*currents.sum(1)
    coeff=np.column_stack((np.zeros(n),np.repeat(currents[:,4:5],3,axis=1),
                           np.repeat(currents[:,1:].sum(1)[:,None],3,axis=1)))
    denom=1-5*coeff/gaps
    for i in range(n):
        if i<ready:
            continue
        v=(.95*v+total[i])/denom[i]
        low=np.minimum(low,np.where(changed<0,v,0))
        changed[(changed<0)&((v>=15)!=observed[i])]=i
        if observed[i]:
            ready=i+3
            v.fill(0)
    assert changed[0]==-1
    return changed,low-65


def main():
    rows=json.loads((DEST/'restart.json').read_text())
    for r in rows:
        tag='-'.join(str(r[j]) for j in ('seed','order','arm','sign'))
        with np.load(DEST/f'axial-{tag}.npz') as z:
            y=z['events']
        changed,low=compare(inputs(y),y[:,2])
        r.update(changed=changed.tolist(),low=low.tolist())
        if r['status']=='missing':
            print(tag,r['t'],changed,low.round(2))
    changes=np.array([r['changed'] for r in rows])
    print('different',(changes>=0).sum(0),'lowest',np.min([r['low'] for r in rows],0))
    (DEST/'conductance.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
