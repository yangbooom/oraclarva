"""Prespecified j1 input restoration contrasts. Seed is the unit of replication."""
from mbe_restore import OUT, CROSS, GAP, ORDERS, ix, paths, np, json
from verify_matched_movement import components


def summarize(x, directional=False):
    if x.shape!=(6,2,2,2) or not np.isfinite(x).all():
        raise ValueError('expected seed x odor x order x event')
    y=x.mean((2,3))
    d=y[:,0]-y[:,1]
    pos,neg=int((d>0).sum()),int((d<0).sum())
    return dict(A=float(y[:,0].mean()),B=float(y[:,1].mean()),seed=d.tolist(),
                mean=float(d.mean()),positive=pos,negative=neg,
                supported=bool((pos>=5 and d.mean()>0) or
                               (not directional and neg>=5 and d.mean()<0)))


def brain():
    effects=np.empty((6,2,2,2,2))
    for s,j,e in np.ndindex(6,2,2):
        rates=[]
        for odor in ('blank','A','B'):
            with np.load(OUT/f'{s}-{ORDERS[j]}-{e}-{odor}.npz') as z:
                x=z['events']
            assert x.shape==(4000,2,9) and (x>=0).all()
            if odor=='blank':
                pre=x[:1000]
            np.testing.assert_array_equal(pre,x[:1000])
            delta=(x[1000:3000,0]-x[1000:3000,1]).sum(0)/2
            rates.append([delta[7:].sum(),delta[4]])
        effects[s,:,j,e]=np.asarray(rates[1:])-rates[0]
    return {name:summarize(effects[...,i]) for i,name in enumerate(('j1','PDM'))}


def movement():
    original=np.asarray(json.loads((CROSS/'two_odors.json').read_text())['center']['panel'])
    assert original.shape==(6,2,2,2,3)
    restored=np.zeros_like(original[...,0])
    for s in range(6):
        rows=json.loads((OUT/f'{s}.json').read_text())
        for j,o in enumerate(ORDERS):
            for e in (0,1):
                row,=[r for r in rows if (r['order'],r['event'])==(o,e)]
                assert row['hashes']==[ix.base.digest(p) for p in paths(s,o,e)]
                for i,odor in enumerate('AB'):
                    for k in (-1,1):
                        gap=GAP/('movement','movement_b')[i]/f'{s}-{o}-{o[e]}+-{k}.npz'
                        path=gap if row['reuse']=='gap' else OUT/f'{s}-{o}-{e}-{odor}-{k}.npz'
                        with np.load(path) as z,np.load(gap) as ref:
                            assert z['graph'].item()==row['hashes'][2]
                            assert z['channels'].item()==ref['channels'].item()
                            assert z['gy'].item()==ref['gy'].item()==k*5000
                            x=z['trace']
                        assert x.shape==(20000,46) and np.isfinite(x).all()
                        restored[s,i,j,e]+=k*components(x)['center']
                    if row['reuse']=='gap':
                        assert restored[s,i,j,e]==original[s,i,j,e,2]
    return summarize(restored-original[...,0],directional=True)


if __name__=='__main__':
    report=brain()
    print(report,flush=True)
    report['movement']=movement()
    print(report['movement'])
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
