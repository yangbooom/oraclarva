"""Score the predeclared B-specific mirror comparison with both orders retained."""
from odor_occupancy import SOURCE,OUT,ARMS,ORDERS,np,json,graph_for,ix
from indexed_kinematics import components
from audit_first_heading import classify


def compare(old,new):
    if any(x.shape!=(6,2) or not np.isfinite(x).all() for x in (old,new)):
        raise ValueError('incomplete paired panel')
    a,b=old.mean(1),new.mean(1)
    good=int(((b>0)&(b>a)).sum())
    return dict(old=a.tolist(),new=b.tolist(),joint=good,
                old_mean=float(a.mean()),new_mean=float(b.mean()),
                supported=bool(good>=5 and b.mean()>0 and b.mean()>a.mean()))


def score():
    outcomes={}
    for s in range(6):
        refs=json.loads((SOURCE/f'{s}.json').read_text())
        for o in ORDERS:
            for g in ARMS:
                digest=ix.base.digest(graph_for(s,o,g))
                for k in (-1,1):
                    name=f'{s}-{o}-{g}-{k}.npz'
                    r,=[r for r in refs if (r['order'],r['arm'],r['sign'])==(o,g,k)]
                    with np.load(OUT/name) as z,np.load(SOURCE/name) as ref:
                        assert z['graph'].item()==digest==r['graph']
                        assert z['channels'].item()==r['channels'] and z['gy']==k*5000
                        pair=ref['trace'],z['trace']
                    for arm,x in enumerate(pair):
                        assert x.shape==(20000,46) and np.isin(x[:,39:],(0,1)).all()
                        m=components(x)
                        if arm==0:
                            assert m==r['metrics']
                        outcomes[arm,s,o,g,k]=dict(**m,first=classify(x,k)['first5']*k)
    results={}
    for metric in ('center','forward','backward','lateral','tail','first'):
        def contrast(arm,s,o):
            return sum(k*sign*outcomes[arm,s,o,g,k][metric]
                       for g,sign in zip(ARMS,(1,-1)) for k in (-1,1))
        panels=[np.array([[contrast(arm,s,o) for o in ORDERS] for s in range(6)]) for arm in range(2)]
        if metric=='center':
            np.testing.assert_allclose(panels[0],json.loads((SOURCE/'report.json').read_text())['reward_vs_blank'],atol=1e-8,rtol=0)
        results[metric]=compare(*panels)
        print(metric,results[metric]['old_mean'],results[metric]['new_mean'],results[metric]['joint'])
    for key in ('old','new'):
        np.testing.assert_allclose(results['center'][key],sum(np.array(results[m][key]) for m in ('forward','backward','lateral')),atol=1e-8,rtol=0)
    print(results['center'])
    (OUT/'report.json').write_text(json.dumps(results,indent=2))


if __name__=='__main__':
    score()
