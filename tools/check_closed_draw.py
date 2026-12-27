"""Verify the intact B alternate sensory key against frozen graphs and paired traces."""
from relay_closed_draw import OUT,ix,components,contrast,np,json
from audit_first_heading import classify
from uniform_order import first


def score():
    rows=[]
    for s in range(6):
        records=json.loads((OUT/f'{s}.json').read_text())
        assert len(records)==8
        for r in records:
            l,g,k=r['slot'],r['group'],r['sign']
            tag=f'{s}-{l}-{g}-{k}'
            assert r['seed']==s and ix.base.digest(ix.GRAPHS/f'{s}-{l}-{g}.olb')==r['graph']
            root=(ix.FIRST,ix.SECOND)[l-1]
            with np.load(root/'intact/paired'/f'seed{s}'/f'{g}B_{k}.npz') as z:
                a=z['trace']
            with np.load(OUT/f'{tag}.npz') as z:
                b=z['trace']
            assert components(a)==r['original'] and components(b)==r['alternate']
            t=first((a[:,:39]!=b[:,:39]).any(1))
            with np.load(OUT.parent/f'uniform_order98/{s}_{l}_{g}.npz') as z:
                u=z['trace']
                assert str(z['graph'])==r['graph']
            end=classify(u,k)['ms5'] or len(u)
            np.testing.assert_array_equal(a[:end,:39],u[:end,:39])
            early=first((b[:end,:39]!=u[:end,:39]).any(1))
            rows.append(dict(early=early,key=(s,l,g,k),first=t,original=classify(a,k),alternate=classify(b,k)))
    assert len({r['key'] for r in rows})==48
    result={}
    for arm in ('original','alternate'):
        x=contrast({r['key']:r[arm]['y_um'] for r in rows})
        print(arm,x.round(3),x.mean(0),x.mean(),(x.mean(1)>0).sum())
        result[arm]=x.tolist()
    old,new=map(np.asarray,result.values())
    np.testing.assert_allclose(old,np.array(json.loads((OUT.parent/'relay_movement98/orders.json').read_text())['original']),atol=1e-9,rtol=0)
    print('sign equality',np.sum(np.sign(old)==np.sign(new),axis=0),
          np.sum(np.sign(old.mean(1))==np.sign(new.mean(1))))
    print('before uniform heading',sum(r['early'] is not None for r in rows))
    print('position changes',sum(r['first'] is not None for r in rows))
    for name in ('first5','ms5','center'):
        print(name,sum(r['original'][name]!=r['alternate'][name] for r in rows))
    (OUT/'verified.json').write_text(json.dumps(dict(rows=rows,scores=result),indent=2))


if __name__=='__main__':
    score()
