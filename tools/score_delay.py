"""Check temporal pairing with identical reward events in each arm."""
from delay_movement import OUT,DEST,A,ix,np,json,ORDERS,graph_for
from verify_matched_movement import components,stats,classify


def contrasts(v):
    if v.shape!=(6,2,2,2) or not np.isfinite(v).all():
        raise ValueError('expected six seeds, two orders, A+/B+, paired/gap')
    a,b=(v[:,:,i,0]-v[:,:,i,1] for i in range(2))
    paired,gap=(v[:,:,0,i]-v[:,:,1,i] for i in range(2))
    np.testing.assert_allclose(a-b,paired-gap,atol=1e-9,rtol=0)
    # AB: A+ is first. BA: B+ is first. Same odor order within each pair.
    slot=gap*np.array([1,-1])
    return dict(first_vs_second_gap=stats(slot),A=stats(a),B=stats(b),B_negative=stats(-b),paired=stats(paired),
                gap=stats(gap),timing=stats(a-b))


def main():
    data={}
    for s in range(6):
        logs=json.loads((OUT/f'{s}.json').read_text())
        slot={}
        for j,o in enumerate(ORDERS):
            for i,g in enumerate(('A+','B+')):
                r,=[v for v in logs if (v['order'],v['group'])==(o,g)]
                tag=f'{s}-{o}-{g}'
                assert r['paired']==ix.base.digest(graph_for(s,o,g))
                assert r['graph']==ix.base.digest(OUT/f'{tag}.olb')
                with np.load(OUT/f'{tag}.npz') as z:
                    hits=z['hits']
                assert hits.shape==(3,20000,4) and np.isin(hits,[0,1]).all()
                assert hits.sum((1,2)).tolist()==r['events']
                np.testing.assert_array_equal(hits,slot.setdefault(o.index(g[0]),hits))
                for k in (-1,1):
                    name=f'{tag}-{k}.npz'
                    with np.load(A/name) as orig,np.load(DEST/name) as gap:
                        assert orig['channels'].item()==gap['channels'].item()
                        for h,z in enumerate((orig,gap)):
                            assert z['gy'].item()==k*5000 and z['graph'].item()==r[('paired','graph')[h]]
                            x=z['trace']
                            assert x.shape==(20000,46) and np.isin(x[:,39:],[0,1]).all()
                            m=components(x)
                            m['first']=classify(x,k)['first5']*k
                            m['trunk']=x[-1,13:33:3].mean()*1e6
                            for key,value in m.items():
                                data.setdefault(key,np.zeros((6,2,2,2)))[s,j,i,h]+=k*value
    report={key:contrasts(v) for key,v in data.items()}
    ref=json.loads((A/'report.json').read_text())
    for key,r in report.items():
        if key!='trunk':
            np.testing.assert_allclose(r['paired']['orders'],ref[key]['M4']['orders'],atol=1e-9,rtol=0)
        print(key,[(name,round(r[name]['mean'],3),r[name]['positive']) for name in ('A','B','gap','timing')])
    (OUT/'report.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
