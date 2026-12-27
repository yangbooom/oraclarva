"""Check both A and B movement panels before scoring reward specificity."""
from matched_a import SOURCE,DEST,ORDERS,ARMS,ix,graph_for,json,np
from verify_matched_movement import stats,paired,components,classify


def contrasts(a,b):
    for arm in ARMS:
        for p in (a,b):
            if p[arm].shape!=(6,2) or not np.isfinite(p[arm]).all():
                raise ValueError('incomplete paired orders')
    x=(a['A+']-a['omit'])-(b['A+']-b['omit'])
    y=(b['B+']-b['omit'])-(a['B+']-a['omit'])
    reciprocal=a['A+']-a['B+']+b['B+']-b['A+']
    np.testing.assert_allclose(x+y,reciprocal,rtol=0,atol=1e-9)
    joint=int(((x.mean(1)>0)&(y.mean(1)>0)).sum())
    return dict(A=stats(x),B=stats(y),sum=stats(reciprocal),joint=joint,
                M4=stats(a['A+']-a['B+']),reciprocal_B=stats(b['B+']-b['A+']),
                supported=bool(joint>=5 and x.mean()>0 and y.mean()>0))


def read(s,hashes):
    refs=json.loads((SOURCE/f'{s}.json').read_text())
    trials=[t for root in (ix.FIRST,ix.SECOND)
            for t in json.loads((root/'intact/paired'/f'{s}.json').read_text())['trials']]
    channels={odor:{t['channels'] for t in trials if t['odor']==odor} for odor in 'AB'}
    assert channels['A'].isdisjoint(channels['B'])
    rows={}
    for o in ORDERS:
        for g in ARMS:
            digest=ix.base.digest(graph_for(s,o,g))
            for k in (-1,1):
                r,=[r for r in refs if (r['order'],r['arm'],r['sign'])==(o,g,k)]
                assert r['seed']==s and r['graph']==digest and channels['B']=={r['channels']}
                name=f'{s}-{o}-{g}-{k}.npz'
                for odor,folder in zip('AB',(DEST,SOURCE)):
                    with np.load(folder/name) as z:
                        x=z['trace']
                        if odor=='A':
                            assert z['graph'].item()==digest and z['gy'].item()==5000*k
                            assert hashes[s]['original']==z['channels'].item()
                            assert channels['A']=={hashes[s]['canonical']}
                    assert x.shape==(20000,46) and np.isfinite(x).all() and np.isin(x[:,39:],[0,1]).all()
                    m=components(x)
                    h=classify(x,k)
                    if odor=='B':
                        assert m==r['metrics'] and h==r['heading']
                    np.testing.assert_allclose(m['center'],x[-1,1:39:3].mean()*1e6,atol=1e-9,rtol=0)
                    rows[odor,s,o,g,k]=dict(**m,first=h['first5']*k)
    return rows


def score():
    from verify_matched_channels import audit
    hashes=audit()
    rows={k:v for s in range(6) for k,v in read(s,hashes).items()}
    report={}
    for metric in next(iter(rows.values())):
        a,b=[paired({k[1:]:v[metric] for k,v in rows.items() if k[0]==odor}) for odor in 'AB']
        if metric=='center':
            for k,v in json.loads((SOURCE/'report.json').read_text()).items():
                np.testing.assert_array_equal(v,b[k])
        result=contrasts(a,b)
        result['arms']={odor:{arm:stats(panel[arm]) for arm in ARMS}
                        for odor,panel in zip('AB',(a,b))}
        report[metric]=result
        print(metric,[(round(result[k]['mean'],3),result[k]['positive']) for k in ('A','B','sum')],result['joint'])
    for key in ('A','B','sum','M4','reciprocal_B'):
        parts=[np.array(report[m][key]['orders']) for m in ('forward','backward','lateral')]
        np.testing.assert_allclose(sum(parts),report['center'][key]['orders'],rtol=0,atol=1e-8)
    (DEST/'report.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    score()
