"""Score the complete seed x order x sugar source x reward placement panel."""
from sugar_cross import OUT,GAP,ORDERS,ix,np,json,graph_for,sha256
from matched_delay import A
from verify_matched_movement import components,stats


def summary(x):
    if x.shape!=(6,2,2,3) or not np.isfinite(x).all():
        raise ValueError('expected six seeds, two orders, two sources and A/B/gap')
    a,b,gap=np.moveaxis(x,-1,0)
    delta=a-b
    np.testing.assert_allclose(delta,(a-gap)-(b-gap),rtol=0,atol=1e-9)
    by_event=delta.mean(1)
    joint=int((by_event>0).all(1).sum())
    out=dict(event_means=by_event.mean(0).tolist(),joint=joint,
             robust=bool(joint>=5 and (by_event.mean(0)>0).all()))
    for key,v in [('M4',delta),('A',a-gap),('negative_B',gap-b)]:
        out[key]=dict(balanced=stats(v.mean(2)),by_event=stats(v.mean(1)),
                      order_difference=stats(v[:,0]-v[:,1]),
                      pattern_difference=stats(v[:,:,0]-v[:,:,1]),raw=v.tolist())
    return out


def collect(s):
    meta=json.loads((OUT/f'{s}.json').read_text())
    gaps=json.loads((GAP/f'{s}.json').read_text())
    records={}
    for j,o in enumerate(ORDERS):
        for i,g in enumerate(('A+','B+')):
            tag=f'{s}-{o}-{g}'
            r,=[v for v in meta if (v['order'],v['group'])==(o,g)]
            assert r['donor']!=g and r['donor'] in ('A+','B+')
            with np.load(GAP/f"{s}-{o}-{r['donor']}.npz") as z:
                assert r['events']==sha256(z['hits']).hexdigest()
            gap,=[v for v in gaps if (v['order'],v['group'])==(o,g)]
            assert gap['paired']==r['paired']==ix.base.digest(graph_for(s,o,g))
            assert r['graph']==ix.base.digest(OUT/f'{tag}.olb')
            assert gap['graph']==ix.base.digest(GAP/f'{tag}.olb')
            for k in (-1,1):
                name=f'{tag}-{k}.npz'
                for folder,digest,source,arm in (
                        (A,r['paired'],g,i),(OUT/'movement',r['graph'],r['donor'],i),
                        (GAP/'movement',gap['graph'],g,2)):
                    with np.load(folder/name) as z:
                        assert z['graph'].item()==digest and z['gy'].item()==k*5000
                        if folder==A:
                            channels=z['channels'].item()
                        assert z['channels'].item()==channels
                        x=z['trace']
                    assert x.shape==(20000,46) and np.isin(x[:,39:],[0,1]).all()
                    m=components(x)
                    m['trunk']=float(x[-1,13:33:3].mean()*1e6)
                    m['late_center']=float(x[-5000:,1:39:3].mean()*1e6)
                    m['late_tail']=float(x[-5000:,37].mean()*1e6)
                    m['late_trunk']=float(x[-5000:,13:33:3].mean()*1e6)
                    key=(j,o.index(source[0]),arm,k)
                    assert key not in records
                    records[key]=m
    assert len(records)==24
    return records


def main():
    panels=[collect(s) for s in range(6)]
    report={}
    prior=json.loads((GAP/'report.json').read_text())
    for name in next(iter(panels[0].values())):
        x=np.zeros((6,2,2,3))
        for s,panel in enumerate(panels):
            for (j,e,i,k),r in panel.items():
                x[s,j,e,i]+=k*r[name]
        if name in prior:
            for i,key in enumerate(('A','B')):
                orig=np.column_stack([x[:,j,i^j,i]-x[:,j,i^j,2] for j in range(2)])
                np.testing.assert_allclose(orig,prior[name][key]['orders'],atol=1e-9,rtol=0)
        result=summary(x)
        result['panel']=x.tolist()
        report[name]=result
        print(name,np.round(result['event_means'],2),result['joint'],
              [(k,round(result[k]['balanced']['mean'],2),result[k]['balanced']['positive'])
               for k in ('M4','A','negative_B')])
    (OUT/'report.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
