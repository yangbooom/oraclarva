"""Odor-specific timing contrasts and unsigned activity on matched A and B probes."""
from sugar_b import SOURCE,OUT,GAP,ORDERS,graph_for,ix,json,np
from matched_delay import A
from score_pregoro import trains
from verify_matched_movement import components,stats
from hashlib import sha256


def measure(x):
    if x.shape!=(20000,46) or not np.isfinite(x).all() or not np.isin(x[:,39:],[0,1]).all():
        raise ValueError('invalid 20-second probe')
    m=components(x)
    xy=x[:,:39].reshape(-1,13,3)[:,:,:2].mean(1)
    m['distance']=float(np.linalg.norm(np.diff(xy,axis=0),axis=1).sum()*1e6)
    m['waves']=len(trains(x))
    m['trunk']=float(x[-1,13:33:3].mean()*1e6)
    m['late_center']=float(x[-5000:,1:39:3].mean()*1e6)
    return m


def read(s):
    meta=json.loads((OUT/f'{s}.json').read_text())
    gaps=json.loads((GAP/f'{s}.json').read_text())
    refs=json.loads((SOURCE/f'{s}.json').read_text())
    bchannels={t['channels'] for root in (ix.FIRST,ix.SECOND)
               for t in json.loads((root/f'intact/paired/{s}.json').read_text())['trials'] if t['odor']=='B'}
    rows={}
    for j,o in enumerate(ORDERS):
        for i,g in enumerate(('A+','B+')):
            tag=f'{s}-{o}-{g}'
            r,=[v for v in meta if (v['order'],v['group'])==(o,g)]
            gap,=[v for v in gaps if (v['order'],v['group'])==(o,g)]
            assert r['donor']==('B+' if i==0 else 'A+')
            with np.load(GAP/f"{s}-{o}-{r['donor']}.npz") as z:
                assert sha256(z['hits']).hexdigest()==r['events']
            assert r['paired']==gap['paired']==ix.base.digest(graph_for(s,o,g))
            assert r['graph']==ix.base.digest(OUT/f'{tag}.olb')
            assert gap['graph']==ix.base.digest(GAP/f'{tag}.olb')
            for k in (-1,1):
                ref,=[t for t in refs if (t['order'],t['arm'],t['sign'])==(o,g,k)]
                assert ref['graph']==r['paired'] and bchannels=={ref['channels']}
                name=f'{tag}-{k}.npz'
                with np.load(A/name) as z:
                    ach=z['channels'].item()
                assert ach!=ref['channels']
                for base,graph,donor,arm in ((None,r['paired'],g,i),(OUT,r['graph'],r['donor'],i),
                                             (GAP,gap['graph'],g,2)):
                    for odor,ch in enumerate((ach,ref['channels'])):
                        folder=(A,SOURCE)[odor] if base is None else base/('movement','movement_b')[odor]
                        with np.load(folder/name) as z:
                            if folder!=SOURCE:
                                assert z['graph'].item()==graph and z['channels'].item()==ch and z['gy'].item()==5000*k
                            m=measure(z['trace'])
                        if folder==SOURCE:
                            assert all(m[key]==value for key,value in ref['metrics'].items())
                        key=odor,j,o.index(donor[0]),arm,k
                        assert key not in rows
                        rows[key]=m
    if len(rows)!=48:
        raise ValueError('incomplete seed')
    return rows


def summarize(x):
    if x.shape!=(6,2,2,2,3) or not np.isfinite(x).all():
        raise ValueError('need seed x odor x order x sugar source x arm')
    a,b,gap=np.moveaxis(x,-1,0)
    u,v=a-gap,b-gap
    sa=u[:,0]-u[:,1]
    sb=v[:,1]-v[:,0]
    np.testing.assert_allclose(sa+sb,(a[:,0]-b[:,0])+(b[:,1]-a[:,1]),rtol=0,atol=1e-8)
    joint=int(((sa.mean((1,2))>0)&(sb.mean((1,2))>0)).sum())
    out=dict(joint=joint,supported=bool(joint>=5 and sa.mean()>0 and sb.mean()>0))
    for key,t in [('A_specific',sa),('B_specific',sb),('A_on_A',u[:,0]),('A_on_B',u[:,1]),
                  ('B_on_A',v[:,0]),('B_on_B',v[:,1]),('B_reciprocal',b[:,1]-a[:,1])]:
        out[key]=stats(t.mean(2))
        out[key]['by_source']=t.mean(1).tolist()
    return out


def motor(distance,waves):
    differences=np.array([[report['B_on_'+o]['seed'] for o in 'AB'] for report in (distance,waves)])
    if differences.shape!=(2,2,6) or not np.isfinite(differences).all():
        raise ValueError('invalid motor comparison')
    n=int((differences<0).all((0,1)).sum())
    return dict(joint=n,means=differences.mean(2).tolist(),supported=bool(n>=5 and (differences.mean(2)<0).all()))


def main():
    rows=[read(s) for s in range(6)]
    ref=json.loads((OUT/'report.json').read_text())
    result={}
    for m in next(iter(rows[0].values())):
        x=np.zeros((6,2,2,2,3))
        for s,panel in enumerate(rows):
            for (odor,j,e,i,k),r in panel.items():
                x[s,odor,j,e,i]+=r[m]*(.5 if m in ('distance','waves') else k)
        if m in ref:
            np.testing.assert_array_equal(x[:,0],ref[m]['panel'])
        report=summarize(x)
        report['panel']=x.tolist()
        result[m]=report
        print(m,[(k,round(report[k]['mean'],3),report[k]['positive']) for k in
                 ('A_specific','B_specific','B_on_A','B_on_B')],report['joint'])
    result['motor']=motor(result['distance'],result['waves'])
    print(result['motor'])
    (OUT/'two_odors.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
