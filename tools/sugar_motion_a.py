"""Contrast path length and signed local-axis progress in the archived A tests."""
from score_sugar_cross import A, GAP, OUT, ORDERS, np, json
from score_pregoro import trains


def measure(x):
    assert x.shape==(20000,46) and np.isfinite(x).all()
    p=x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    axis=p[:-1,6]-p[:-1,12]
    axis/=np.linalg.norm(axis,axis=1)[:,None]
    result={'waves':len(trains(x)), 'casts':x[:,45].sum()}
    for name,part in [('center',p),('front',p[:,:4]),('trunk',p[:,4:11]),('rear',p[:,10:])]:
        c=part.mean(1)
        d=np.diff(c,axis=0)
        f=(axis*d).sum(1)
        result[name+'_y']=c[-1,1]
        result[name+'_path']=np.linalg.norm(d,axis=1).sum()
        result[name+'_net']=np.linalg.norm(c[-1]-c[0])
        result[name+'_advance']=f.sum()
        result[name+'_positive']=np.maximum(0,f).sum()
        result[name+'_negative']=np.maximum(0,-f).sum()
        result[name+'_transverse']=np.abs(axis[:,0]*d[:,1]-axis[:,1]*d[:,0]).sum()
    return result


def main():
    prior=json.loads((OUT/'report.json').read_text())
    stats={}
    seen=set()
    for s in range(6):
        meta=json.loads((OUT/f'{s}.json').read_text())
        gaps=json.loads((GAP/f'{s}.json').read_text())
        for j,o in enumerate(ORDERS):
            for i,g in enumerate(('A+','B+')):
                r,=[v for v in meta if (v['order'],v['group'])==(o,g)]
                q,=[v for v in gaps if (v['order'],v['group'])==(o,g)]
                assert r['donor']!=g and q['paired']==r['paired']
                for k in (-1,1):
                    for root,digest,src,arm in ((A,r['paired'],g,i),(OUT/'movement',r['graph'],r['donor'],i),
                                                (GAP/'movement',q['graph'],g,2)):
                        with np.load(root/f'{s}-{o}-{g}-{k}.npz') as z:
                            assert z['gy'].item()==k*5000 and z['graph'].item()==digest
                            if root==A:
                                channel=z['channels'].item()
                            assert z['channels'].item()==channel
                            values=measure(z['trace'])
                        key=(s,j,o.index(src[0]),arm,(k+1)//2)
                        assert key not in seen
                        seen.add(key)
                        for metric,value in values.items():
                            stats.setdefault(metric,np.zeros((6,2,2,3,2)))[key]=value
    assert len(seen)==144
    for m in ('center','trunk'):
        np.testing.assert_allclose(np.diff(stats[m+'_y'],axis=-1)[...,0],prior[m]['panel'],atol=1e-8,rtol=0)
    report={}
    for m,v in stats.items():
        values=np.diff(v,axis=-1)[...,0] if m.endswith('_y') else v.mean(-1)
        seeds=values.mean((1,2))
        delta=seeds[:,:2]-seeds[:,2:]
        report[m]=dict(arms=seeds.tolist(),deltas=delta.tolist())
        print(m,'A/B/gap',seeds.mean(0).round(2),'B-gap',round(delta[:,1].mean(),3),
              int((delta[:,1]<0).sum()),delta[:,1].round(2))
    (OUT/'a_motion.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
