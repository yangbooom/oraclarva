"""First repeat sweep on matched loaded graphs with or without reward or gradient."""
from matched_field import DEST,SOURCE,ORDERS,ARMS,graph_for,ix,json,np
from matched_a import DEST as A
from mbe_phase import phase
from mbe_accept import arc_point,angle,wrap,head_sweeps
from indexed_kinematics import components
from collections import Counter


def classify(bend,cast,a1):
    events=head_sweeps(bend)
    if len(events)<2:
        return dict(status='single' if events else 'absent')
    start,end,u=events[0]
    t,_,v=events[1]
    peak=start+int(np.argmax(abs(bend[start:end])))
    p=phase(t,np.flatnonzero(a1))
    status=('detected' if cast[peak+1:t].any() else 'opposite' if u*v<0
            else 'unbracketed' if p is None else 'eligible')
    return dict(status=status,peak=peak,second=t,phase=p)


def summary(rows):
    vectors=[]
    seeds=[]
    for s in range(6):
        ps=[r['phase'] for r in rows if r['seed']==s and r['status']=='eligible']
        if not ps:
            seeds.append(None)
            continue
        z=np.exp(2j*np.pi*np.array(ps)).mean()
        vectors.append(z)
        seeds.append(dict(n=len(ps),mean=float(np.angle(z)/(2*np.pi)%1),R=float(abs(z))))
    R=float(abs(np.mean(vectors))) if vectors else None
    good=sum(r is not None and .32<=r['mean']<=.52 for r in seeds)
    return dict(counts=Counter(r['status'] for r in rows),seeds=seeds,R=R,good=good,
                supported=good>=5 and R>=.7)


def collect(uniform=True):
    rows=[]
    for s in range(6):
        records=json.loads((SOURCE/f'{s}.json').read_text())
        for o in ORDERS:
            for arm in ARMS:
                tag=f'{s}-{o}-{arm}'
                digest=ix.base.digest(graph_for(s,o,arm))
                fields=[(A,'A',-1),(A,'A',1),(SOURCE,'B',-1),(SOURCE,'B',1)]
                if uniform:
                    fields.append((DEST,'uniform',0))
                for root,field,k in fields:
                    r,=[v for v in records if (v['order'],v['arm'],v['sign'])==(o,arm,k or 1)]
                    assert r['graph']==digest and r['seed']==s
                    name=tag+(f'-{k}' if k else '')+'.npz'
                    with np.load(root/name) as z:
                        x=z['trace']
                        if root==SOURCE:
                            assert components(x)==r['metrics']
                        else:
                            assert z['graph'].item()==digest and z['gy'].item()==5000*k
                            assert (z['channels'].item()==r['channels'])==(k==0)
                    assert x.shape==(20000,46) and np.isfinite(x).all()
                    xy=x[:,:39].reshape(-1,13,3)[:,:,:2]
                    mid=arc_point(xy,.5)
                    bend=wrap(angle(xy[:,0]-mid)-angle(mid-xy[:,-1]))
                    rows.append(dict(seed=s,order=o,arm=arm,field=field,k=k,
                                     **classify(bend,x[:,45],x[:,39])))
    return rows


if __name__=='__main__':
    rows=collect()
    assert len(rows)==180
    groups={}
    for arm in ARMS:
        for field in ('A','B','uniform','gradients'):
            subset=[r for r in rows if r['arm']==arm and
                    (r['field']==field or (field=='gradients' and r['field']!='uniform'))]
            report=summary(subset)
            groups[arm+'_'+field]=report
            print(arm,field,report['counts'],report['good'],report['R'])
    (DEST/'report.json').write_text(json.dumps(dict(rows=rows,groups=groups),indent=2))
