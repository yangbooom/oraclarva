"""Resolve the front and rear contribution to apparent repeat sweeps."""
from mbe_accept import load_trace,arc_point,wrap,angle,head_sweeps,ROOT,np,json,Counter


def decompose(front,rear,p,t):
    a,b=[float(wrap(np.diff(v[p:t+1])).sum()) for v in (front,rear)]
    bend=wrap(front-rear)
    np.testing.assert_allclose(wrap(bend[p]+a-b),bend[t],atol=1e-8)
    return dict(front=a,rear=b,dominant='rear' if abs(b)>abs(a) else 'front',
                direction='opposite' if bend[p]*bend[t]<0 else 'same')


if __name__=='__main__':
    ref=json.loads((ROOT/'resweep_detector.json').read_text())
    prior=json.loads((ROOT/'accept.json').read_text())
    rows={}
    for tag,r in ref.items():
        s,o,e,odor,tail=tag.split('-',4)
        k,i=map(int,tail.rsplit('-',1))
        key,x,_=load_trace(int(s),o,int(e),i,odor,k)
        assert key==tag
        xy=x[:,:39].reshape(-1,13,3)[:,:,:2]
        mid=arc_point(xy,.5)
        front,rear=angle(xy[:,0]-mid),angle(mid-xy[:,-1])
        p,t=prior[tag]['peak'],prior[tag]['finish']
        assert head_sweeps(wrap(front-rear))[1][0]==t
        rows[tag]=dict(decompose(front,rear,p,t),detected=bool(r['strictly_between']))
    assert len(rows)==98
    print(Counter((r['detected'],r['dominant'],r['direction']) for r in rows.values()))
    (ROOT/'axes.json').write_text(json.dumps(rows,indent=2))
