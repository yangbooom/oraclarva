"""Attribute final Y movement and second sweep timing in crossed replays."""
from hold_history import OUT,SOURCE,DEST,cases,np,json
from verify_t1_history import split
from mbe_accept import arc_point,angle,wrap,head_sweeps
from indexed_kinematics import components
from uniform_order import first


def effect(y):
    r=split(y)
    h,b=[float(np.mean(r[k])) for k in ('history','body')]
    return dict(history=h,body=b,interaction=r['interaction'],dominant=abs(h)>abs(b))


def sweep(x):
    xy=x[:,:39].reshape(-1,13,3)[:,:,:2]
    mid=arc_point(xy,.5)
    events=head_sweeps(wrap(angle(xy[:,0]-mid)-angle(mid-xy[:,-1])))
    return int(events[1][0]) if len(events)>1 else None


def score(key):
    tag='-'.join(map(str,key))
    x=np.empty((2,2,20000,55))
    for i,j in np.ndindex(2,2):
        with np.load(OUT/f'{tag}_{i}{j}.npz') as z:
            x[i,j]=z['trace']
            if not i and not j:
                onset=z['onset']
            np.testing.assert_array_equal(onset,z['onset'])
        if i==j:
            with np.load((SOURCE,DEST)[i]/f'{tag}.npz') as z:
                np.testing.assert_array_equal(x[i,j,:,:46],z['trace'])
    np.testing.assert_array_equal(x[0,:,:,46:],x[1,:,:,46:])
    y=np.array([[components(v[:,:46])['center'] for v in row] for row in x])
    second=[[sweep(v) for v in row] for row in x]
    a,b=x[0,0],x[1,1]
    body=first((a[:,:39]!=b[:,:39]).any(1))
    cast=first((a[:,51:53]!=b[:,51:53]).any(1))
    sensory=first((a[:,53:]!=b[:,53:]).any(1))
    pdm=first(a[:,50]!=b[:,50])
    assert pdm==onset[6] and body<sensory<=onset[3]/10<pdm<=cast
    timing=dict(body=body,odor=sensory,orn=onset[3]/10,pdm=pdm,cast=cast)
    return dict(key=key,**effect(y),y=y.tolist(),second=second,timing=timing)


if __name__=='__main__':
    rows=[score(k) for k in cases()]
    for r in rows:
        print(r['key'],round(r['history'],2),round(r['body'],2),r['second'],r['timing'])
    counts=[sum(r['dominant'] for r in rows if r['key'][0]==s) for s in (2,3)]
    print(counts)
    (OUT/'report.json').write_text(json.dumps(dict(rows=rows,counts=counts),indent=2))
