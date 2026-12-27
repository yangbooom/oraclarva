"""Audit the competing endpoints using the fixed one-second criterion."""
from mbe_accept import (load_trace, arc_point, angle, wrap, head_sweeps,
                        outcome, ROOT, ORDERS, np, json, Counter)
from recast_lesion import DEST,read
from score_recast_lesion import score


def stage(bend,tail,center,axis):
    events=head_sweeps(bend)
    if not events:
        return 'absent'
    start=events[0][1]
    if start==len(bend):
        return 'unfinished'
    stop=events[1][0] if len(events)>1 else len(bend)
    a=np.arange(start,stop-1000)
    if not len(a):
        return 'short_resweep' if stop<len(bend) else 'short_end'
    bad=np.r_[0,np.cumsum(abs(bend)>=10)]
    a=a[bad[a+1001]==bad[a]]
    if not len(a):
        return 'bent'
    def advances(pos):
        return np.logical_and.reduce([((pos[u+500]-pos[u])*axis[u]).sum(1)>0
                                      for u in (a,a+500)])
    t,c=advances(tail),advances(center)
    if (t&c).any():
        return 'run'
    if t.any() and c.any():
        return 'async'
    if t.any():
        return 'tail_only'
    return 'center_only' if c.any() else 'neither'


def measure(x):
    xy=x[:,:39].reshape(-1,13,3)[:,:,:2]
    mid=arc_point(xy,.5)
    axis=mid-xy[:,-1]
    args=(wrap(angle(xy[:,0]-mid)-angle(axis)),xy[:,-1],xy.mean(1),axis)
    status=outcome(*args)[0]
    label=stage(*args)
    assert (status=='run')==(label=='run')
    return status,label


if __name__=='__main__':
    ref=json.loads((ROOT/'accept.json').read_text())
    rows={}
    for s in range(6):
        for o in ORDERS:
            for e,i,j,h in np.ndindex(2,2,2,2):
                tag,x,_=load_trace(s,o,e,i,'AB'[j],2*h-1)
                rows[tag]=measure(x)
                assert rows[tag][0]==ref[tag]['status']
    assert rows.keys()==ref.keys()
    print(Counter(rows.values()),flush=True)
    assert score()['physical_runs']==27
    pairs=[]
    for r in json.loads((DEST/'panel.json').read_text()):
        tag=r['tag']
        a=measure(read(tag))
        if r['tick']>=0:
            with np.load(DEST/('-'.join(map(str,tag))+'.npz')) as z:
                b=measure(z['trace'])
        else:
            b=a
        pairs.append((tag,a,b))
    print(Counter((a[1],b[1]) for _,a,b in pairs))
    print(Counter((a[0],b[0]) for _,a,b in pairs))
    print([sum((b[0]=='run')-(a[0]=='run') for tag,a,b in pairs if tag[0]==s) for s in range(6)])
    (ROOT/'alignment.json').write_text(json.dumps(dict(rows=rows,pairs=pairs),indent=2))
