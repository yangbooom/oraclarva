"""Competing physical events after the first head sweep, exploratory only."""
from audit_turn_transfer import arc_point,angle,wrap,head_sweeps
from mbe_restore import A,B,CROSS,GAP,OUT,paths,ORDERS,np,json
from score_mbe_panel import ROOT,Counter


def outcome(bend,tail,center,axis):
    sweeps=head_sweeps(bend)
    if not sweeps:
        return 'absent',None,None,None
    start,end,_=sweeps[0]
    peak=start+int(np.argmax(np.abs(bend[start:end])))
    next_sweep=sweeps[1][0] if len(sweeps)>1 else len(bend)
    run=len(bend)
    a=np.arange(end,len(bend)-1000)
    cum=np.r_[0,np.cumsum(np.abs(bend)>=10)]
    ok=cum[a+1001]==cum[a]
    for pos in (tail,center):
        for u in (a,a+500):
            ok &= ((pos[u+500]-pos[u])*axis[u]).sum(1)>0
    if ok.any():
        run=int(a[ok][0]+1000)
    if run==next_sweep:
        label='unresolved' if run==len(bend) else 'tie'
    else:
        label='run' if run<next_sweep else 'resweep'
    return label,start,peak,min(run,next_sweep)


def load_trace(s,o,e,i,odor,k):
    base,gap,restored=paths(s,o,e)
    root=(A if odor=='A' else B) if o[e]=='A' else CROSS
    if i:
        root=GAP
    if root in (GAP,CROSS):
        root=root/('movement' if odor=='A' else 'movement_b')
    label=o[e] if i else 'A'
    path=root/f'{s}-{o}-{label}+-{k}.npz'
    if i and gap.read_bytes()!=restored.read_bytes():
        path=OUT/f'{s}-{o}-{e}-{odor}-{k}.npz'
    tag=f'{s}-{o}-{e}-{odor}-{k}-{i}'
    with np.load(path) as z,np.load(ROOT/f'{tag}.npz') as panel:
        x=z['trace']
        np.testing.assert_array_equal(x[:,45],panel['events'][:,i,5:7].any(1))
        c=panel['concentration'].mean(1)
    return tag,x,c


def read(s,o,e,i,odor,k):
    tag,x,c=load_trace(s,o,e,i,odor,k)
    xy=x[:,:39].reshape(-1,13,3)[:,:,:2]
    mid=arc_point(xy,.5)
    axis=mid-xy[:,-1]
    bend=wrap(angle(xy[:,0]-mid)-angle(axis))
    status,t,p,finish=outcome(bend,xy[:,-1],xy.mean(1),axis)
    dc=None if t is None or p+1>=len(c) else float(c[p+1]-c[t+1])
    sign='missing' if dc is None else 'flat' if abs(dc)<1e-12 else 'rise' if dc>0 else 'fall'
    return tag,dict(status=status,start=t,peak=p,finish=finish,dc=dc,sign=sign)


if __name__=='__main__':
    rows=dict(read(s,o,e,i,odor,k) for s in range(6) for o in ORDERS for e in (0,1)
              for i in (0,1) for odor in 'AB' for k in (-1,1))
    assert len(rows)==192
    print(Counter((r['status'],r['sign']) for r in rows.values()))
    for s in range(6):
        print(s,Counter(r['status'] for tag,r in rows.items() if tag.startswith(str(s)+'-')))
    (ROOT/'accept.json').write_text(json.dumps(rows,indent=2))
