"""Additive regional contributions to signed advance by A5-to-A1 phase."""
from run_brain_crawl import ROOT,SEGS,interval_audit,np
base=ROOT/'data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98'
rows=[]
for s in range(6):
    with np.load(base/f'seed{s}.npz') as z:
        e={n:z['spikes_'+n] for n in SEGS}
        p=z['nodes_um'].astype(float)
        c=z['casts']
    for a,b in interval_audit(e)[0]:
        times=np.array([a]+[int(v[(a<v)&(v<b)].item()) for v in (e[n] for n in SEGS[2:])]+[b])
        dt=np.diff(times)
        if not np.all((300<=dt[:4])&(dt[:4]<=900)):continue
        t=np.r_[a,np.arange((a//10+1)*10,b,10),b]
        f=(t%10/10)[:,None,None]
        nodes=p[t//10]*(1-f)+p[t//10+1]*f
        axis=nodes[:-1,6]-nodes[:-1,12]
        axis/=np.linalg.norm(axis,axis=1)[:,None]
        d=(np.diff(nodes,axis=0)*axis[:,None,:]).sum(2)/13
        q=d.sum(1)
        regions=np.column_stack([d[:,:4].sum(1),d[:,4:9].sum(1),d[:,9:].sum(1)])
        w=np.maximum(0,np.minimum(t[1:],times[1:,None])-np.maximum(t[:-1],times[:-1,None]))/np.diff(t)
        x=np.stack([w@(regions*(q>0)[:,None]),w@(regions*(q<=0)[:,None])])
        np.testing.assert_allclose(x.sum((1,2)),[q.clip(0).sum(),q.clip(max=0).sum()],atol=1e-8)
        rows.append((s,int(any((c>=a)&(c<b))),dt,x,a))
assert len(rows)==97
for window in ('all','period'):
    print(window)
    diffs=[]
    for s in range(6):
        g=[r for r in rows if r[0]==s and (window=='all' or 3750<=r[2].sum()<=6120)]
        sides=[[r for r in g if r[1]==k] for k in (0,1)]
        if not all(sides):
            print('skip',s,list(map(len,sides)));continue
        u=np.array([np.mean([r[3] for r in v],0) for v in sides])
        dx=u[1]-u[0]
        diffs.append(dx)
        print(s,list(map(len,sides)),u.sum((2,3)).round(2),dx.sum((0,2)).round(1),dx.sum((0,1)).round(1))
        if s==1:print('seed1',dx.round(2))
    v=np.mean(diffs,0)
    print('mean phases',v.sum(2).round(2),'regions',v.sum(1).round(2),'total',v.sum((1,2)).round(2),'net',v.sum(0).round(2))
rate=[]
for s in range(6):
    u=np.stack([np.mean([r[3].sum(0).sum(1)*1000/r[2] for r in rows if r[:2]==(s,k)],0) for k in (0,1)])
    rate.append(u[1]-u[0])
print('mean rate diff',np.mean(rate,0).round(2),'negative counts',(np.array(rate)<0).sum(0))
