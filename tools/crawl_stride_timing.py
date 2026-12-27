"""Temporally match short strides and out-of-window spikes on the Step 98 archive."""
from run_brain_crawl import ROOT,SEGS,interval_audit,np,json

base=ROOT/'data/local/l1em_public_connectome/runs/control/mujoco_v1/crawl_v98'
rows=[]
for r in json.loads(base.with_suffix('.json').read_text())['runs']:
    s=r['seed']
    with np.load(base/f'seed{s}.npz') as z:
        e={n:z['spikes_'+n] for n in SEGS}
        p=z['nodes_um'].astype(float)
        c=z['casts']
        y=z['center_um'].astype(float)
    cycles,bad=interval_audit(e)
    assert len(cycles)==r['all_cycles']['cycles'] and bad==r['rejection_reasons']
    for a,b in cycles:
        times=[a]+[int(v[(a<v)&(v<b)].item()) for v in (e[n] for n in SEGS[2:])]
        dt=np.diff(times)
        abnormal=any((dt<300)|(dt>900))
        def pos(t):
            n,j=divmod(t,10)
            return p[n]+(p[n+1]-p[n])*(j/10)
        nodes=np.vstack([pos(a)[None],p[a//10+1:(b+9)//10],pos(b)[None]])
        axis=nodes[:-1,6]-nodes[:-1,12]
        axis/=np.linalg.norm(axis,axis=1)[:,None]
        xy=nodes.mean(1)
        stride=np.linalg.norm(xy[-1]-xy[0])
        q=(np.diff(xy,axis=0)*axis).sum(1)
        bounds=[np.linalg.norm(y[k]-y[j]) for k in (b//10,(b+9)//10) for j in (a//10,(a+9)//10)]
        rows.append([s,a,b,abnormal,sum((a<=c)&(c<b)),stride,q.clip(0).sum(),q.clip(max=0).sum(),q.sum(),min(bounds),max(bounds),*dt])
    print('seed',s,'median,official',np.median([z[5] for z in rows if z[0]==s]),r['all_cycles']['stride_um'])
v=np.array(rows)
for row in v[v[:,0]==1]:
    print(row[1:].round(1).tolist())
for z in (v[v[:,0]==1],v[v[:,0]!=1]):
    for label,m in [('normal',z[:,3]==0),('abnormal',z[:,3]>0),('late',z[:,13]>900),('noCast',z[:,4]==0),('cast',z[:,4]>0)]:
        w=z[m]
        if len(w): print(label,len(w),sum(w[:,5]<140),np.median(w[:,5:9],0).round(2),'boundary',sum((w[:,9]<140)&(w[:,10]>=140)))
    print('normal status by cast')
    for cast in (True,False):
        for normal in (True,False):
            w=z[((z[:,4]>0)==cast)&((z[:,3]==0)==normal)]
            if len(w): print(cast,normal,len(w),sum(w[:,5]<140),np.median(w[:,5:9],0).round(2))
with np.load(base/'seed1.npz') as z:
    c=z['casts']
    for s,a,b,bad,casts,stride,*_ in v[v[:,0]==1]:
        if not casts:print('no cast, since last (ms)',a,a-c[c<a][-1],stride)
for w in [v[(v[:,0]==1)&(v[:,1]<34611)],v[(v[:,0]==1)&(v[:,1]<74895)]]:
    print('pre',len(w),sum(w[:,5]<140),np.median(w[:,5]))
