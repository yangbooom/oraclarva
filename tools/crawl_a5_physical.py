"""Time-matched stored Step 98 and Step 99 physical data around the A5 dropout."""
from run_brain_crawl import ROOT,SEGS,interval_audit,np,json

base=ROOT/'data/local/l1em_public_connectome/runs/control/mujoco_v1'
panels=[]
for folder in (base/'crawl_v98',base/'crawl_v99/neural_a6'):
    with np.load(folder/'seed1.npz') as z:
        x={key:z[key] for key in z.files}
    panels.append(x)
    ticks={n:x['spikes_'+n] for n in SEGS}
    cycles,reasons=interval_audit(ticks)
    r=next(r for r in json.loads(folder.with_suffix('.json').read_text())['runs'] if r['seed']==1)
    assert len(cycles)==r['all_cycles']['cycles'] and reasons==r['rejection_reasons']
    p=x['nodes_um'].astype(float)
    axis=p[:-1,6]-p[:-1,12]
    axis/=np.linalg.norm(axis,axis=1)[:,None]
    along=(np.diff(p.mean(1),axis=0)*axis).sum(1)
    for a,b in [(7000,8000),(8000,11500),(7000,11500)]:
        print(folder.name,a,b,along[a:b].sum(),np.linalg.norm(p[b].mean(0)-p[a].mean(0)))
    length=x['lengths_um'].astype(float)
    for a,b in cycles:
        if not 69000<=a<115000:continue
        ids=np.arange((a+9)//10,(b+9)//10)
        y=length[ids,5]
        phases=[int(ticks[n][(ticks[n]>a)&(ticks[n]<b)].item()) for n in SEGS[2:]]
        peaks=[]
        for t,col in zip([a]+phases,range(8,3,-1)):
            window=np.arange((t+9)//10,(t+2009)//10)
            peaks.append(int(10*window[length[window,col].argmin()]))
        print('post-2s',a,peaks,all(np.diff(peaks)>0),round(along[(a+9)//10:(b+9)//10].sum(),2))
        print(a,phases,phases[2]-phases[1],round(100*(1-y.min()/y.max()),2),
              'A5-A1 minima', (10*ids[length[ids,4:9].argmin(0)[::-1]]).tolist())
for field in ('nodes_um','lengths_um'):
    print(field,np.flatnonzero((panels[0][field]!=panels[1][field]).reshape(12000,-1).any(1))[0]*10)
for field in ['spikes_'+n for n in SEGS]+['casts']:
    diff=np.setxor1d(*(z[field] for z in panels))
    print(field,diff[:1])
