"""Observed sensor 5 interspike intervals vs signed body-axis advance."""
from pair_cut_sensor5 import base,np,trains
import json
from collections import Counter

rows=[]
for r in json.loads((base/'sensor5.json').read_text()):
    d,s,o,g,k=r['key']
    with np.load(base/f'{d}-{s}-{o}-{g}-{k}.npz') as z:
        x=z['trace']
    end={p[-1] for p in trains(x)}
    p=x[:,:39].reshape(-1,13,3)[:,:,:2]*1e6
    c=p.mean(1)
    h=p[:-1,6]-p[:-1,12]
    h/=np.linalg.norm(h,axis=1)[:,None]
    step=(np.diff(c,axis=0)*h).sum(1)
    for i,(a,b) in enumerate(zip(r['s5'],r['s5'][1:])):
        assert b-a>=5008 and a>0
        v=step[a-1:b-1]
        assert len(v)==b-a
        tail=(np.diff(p[a-1:b,12],axis=0)*h[a-1:b-1]).sum()
        post=step[b-1:b+1999].sum() if b<=18000 else np.nan
        full=b+572 in end
        cast=x[a:b,45].sum()>0
        rows.append((b-a==5008,s,full,cast,tuple(r['key']),i,np.array([b-a,v.sum(),np.maximum(v,0).sum(),np.minimum(v,0).sum(),v.mean()*1000,v[-5008:].sum(),tail,post])))


def show(label,sub):
    for f in (True,False):
        a=np.array([r[-1] for r in sub if r[0]==f])
        if len(a):
            print(label,f,len(a),np.nanmean(a,0).round(2),np.median(a[:,1]).round(2),'post n',np.isfinite(a[:,-1]).sum())


show('all',rows)
for i in range(6):
    show(i,[r for r in rows if r[1]==i])
for j in (2,3):
    for on in (True,False):
        show((j,on),[r for r in rows if r[j]==on])
print('short',Counter((r[1],r[2],r[3]) for r in rows if r[0]))
for j in (1,4):
    pairs=[]
    for key in set(r[j] for r in rows):
        groups=[np.array([r[-1] for r in rows if r[j]==key and r[0]==b]) for b in (True,False)]
        if all(len(q) for q in groups):
            pairs.append(groups[0][:,:7].mean(0)-groups[1][:,:7].mean(0))
    if pairs: print('matched',j,len(pairs),np.mean(pairs,0).round(2),(np.array(pairs)<0).sum(0))
for key in sorted(set(r[4] for r in rows)):
    a=[r for r in rows if r[4]==key]
    if len(set(r[0] for r in a))==2:
        print('paired',key,[(r[0],r[2],r[3],round(float(r[-1][1]),1)) for r in a])
