"""Read existing retention motion only, and check the A6-to-position lag."""
from retention_divergence import analyze,manifests,DEST,np
from collections import Counter,defaultdict
from functools import lru_cache

rows=analyze(True)
panels,_,_=manifests()
@lru_cache(maxsize=16)
def events(name):
    with np.load(DEST/name) as z:
        return z['trace'][:,39:46]

out=defaultdict(list)
for r in rows:
    if r['first_cells']!=[6] or r['reward']>=20000 or r['wave']>=r['reward']:continue
    s,i,u,b,j=r['seed'],r['order'],r['branch'],r['group'],int(r['sign']>0)
    t=r['wave']
    gap=r['reward']-t
    histories=[]
    for a in (0,1):
        z=[events(panels[0][','.join(map(str,(s,i,u,b,m,j,a)))]) for m in (0,1)]
        if z[0][t,5]==z[1][t,5]:continue
        prior=np.flatnonzero(z[0][:t,5])
        age=t-prior[-1] if prior.size else -1
        if 1750<age<1830:print("edge",s,t,gap,age,[np.flatnonzero(q[t:t+60,5]).tolist() for q in z])
        histories.append(int(age))
    out[gap].append((s,tuple(histories),r['cast']<=r['reward']))
for lag,items in sorted(out.items()):
    print(lag,len(items),Counter(items))

# Independent stored axial recording, not a recording of retention interneurons.
check=Counter()
for seed in range(6):
    with np.load(DEST.parent.parent/'touch_phase98'/f'{seed}.npz') as archive:
        e=archive['events']
    for t in np.flatnonzero(e[:,18]):
        if t+53>len(e):continue
        motor=tuple(np.flatnonzero(e[t:t+5,244]).tolist())
        gdl=tuple((50+np.flatnonzero(e[t+50:t+53,24])).tolist())
        check[motor,gdl]+=1
print('touch_phase98 motor and GDL lags',check)
