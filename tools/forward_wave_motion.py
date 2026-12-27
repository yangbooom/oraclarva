"""First abdominal spike difference versus physical divergence in 48 archived pairs."""
from pathlib import Path
from collections import Counter
import json
import numpy as np

root=Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/runs/control/mujoco_v1'
pairs=json.loads((root/'matched_odor_cross98/motor_order.json').read_text())
rows=[]


def first(mask):
    idx=np.flatnonzero(mask)
    return int(idx[0]) if idx.size else 20000


for r in pairs:
    if r['driver']!='forward':
        continue
    s,o,k,d,g=[r[key] for key in ('seed','order','k','odor','arm')]
    def read(arm):
        folder=root/('matched_a98' if d=='A' else 'matched_movement98')
        with np.load(folder/f'{s}-{o}-{arm}-{k}.npz') as z:
            return z['trace']
    a,b=read(g),read('omit')
    t=first((a[:,:39]!=b[:,:39]).any(1))
    assert t==r['motion']
    diff=a[:,39:45]!=b[:,39:45]
    w=first(diff.any(1))
    q=first(diff[:,:5].any(1))
    dy=(a[:,1:39:3]-b[:,1:39:3]).mean(1)*1e6*k
    assert abs(dy[-1]-r['aligned'])<1e-8
    ctr=first(abs(dy)>=1)
    first_seg=tuple(np.flatnonzero(diff[w])+1) if w<20000 else ()
    counts=(a[:,39:44].sum(0)-b[:,39:44].sum(0))
    kind=('no_wave_change' if w==20000 else 'A6_only' if q==20000 else
          'timing_only' if not counts.any() else 'count_change')
    rows.append(dict(g=g,kind=kind,t=t,w=w,q=q,ctr=ctr,seg=first_seg,
                     y=dy[-1],contribution=dy[-1]*(1 if d==g[0] else -1)/12,
                     count5=counts[-1],count1=counts[0],cast=r['live']))
assert len(rows)==48
for group in ('all',*sorted(set(r['kind'] for r in rows))):
    a=[r for r in rows if group=='all' or r['kind']==group]
    print(group,len(a),Counter(r['seg'] for r in a))
    for key in ('t','ctr','q'):
        print(key,Counter(np.sign(r['w']-r[key]) for r in a),end=' ')
    print()
    print('lags',Counter(r['t']-r['w'] for r in a if r['w']<20000))
    print('absY',np.median([abs(r['y']) for r in a]),'cast diff',sum(r['cast']<20000 for r in a))
    for g in ('A+','B+'):
        h=[r for r in a if r['g']==g]
        print(g,len(h),round(sum(r['contribution'] for r in h),3))
print('summary',Counter((r['count5'],r['count1']) for r in rows))
print('q vs motion',Counter(np.sign(r['q']-r['t']) for r in rows))
print('q vs ctr',Counter(np.sign(r['q']-r['ctr']) for r in rows))
for key in ('t','ctr','q'):
    print(key,'valid',sum(r[key]<20000 for r in rows),np.percentile([r[key]-r['w'] for r in rows if r[key]<20000],[0,50,100]))
for group in ('timing_only','count_change'):
    for change in (False,True):
        a=[r for r in rows if r['kind']==group and (r['cast']<20000)==change]
        print(group,change,len(a),np.median([abs(r['y']) for r in a]),sum(abs(r['y'])>=1 for r in a))
