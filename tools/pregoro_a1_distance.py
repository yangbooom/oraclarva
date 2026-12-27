"""Disjoint A5-started trains, A2->A1 misses, and positive axial travel."""
from matched_propulsion import travel,ARMS,ORDERS,DEST,np
from itertools import product
from collections import Counter
from collections import deque


def inspect(x,k):
    m=travel(x[:,:46],k)
    paths=deque((int(t),) for t in np.flatnonzero(x[:,43]))
    failed=[]
    for col in range(42,38,-1):
        nxt=deque()
        for u in np.flatnonzero(x[:,col]):
            while paths and u-paths[0][-1]>900:
                failed.append((col-38,paths.popleft()))
            if paths and u-paths[0][-1]>=300:
                nxt.append(paths.popleft()+(int(u),))
        failed.extend((col-38,p) for p in paths)
        paths=nxt
    assert len(paths)==m['waves'] and len(failed)+len(paths)==x[:,43].sum()
    miss=[p for i,p in failed if i==1 and p[-1]+900<len(x)]
    censor=sum(i==1 and p[-1]+900>=len(x) for i,p in failed)
    a1=np.flatnonzero(x[:,39])
    delays=[p[-1]-p[-2] for p in paths]
    return dict(miss=len(miss),censor=censor,ok=len(paths),delay=delays,length=m['length'],
                early=sum(any(p[0]-1000<=t<p[0] for t in a1) for p in miss),
                a1=a1.tolist(),a5=np.flatnonzero(x[:,43]).tolist(),failed=failed)


rows={}
for seed,o,g,k in product(range(6),ORDERS,ARMS,(-1,1)):
    name=f'{seed}-{o}-{g}-{k}.npz'
    for odor in 'BA':
        for cut in (0,1):
            path=DEST.parent/'matched_odor_cross98/pair_cut'/f'{odor}-{name}' if cut else (DEST if odor=='B' else DEST.parent/'matched_a98')/name
            with np.load(path) as z:
                rows[odor,cut,seed,o,g,k]=inspect(z['trace'],k)
for cut in (0,1):
    for odor in 'BA':
        a={key[2:]:r for key,r in rows.items() if key[:2]==(odor,cut)}
        fail={key for key,r in a.items() if r['miss']}
        if odor=='B':
            bfail=fail
        else:
            print('overlap',len(bfail&fail))
        print(odor,cut,len(fail),Counter(key[0] for key in fail),[sum(r[j] for r in a.values()) for j in ('ok','miss','censor','early')],np.percentile([v for r in a.values() for v in r['delay']],[0,50,100]))
        if odor=='B':
            for key in sorted(fail):
                r=a[key]
                print(key,r['miss'],r['a1'],r['a5'],round(r['length'],1))
            for s in (None,*range(6)):
                for bad in (False,True):
                    v=[r['length'] for key,r in a.items() if (s is None or s==key[0]) and bool(r['miss'])==bad and r['ok']+r['miss']]
                    if v: print('dist',s,bad,len(v),round(np.mean(v),2))
for cut in (0,1):
    a=[r for key,r in rows.items() if key[:2]==('B',cut)]
    print('upstream',Counter((i,p[-1]+900>=20000) for r in a for i,p in r['failed']))
    for key,r in rows.items():
        if key[:2]==('B',cut) and r['miss']:
            print('missed',key[2:],[(p[0],p[-1],np.array(r['a1'])-p[-1]) for i,p in r['failed'] if i==1])
    for k in (-1,1):
        print('seed4',cut,k,[(o,g,round(rows['B',cut,4,o,g,k]['length'],2),rows['B',cut,4,o,g,k]['ok']) for o,g in product(ORDERS,ARMS)])
