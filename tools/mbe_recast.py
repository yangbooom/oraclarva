"""Matched natural post-cast trajectories. No imputation of missing cast opportunities."""
from score_mbe_panel import ROOT, ORDERS, np, json, Counter


def trial(x,c):
    if x.shape!=(20000,9) or c.shape!=(20000,2) or not np.isfinite(c).all():
        raise ValueError('bad replay')
    t=np.flatnonzero(x[:,5:7].any(1))
    if not len(t):
        return 'silent'
    start=int(t[0])
    if start+5000>=len(x):
        return 'short'
    delay=min(int(t[1])-start,5000) if len(t)>1 else 5000
    if delay<=1000:
        return 'early'
    return start,delay,float(c[start+1:start+1001].mean()-c[start].mean())


def pair(rows):
    z=[trial(x,c) for x,c in rows]
    for a in z:
        if isinstance(a,str):
            return a
    t=z[0][0]
    if t!=z[1][0] or not np.array_equal(rows[0][0][:t+1],rows[1][0][:t+1]):
        return 'prefix'
    low,high=sorted(z,key=lambda r:r[2])
    if not low[2]<0<high[2]:
        return 'exposure'
    return high[1]-low[1]


def load(s,o,e,odor,source,k):
    with np.load(ROOT/f'{s}-{o}-{e}-{odor}-{k}-{source}.npz') as z:
        return z['events'][:,source],z['concentration']


def main():
    records={}
    results=[]
    for s in range(6):
        valid=[]
        for o in ORDERS:
            for e in (0,1):
                values=[pair([load(s,o,e,odor,i,k) for k in (-1,1)])
                        for i in (0,1) for odor in 'AB']
                records[f'{s}-{o}-{e}']=values
                if all(isinstance(a,int) for a in values):
                    valid.append(values)
        if valid:
            a,b,c,d=np.mean(valid,axis=0)
            results.append(dict(n=len(valid),A=a,B=b,restored_A=c,restored_B=d,
                                specificity=a-b,interaction=(a-b)-(c-d)))
        else:
            results.append(None)
    print(Counter(a for row in records.values() for a in row if isinstance(a,str)))
    print(results)
    for name in ('specificity','interaction'):
        v=[r[name] for r in results if r]
        print(name,len(v),sum(x>0 for x in v),np.mean(v) if v else None)
    (ROOT/'recast.json').write_text(json.dumps(dict(records=records,results=results),indent=2))


if __name__=='__main__':
    main()
