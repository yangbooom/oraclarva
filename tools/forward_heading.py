"""Separate initial heading from later heading changes on matched stored trajectories."""
from score_forward_cross import read,ORDERS,GROUPS,np,SOURCE
from matched_a import DEST,ARMS
from audit_first_heading import classify
from collections import Counter


def measure(x,k):
    h=classify(x,k)
    a=np.degrees(np.arctan2(x[:,1]-x[:,4],x[:,3]-x[:,0]))
    sign=k*h['first5']
    opposite=np.flatnonzero(sign*a<=-5)
    if opposite.size:
        assert opposite[0]+1>h['ms5']
    return (sign,h['ms5'],int(opposite[0])+1 if opposite.size else None,k*h['last5'])


def positions(x):
    return x[:,1:39:3]*1e6


def cross():
    for o in ORDERS:
        for a in GROUPS:
            delta=np.zeros((20000,13))
            for k in (-1,1):
                u,v=[read(o,a,b,k) for b in GROUPS]
                print(o,a,k,measure(u,k),measure(v,k),'first pose tick',
                      np.flatnonzero((u[:,:39]!=v[:,:39]).any(1))[:1])
                delta+=k*(positions(u)-positions(v))
            for t in (2176,4409,10000,19999):
                print(t,delta[t,[0,6,12]].round(2),round(delta[t].mean(),2))


def panel(folder):
    counts=Counter()
    for s in range(6):
        for o in ORDERS:
            for k in (-1,1):
                rows=[]
                for g in ARMS:
                    with np.load(folder/f'{s}-{o}-{g}-{k}.npz') as z:
                        row=measure(z['trace'],k)
                    rows.append(row)
                    counts['missing']+=row[0]==0
                    counts['opposite']+=row[2] is not None
                for j,key in enumerate(('first','time','reversal','end')):
                    counts[key]+=len({r[j] for r in rows})>1
                counts['any_missing']+=any(not r[0] for r in rows)
                counts['all_same_nonzero']+=len({r[0] for r in rows})==1 and rows[0][0]!=0
                counts['switch_status']+=len({r[2] is not None for r in rows})>1
    return counts


if __name__=='__main__':
    cross()
    for folder in (DEST,SOURCE):
        print(folder.name,panel(folder))
