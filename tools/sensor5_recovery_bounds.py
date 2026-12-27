"""Static recovery-time feasibility, conditional on stored phase and maximal drive."""
import json
from math import exp,log,floor
from pair_cut_sensor5 import base,geometry,terms,trains,np


def ceiling(t,fraction,tau=4000):
    q,d=.95,exp(-1/tau)
    start=max(3,floor(tau*log(fraction))+1)
    n=t-start+1
    if n<=0:
        return 0.
    return 20*((1-q**n)/(1-q)-fraction*d**start*(d**n-q**n)/(d-q))


def earliest(fraction):
    lo,hi=0,20000
    while hi-lo>1:
        m=(lo+hi)//2
        if ceiling(m,fraction)>=15: hi=m
        else: lo=m
    return hi


for f in (2.,3.35,3.5):
    print(f,earliest(f))
windows=[]
first_windows=[]
for r in json.loads((base/'sensor5.json').read_text()):
    d,s,o,g,k=r['key']
    with np.load(base/f'{d}-{s}-{o}-{g}-{k}.npz') as z:
        x=z['trace']
    good={w[-1]:w[-2] for w in trains(x)}
    t5=np.array(r['s5'])
    for goal,a2 in good.items():
        i,=np.flatnonzero(t5==goal-572)
        if not i:continue
        age=a2-t5[i-1]
        if t5[i]-t5[i-1]==5008:
            v=terms(x,*geometry(s))[:,2]
            print('normal max',sum(v[t5[i-1]+3000:t5[i-1]+3383]==1),sum(v[t5[i-1]+3383:t5[i-1]+4700]==1))
        windows.append(('full',s,age-272,age+328,t5[i]-t5[i-1]))
    if r['focus']:
        v=terms(x,*geometry(s))
        for i,a2 in enumerate(np.flatnonzero(x[:,40])):
            age=a2-t5[i]
            windows.append(('miss',s,age-272,age+328,5008))
            if i==0:first_windows.append(windows[-1])
            print('gate',d,i,(v[a2-272:a2+329]==1).sum(0),np.flatnonzero(v[a2-272:a2+329,2]==1)[:1]-272)
for key in ('miss','first','full','others','saturated'):
    if key=='first':
        a=first_windows
    else:
        a=[r for r in windows if (r[0]==key or (key=='others' and r[0]=='full' and r[1]!=4) or (key=='saturated' and r[0]=='full' and r[4]==5008))]
    print(key,len(a),min(r[2] for r in a),max(r[2] for r in a),min(r[3] for r in a),max(r[3] for r in a),set(r[1] for r in a))


def boundary(t,mode):
    lo,hi=(1.,4.) if mode=='fraction' else (1000.,5000.)
    for _ in range(52):
        m=(lo+hi)/2
        voltage=ceiling(t,m) if mode=='fraction' else ceiling(t,3.35,m)
        if voltage>=15:lo=m
        else:hi=m
    return lo


for lo,hi in ((3104,3382),(3221,3382),(4812,5330)):
    print('conditional',lo,hi,[(boundary(lo-1,m),boundary(hi,m)) for m in ('fraction','tau')])
