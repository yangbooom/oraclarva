"""First same-boundary bilateral exposures and signed centroid displacement."""
from audit_movement_exposure import concentrations, ROOT, DEST, np
from collections import Counter


def measure(x,k,width):
    c=concentrations(x,k,width)
    # c[t] is observed before step t. y[t] is its corresponding pre-step position.
    y=np.r_[0.,x[:,1:39:3].mean(1)*1e6]*k
    bounds=(c[:,0]==c[:,1])&np.isin(c[:,0],[0.,1.])
    hits=np.flatnonzero(bounds)
    if not len(hits):
        return ('none',np.nan,np.nan,np.nan,y[-1],False,False,False,np.nan,np.nan)
    t=hits[0]
    state=c[t,0]
    same=(c==state).all(1)
    end=np.flatnonzero(~same[t:])
    u=int(t+end[0]) if len(end) else len(c)
    opposite=(c==1-state).all(1)
    assert np.isclose(y[t]+(y[u]-y[t])+(y[-1]-y[u]),y[-1])
    return ('high' if state else 'low',t,y[t],y[-1]-y[t],y[-1],u<len(c),
            same[u:].any(),opposite[u:].any(),u-t,y[u]-y[t])


if __name__=='__main__':
    rows=[]
    for odor,folder in zip('AB',('matched_a98','matched_movement98')):
        for seed in range(6):
            width=float((ROOT/f'data/local/research98/seed{seed}/body.params').read_text().split()[21])/1000
            for order in ('AB','BA'):
                for arm in ('A+','B+','omit'):
                    for k in (-1,1):
                        with np.load(DEST.parent/folder/f'{seed}-{order}-{arm}-{k}.npz') as z:
                            rows.append((odor,seed,order,arm,k,*measure(z['trace'],k,width)))
    assert len(rows)==144
    for odor in ('A','B','AB'):
        for state in ('high','low','none'):
            group=[r for r in rows if r[0] in odor and r[5]==state]
            if not group:
                continue
            v=np.array([r[6:] for r in group],float)
            print(odor,state,len(v),'median',np.round(np.median(v,axis=0),2),'mean',v.mean(0).round(2),
                  'exit,return,opposite',v[:,4:7].sum(0),'post+,final+', (v[:,2:4]>0).sum(0))
            if odor=='AB':
                print(Counter((r[1],int(r[10])) for r in group))
                for ex in (0,1):
                    g=v[v[:,4]==ex]
                    if len(g):
                        print('exit',ex,len(g),g.mean(0).round(2),'end+',sum(g[:,3]>0))
    for state in ('high','low'):
        print(state,Counter((r[0],r[12],bool(r[9]>0)) for r in rows if r[5]==state))
    print('unreached max',max(abs(r[9]) for r in rows if r[5]=='none'))
