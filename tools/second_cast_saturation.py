"""Pre-event bilateral plateaus on archived matched A/B trials, 1 ms ticks."""
from audit_movement_exposure import concentrations, ROOT, DEST, np
from collections import Counter


def plateau(c, t):
    for bound in (1,0):
        same=(c[:t]==bound).all(axis=1)
        if t and same[-1]:
            last=np.flatnonzero(~same)
            return str(bound),int(t-last[-1]-1 if len(last) else t)
    return 'other',0


def read():
    for odor,folder in zip('AB',('matched_a98','matched_movement98')):
        for seed in range(6):
            width=float((ROOT/f'data/local/research98/seed{seed}/body.params').read_text().split()[21])/1000
            for order in ('AB','BA'):
                for arm in ('A+','B+','omit'):
                    for k in (-1,1):
                        path=DEST.parent/folder/f'{seed}-{order}-{arm}-{k}.npz'
                        with np.load(path) as z:
                            x=z['trace']
                        c=concentrations(x,k,width)
                        events=np.flatnonzero(x[:,45])
                        t=int(events[1]) if len(events)>=2 else len(x)
                        state,duration=plateau(c,t)
                        assert not ((c[:t,0]==0)&(c[:t,1]==1) | (c[:t,0]==1)&(c[:t,1]==0)).any()
                        if len(events)>=2 and duration>=10000:
                            assert t-duration>events[0]
                        yield odor,seed,order,arm,k,t,state,duration,min(len(events),2)


if __name__=='__main__':
    rows=list(read())
    assert len(rows)==144
    for odor in ('A','B','AB'):
        group=[r for r in rows if r[0] in odor]
        trials=[r for r in group if r[-1]==2]
        print(odor,Counter(r[-1] for r in group),Counter(r[-3] for r in trials))
        for state in ('all','1','0'):
            v=[r[-2] for r in trials if state=='all' or r[-3]==state]
            if v:
                print(state,np.percentile(v,[0,25,50,75,100]),np.histogram(v,[-1,1,1000,5000,10000,20001])[0])
        print('end without second',Counter((r[-1],r[-3]) for r in group if r[-1]<2 and r[-2]>=10000))
    print('long',[r for r in rows if r[-1]==2 and r[-2]>=10000])
