"""First head direction and rear-axis follow in matched B+ and sugar omission."""
from collections import Counter
import json
import numpy as np
from audit_first_heading import ROOT,classify

DEST=ROOT/'matched_movement98'


def hit(x):
    ids=np.flatnonzero(x)
    return int(ids[0]) if ids.size else None


def read(s,o,g,k):
    with np.load(DEST/f'{s}-{o}-{g}-{k}.npz') as z:
        x=z['trace']
    h=classify(x,k)
    ref,=[r for r in json.loads((DEST/f'{s}.json').read_text())
          if r['arm']==g and r['order']==o and r['sign']==k]
    assert h==ref['heading']
    xy=x[:,:39].reshape(-1,13,3)[:,:,:2]
    def angle(d):
        assert np.min(np.linalg.norm(d,axis=1))>1e-12
        return np.degrees(np.arctan2(d[:,1],-d[:,0]))*k
    head=angle(xy[:,0]-xy[:,1])
    rear=angle(xy[:,6]-xy[:,12])
    side=h['first5']
    first=hit(abs(head)>=5)
    assert h['ms5']==(first+1 if first is not None else None)
    direction=int(np.sign(rear[-1])) if abs(rear[-1])>=5 else 0
    follow=reverse=None
    state='no_turn'
    if side:
        follow=hit(rear[first:]*side>=5)
        reverse=hit(head[first:]*side<=-5)
        if follow is None and reverse is None:
            state='neither'
        elif reverse is None or (follow is not None and follow<reverse):
            state='follow'
        elif follow is None or reverse<follow:
            state='reverse'
        else:
            state='tie'
    return dict(first=first,side=side,follow=follow,reverse=reverse,state=state,
                end_axis=direction,end_center=h['center'],center_um=h['y_um']*k,
                pre_axis=hit(abs(rear)>=5))


def main():
    rows=[]
    for s in range(6):
        for o in ('AB','BA'):
            for k in (-1,1):
                a,b=[read(s,o,g,k) for g in ('B+','omit')]
                label=('same' if a['side']==b['side']!=0 else 'neither' if a['side']==b['side']==0
                       else 'omit_only' if not a['side'] else 'reward_only' if not b['side'] else 'opposite')
                rows.append(dict(seed=s,order=o,sign=k,label=label,reward=a,omit=b,delta=a['center_um']-b['center_um']))
    score=np.array([r['delta'] for r in rows]).reshape(6,2,2).sum(2)
    np.testing.assert_allclose(score,json.loads((DEST/'report.json').read_text())['reward_vs_blank'],atol=1e-9,rtol=0)
    for g in ('reward','omit'):
        r=[v[g] for v in rows]
        print(g,Counter((v['side'],v['state']) for v in r))
        print('pre',sum(v['pre_axis'] is not None and (v['first'] is None or v['pre_axis']<=v['first']) for v in r))
        for h in (1,-1,0):
            sub=[v for v in r if v['side']==h]
            print(h,len(sub),Counter(v['end_axis'] for v in sub),Counter(v['end_center'] for v in sub),
                  'follow ms',[v['follow'] for v in sub if v['state']=='follow'])
    for label in sorted(set(r['label'] for r in rows)):
        sub=[r for r in rows if r['label']==label]
        print(label,len(sub),sum(r['delta'] for r in sub)/12,Counter((r['reward']['state'],r['omit']['state']) for r in sub))
    print('seeds',score.mean(1))
    (DEST/'trunk_follow.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    main()
