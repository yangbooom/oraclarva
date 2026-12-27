"""Pair stored detector ticks and alternating ±5 degree head entries."""
from audit_movement_exposure import ROOT,DEST,concentrations,np
from collections import Counter
from hashlib import sha256
base=DEST.parent


def sides(s,o,k,g,odor,x):
    if g=='A+':
        path=base/'mbe_restore98/panel'/f'{s}-{o}-{o.index("A")}-{odor}-{k}-0.npz'
        with np.load(path) as z:
            v=z['events'][:,0,5:7]
    elif g=='B+' and odor=='B':
        with np.load(base/'matched_replay98'/f'{s}-{o}-{g}-{k}.npz') as z:
            v=z['events'][:,0,5:7]
    else:
        with np.load(base/'matched_odor_cross98'/f'{s}-{o}-{k}-{g}-{odor}-{odor}.npz') as z:
            width=float((ROOT/f'data/local/research98/seed{s}/body.params').read_text().split()[21])/1000
            c=concentrations(x,k,width)
            if sha256(c.tobytes()).hexdigest()!=z['history'].item():
                assert g=='B+' and odor=='A'
                with np.load(base/'matched_a98'/f'{s}-{o}-omit-{k}.npz') as ref:
                    other=concentrations(ref['trace'],k,width)
                assert sha256(other.tobytes()).hexdigest()==z['history'].item()
                stop=np.flatnonzero((c!=other).any(1))[0]
                v=z['events'][:stop,5:7]
                np.testing.assert_array_equal(v.any(1),x[:stop,45])
                return v
            v=z['events'][:,5:7]
    np.testing.assert_array_equal(v.any(1),x[:,45])
    return v


rows=[]
n=Counter()
for s,j,h,i,b in np.ndindex(6,2,3,2,2):
    o=('AB','BA')[j]
    g=('A+','B+','omit')[h]
    k=2*b-1
    odor='AB'[i]
    with np.load(base/('matched_a98','matched_movement98')[i]/f'{s}-{o}-{g}-{k}.npz') as z:
        x=z['trace']
    v=sides(s,o,k,g,odor,x)
    a=np.degrees(np.arctan2(x[:,1]-x[:,4],x[:,3]-x[:,0]))
    ids=np.flatnonzero(abs(a)>=5)
    if len(ids):
        ids=ids[np.r_[True,np.diff(np.sign(a[ids]))!=0]]
    t=np.flatnonzero(x[:,45])
    n['traces',len(v)==len(x)]+=1
    n['count',len(t)]+=1
    n['physical',len(ids)]+=1
    n['reversals']+=max(0,len(ids)-1)
    n['before']+=sum(ids<(t[0] if len(t) else len(a)))
    for j,(u,end) in enumerate(zip(t,np.r_[t[1:],len(a)])):
        z=ids[(ids>=u)&(ids<end)]
        side='?' if u>=len(v) else ''.join(np.array(['L','R'])[v[u].astype(bool)])
        rows.append((min(j,2),side,int(np.sign(a[z[0]])) if len(z) else 0,int(z[0]+1-u) if len(z) else None,len(z),k,bool(len(z) and z[0]!=ids[0])))
print(n)
for stage in (0,1,2,3):
    r=[q for q in rows if stage==3 or q[0]==stage]
    print(stage,len(r),Counter((q[1],q[2]) for q in r),Counter(q[4] for q in r))
    for direction in (-1,1,0):
        v=[q[3] for q in r if q[3] and q[2]==direction]
        if v:print(direction,np.percentile(v,[0,50,100]))

for side in ('L','R','?'):
    a=[q for q in rows if q[1]==side]
    print(side,len(a),Counter((q[2],q[6]) for q in a),sum(q[4]==2 for q in a))
for i in (1,2):
    a=[q for q in rows if q[0]==i]
    print('reorient',i,Counter((q[1],q[2]) for q in a if q[6]))
for side,direction in [('L',-1),('R',1),('L',1),('?',1)]:
    a=[q for q in rows if q[1]==side and q[2]==direction and q[6]]
    print(side,direction,np.percentile([q[3] for q in a],[0,50,100]),sum(q[4]==2 for q in a))
