"""Compare matched sign assignments without selecting an optimum."""
from relay_cross import DEST,np,json,CUT

NAMES=['valence','forward','PDM-DN','left','right','lr','lr_ex','2714','2757']


def effect(r):
    def delta(arm):
        z=r[arm]
        y={k:z['triangle'][k]-v for k,v in z['blank'].items()}
        for suffix in ('','_ex'):
            y['lr'+suffix]=y['left'+suffix]-y['right'+suffix]
        return np.array([y[k] for k in NAMES])
    return delta('original')-delta('restored')


def load():
    table={}
    for s in range(6):
        for mask in range(4):
            src=DEST.parent/'relay_cross98' if mask==0 else DEST
            rows=json.loads((src/f'{s}_{mask}.json').read_text())
            signs=tuple(rows[0]['signs'])
            if mask==0:
                initial=signs
            assert signs==tuple(v*(-1 if not CUT and mask&(1<<i) else 1) for i,v in enumerate(initial))
            by={}
            for r in rows:
                assert (r['seed'],r['mask'],tuple(r['signs']))==(s,mask,signs)
                by[r['slot'],r['group']]=effect(r)
            x=np.array([by[2,'B+']-by[1,'A+'],by[1,'B+']-by[2,'A+']])
            table[s,mask]=x
            if not CUT:
                table[s,signs]=x
    return table


def report(x):
    m=x.mean(1)
    return dict(mean=m.mean(0).tolist(),positive=(m>0).sum(0).tolist(),
                reversed=(x.prod(1)<0).sum(0).tolist(),values=x.tolist())


if __name__=='__main__':
    table=load()
    out={}
    for key in (range(4) if CUT else [0,1,2,3,(1,1),(-1,1),(1,-1),(-1,-1)]):
        x=np.stack([table[s,key] for s in range(6)])
        r=report(x)
        out[str(key)]=r
        print(key,np.round(r['mean'],3),r['positive'][:3],r['reversed'][:3])
    for i in range(0 if CUT else 2):
        diffs=np.stack([table[s,(1,k) if i==0 else (k,1)]-table[s,(-1,k) if i==0 else (k,-1)]
                        for s in range(6) for k in (1,-1)])
        print(i,'abs max',np.max(abs(diffs),axis=(0,1)),'changed',np.count_nonzero(diffs,axis=(0,1)))
    (DEST/'report.json').write_text(json.dumps(dict(names=NAMES,arms=out),indent=2))
