"""Separate common early movement from odor-specific retraining contrasts."""
from verify_retention_motion import manifests,DEST,json,np
from itertools import product
from functools import lru_cache


def measure(x,sign):
    if (x.ndim!=4 or x.shape[:2]!=(2,2) or x.shape[-1]!=46 or not x.shape[2]
            or not np.isfinite(x).all() or sign not in (-1,1)):
        raise ValueError('expected sugar x odor x time x channels')
    n=x.shape[2]
    def first(mask):
        hits=np.flatnonzero(mask.any((0,2)))
        return int(hits[0]) if hits.size else n
    r=x[0]!=x[1]
    reward=first(r[:,:,:39])
    odor=first(x[:,0,:,:39]!=x[:,1,:,:39])
    d=x[0,:,:,:39]-x[1,:,:,:39]
    delta=d[0]-d[1]
    interaction=first(delta[None]!=0)
    aligned=float(sign*1e6*delta[-1,1::3].mean())
    assert interaction>=max(reward,odor)
    wave=first(r[:,:,39:45])
    cells=[] if wave==n else (np.flatnonzero(r[:,wave,39:45].any(0))+1).tolist()
    events=x[0,:,:,39:]-x[1,:,:,39:]
    contrast=events[0]-events[1]
    return dict(reward=reward,odor=odor,interaction=interaction,common_first=reward<odor,
                first_cells=cells,interaction_wave=first(contrast[None,:,:6]!=0),
                interaction_cast=first(contrast[None,:,6:]!=0),
                wave=first(r[:,:,39:45]),cast=first(r[:,:,45:]),aligned=aligned)


def reciprocal(aligned):
    return (aligned[:,:,:,0]-aligned[:,:,:,1]).sum(-1).mean((1,2))


def analyze(partial=False):
    panels,channels,_=manifests()
    @lru_cache(maxsize=16)
    def read(name):
        s,a,h,k=name[:-4].split('-',3)
        with np.load(DEST/name) as z:
            assert str(z['graph'])==h and str(z['channels'])==channels[int(s),int(a)]
            assert z['gy']==5000*int(k)
            trace=z['trace']
            assert trace.shape==(20000,46) and np.isin(trace[:,39:],[0,1]).all()
            return trace
    rows=[]
    for s,i,u,b,j in product(range(6),*[range(2)]*4):
        names=[panels[0][','.join(map(str,(s,i,u,b,m,j,a)))] for m,a in np.ndindex(2,2)]
        if partial and any(not (DEST/f).exists() for f in names):
            continue
        x=np.stack([read(name) for name in names]).reshape(2,2,20000,46)
        rows.append(dict(seed=s,order=i,branch=u,group=b,sign=2*j-1,**measure(x,2*j-1)))
    print('quadruplets, common first, no interaction, cast earlier, wave earlier',
          len(rows),sum(r['common_first'] for r in rows),sum(r['interaction']==20000 for r in rows),
          sum(r['cast']<r['reward'] for r in rows),sum(r['wave']<r['reward'] for r in rows))
    from collections import Counter
    print('first cells',Counter(tuple(r['first_cells']) for r in rows))
    print('before interaction',Counter((r['interaction_wave']<r['interaction'],
        r['interaction_cast']<r['interaction']) for r in rows if r['interaction']<20000))
    if not partial:
        assert len(rows)==96
        v=reciprocal(np.array([r['aligned'] for r in rows]).reshape(6,2,2,2,2))
        ref=json.loads((DEST/'score.json').read_text())['center']['seed']
        np.testing.assert_allclose(v,np.sum(ref,1),atol=1e-8,rtol=0)
        (DEST/'divergence.json').write_text(json.dumps(rows,indent=2))
    return rows


if __name__=='__main__':
    import sys
    analyze('--partial' in sys.argv)
