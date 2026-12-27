"""Order reinforcement timing and mirrored-field effects on measured trajectories."""
from collections import Counter
import numpy as np


def classify(times):
    mirror=min(times[:2])
    return ['none' if t==20000 else 'before' if t<mirror else
            'same' if t==mirror else 'after' for t in times[2:]]


def main(root):
    from gradient_prefix import CACHE,DEST,OUT,ix,ThreadPoolExecutor,subprocess,first,json
    exe=ix.base.build(root,driver='gradient_order')
    indices=[]
    for name in ('dynamic','dynamic_gap_own'):
        with np.load(DEST/(name+'.npz')) as z:
            indices.append({tuple(map(int,r[:-1])):r[-1] for r in z['index']})
    original={tuple(r['key']):r for r in json.loads((OUT/'mirror_prefix.json').read_text())}
    timing=np.load(DEST/'motion_gap'/'timing_onset.npz')['times']
    def run(key):
        m,s,i,b,a=key
        x=np.empty((20000,4,53))
        for g,j in np.ndindex(2,2):
            folder,cache=(DEST/'motion_gap',DEST/'dynamic_gap') if g else (OUT,CACHE)
            name=indices[g][s,i,1+2*m+b,a,5+j]
            with np.load(folder/('-'.join(map(str,(*key,j)))+'.npz')) as z,np.load(cache/(name+'.npz')) as u:
                assert z['gy']==(2*j-1)*5000
                for k in ('graph','channels'):
                    assert z[k]==u[k]
                x[:,2*g+j,:46]=z['trace']
                x[:,2*g+j,46:]=u['events'][:,:7]
        base=ix.base.ROOT/f'data/local/research98/seed{s}'
        muscle=list(map(int,subprocess.check_output([exe,base],input=x.tobytes()).split()))
        def onset(sl):
            return [first((x[:,u,sl]!=x[:,v,sl]).any(1)) for u,v in ((0,1),(2,3),(0,2),(1,3))]
        neural=onset(slice(46,51))
        pose=onset(slice(39))
        assert len(muscle)==4 and all(n<=c<=p for n,c,p in zip(neural,muscle,pose))
        np.testing.assert_array_equal(pose[2:],timing[key])
        assert pose[0]==original[key]['xyz']
        if pose[0]<20000: assert muscle[0]==original[key]['control']
        return dict(key=key,neural=neural,muscle=muscle,pose=pose)
    with ThreadPoolExecutor(5) as pool:
        rows=list(pool.map(run,np.ndindex(2,6,2,2,2)))
    (DEST/'motion_gap'/'order.json').write_text(json.dumps(rows,indent=2))
    for k in ('neural','muscle','pose'):
        print(k,Counter(v for r in rows for v in classify(r[k])))
    print(Counter(pair for r in rows for pair in zip(classify(r['neural']),classify(r['muscle']))))


if __name__=='__main__':
    from pathlib import Path
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
