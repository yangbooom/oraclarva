"""Read archived OLBs and retained KC matrices without importing the simulator."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import struct

import numpy as np

LOCAL = Path(__file__).resolve().parents[1] / 'data/local'
DATA = LOCAL / 'l1em_public_connectome'
ROOT = DATA / 'runs/control/mujoco_v1'
OUT = ROOT / 'matched_retention98'
TRAIN = ROOT / 'matched_training98'
BRANCHES = ('AB', 'BA', 'rest')
NAMES = ('naive', 'trained', 'retained') + tuple(
    arm + suffix for suffix in ('', '_retrained', '_no_sugar') for arm in BRANCHES
)


def matrix(path, seed, kc, mb):
    raw = path.read_bytes()
    magic, n, edges, s = struct.unpack_from('<8sIII', raw)
    if (magic, n, s) != (b'OLBRAIN1', 3066, seed) or len(raw) != 40+12*n+10*edges:
        raise ValueError(f'wrong OLB layout {path}')
    ptr = np.frombuffer(raw, '<u4', n+1, 36)
    pos = 36+4*(n+1)
    cols = np.frombuffer(raw, '<u2', edges, pos)
    weights = np.frombuffer(raw, '<f8', edges, pos+2*edges)
    if ptr[0] or ptr[-1] != edges or (ptr[1:] < ptr[:-1]).any() or (cols >= n).any():
        raise ValueError('invalid CSR')
    out = np.zeros((len(kc),len(mb)))
    for i, source in enumerate(kc):
        sl = slice(ptr[source],ptr[source+1])
        row = dict(zip(cols[sl],weights[sl]))
        if len(row) != len(cols[sl]):
            raise ValueError('duplicate synapse')
        out[i] = [row.get(j, 0.) for j in mb]
    return out, sha256(raw).hexdigest()


def loss(a, b):
    if not np.isfinite(b).all() or not np.isfinite(a).all() or a.shape != b.shape:
        raise ValueError('invalid matrix')
    if np.any(np.abs(b)>np.abs(a)) or np.any((b!=0)&(np.sign(b)!=np.sign(a))):
        raise ValueError('strengthening, new support or sign reversal')
    return np.abs(a)-np.abs(b)


def compare(x, y):
    # Same parent matrix for exposure controls. Cross-stage comparisons are descriptive.
    a,b = x>0,y>0
    return dict(first=int(a.sum()), second=int(b.sum()), shared=int((a&b).sum()),
                only_first=int((a&~b).sum()), only_second=int((b&~a).sum()),
                shared_mass=float(np.minimum(x,y).sum()),
                extra_mass=float(np.maximum(x-y,0).sum()),
                spared_mass=float(np.maximum(y-x,0).sum()))


def audit(z, naive, trained, digest):
    if set(z) != {'graph', *NAMES} or str(z['graph']) != digest:
        raise ValueError('wrong graph or phase set')
    w={name:z[name] for name in NAMES}
    for name,m in w.items():
        if m.dtype != np.float64 or m.shape != (222,48):
            raise ValueError(f'wrong matrix layout {name}')
    np.testing.assert_array_equal(w['naive'],naive)
    np.testing.assert_array_equal(w['trained'],trained)
    train=loss(naive,trained)
    retention=loss(trained,w['retained'])
    results={'retention_vs_training':compare(retention,train)}
    rest=loss(w['retained'],w['rest'])
    for arm in BRANCHES:
        exposure=loss(w['retained'],w[arm])
        sugar=loss(w[arm],w[arm+'_retrained'])
        blank=loss(w[arm],w[arm+'_no_sugar'])
        if arm!='rest':
            results[arm+'_vs_rest']=compare(exposure,rest)
        results[arm+'_sugar_vs_no_sugar']=compare(sugar,blank)
        results[arm+'_extra_vs_training']=compare(np.maximum(sugar-blank,0.),train)
    return results


def main(partial):
    meta=json.loads((ROOT/'crossed_weights98/manifest.json').read_text())
    cells=json.loads((DATA/'compiled/l1em_connectome_v0.json').read_text())['neurons']
    ids={k:i for i,k in enumerate(sorted((n['skid'] for n in cells if n['winding_2023']),key=int))}
    kc,mb=([ids[k] for k in meta[g]] for g in ('kc','mbon'))
    if len(set(kc))!=222 or len(set(mb))!=48 or set(kc)&set(mb):
        raise ValueError('wrong identities')
    rows={}
    expected=set()
    for s in range(6):
        naive,_=matrix(LOCAL/f'research98/seed{s}/brain.olb',s,kc,mb)
        with np.load(ROOT/f'crossed_weights98/seed{s}.npz') as ref:
            np.testing.assert_array_equal(naive,ref['initial'])
        log=json.loads((TRAIN/f'{s}.json').read_text())
        for o,g in product(('AB','BA'),('A+','B+')):
            slot=o.index(g[0])+1
            trained,digest=matrix(TRAIN/f'{s}-{slot}-{g}.olb',s,kc,mb)
            hashes=[r['graph'] for r in log if r['slot']==slot and r['group']==g]
            if hashes!=[digest]*4:
                raise ValueError('training provenance mismatch')
            loss(naive,trained)
            path=OUT/f'{s}-{o}-{g}.npz'
            expected.add(path)
            if partial and not path.exists():
                continue
            with np.load(path,allow_pickle=False) as z:
                rows[path.stem]=audit(z,naive,trained,digest)
    extras={p for p in OUT.glob('[0-9]*-*.npz')
            if not p.name.endswith('.partial.npz')}-expected
    if extras:
        raise ValueError(f'unexpected matrices {extras}')
    print('verified 24 training graphs and',len(rows),'of 24 retention files')
    if partial:
        return
    for name in next(iter(rows.values())):
        stats=[r[name] for r in rows.values()]
        print(name,json.dumps({k:sum(x[k] for x in stats) for k in stats[0]}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--partial',action='store_true',help='only check available matrices, no totals')
    main(parser.parse_args().partial)
