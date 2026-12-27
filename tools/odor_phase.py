"""Fixed donor time windows, preserving PDM totals under circular shifts."""
from matched_odor_cross import DEST, ORDERS, GROUPS, ix, np, json, ThreadPoolExecutor, Path, subprocess, tempfile
from itertools import product
from collections import Counter


def evaluate(exe, key):
    s,o,k,d=key
    def read(g,a):
        with np.load(DEST/f'{s}-{o}-{k}-{g}-{a}-{d}.npz') as z:
            return z['events'].astype(np.int64),str(z['history'])
    donor,h=read('omit',d)
    first=np.flatnonzero(donor[:,5:7].any(1))
    if not len(first): return 'silent'
    start=int(first[0])+1
    if start>19000: return 'short'
    result=np.empty((3,2,20,3))
    for i,g in enumerate(GROUPS):
        for j,a in enumerate('AB'):
            x,h2=read(g,a)
            assert h2==h
            raw=subprocess.check_output([exe,ix.base.ROOT/f'data/local/research98/seed{s}/cast',str(start)],
                                        input=x[:,[0,1,4]].tobytes())
            v=np.fromstring(raw,sep=' ').reshape(20,3)
            fired=x[:,5:7].any(1)
            ticks=np.flatnonzero(fired[start:start+1000])
            np.testing.assert_array_equal(v[0],[bool(len(ticks)),ticks[0]+1 if len(ticks) else 1000,
                                                bool(len(ticks)) and fired[:start].sum()==1])
            result[i,j]=v
    return result


def contrast(x):
    delta=x[:2]-x[2]
    return np.stack([delta[i,i]-delta[i,1-i] for i in range(2)])


if __name__=='__main__':
    native=ix.base.ROOT/'native'
    keys=list(product(range(6),ORDERS,(-1,1),'AB'))
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(6) as pool:
        exe=Path(tmp)/'phase'
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off',
                        *(native/f'{n}.cpp' for n in ('lif_core','mobile_cast','odor_phase')),
                        '-o',exe],check=True)
        values=list(pool.map(lambda key:evaluate(exe,key),keys))
    print(Counter(v for v in values if isinstance(v,str)))
    valid={k:v for k,v in zip(keys,values) if not isinstance(v,str)}
    np.savez_compressed(DEST/'phase.npz',keys=list(valid),values=list(valid.values()))
    seeds=sorted({k[0] for k in valid})
    byseed=np.stack([np.mean([contrast(v) for k,v in valid.items() if k[0]==s],0) for s in seeds])
    mean=byseed.mean(0)
    print(seeds,Counter(k[0] for k in valid))
    print('observed',mean[:,0], 'rank', (abs(mean)>=abs(mean[:,:1])-1e-12).sum(1))
    print('seed hit',byseed[:,:,0,0])
