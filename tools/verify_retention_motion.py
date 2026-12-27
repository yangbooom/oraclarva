"""Reconstruct phase graph hashes from the original OLB byte stream, without simulation."""
from verify_matched_retention import DATA,ROOT,TRAIN,OUT,json,np,sha256,struct
from itertools import product

DEST=OUT/'motion'


def projection(raw,kc,mb):
    magic,n,edges=struct.unpack_from('<8sII',raw)
    if magic!=b'OLBRAIN1' or len(raw)!=40+12*n+10*edges:
        raise ValueError('invalid graph')
    ptr=np.frombuffer(raw,'<u4',n+1,36)
    pos=40+4*n
    cols=np.frombuffer(raw,'<u2',edges,pos)
    offset=pos+2*edges
    targets={j:b for b,j in enumerate(mb)}
    indices=[(a,targets[j],idx) for a,i in enumerate(kc) for idx in range(ptr[i],ptr[i+1])
             if (j:=int(cols[idx])) in targets]
    a,b,idx=np.array(indices).T
    def digest(w):
        if not np.isfinite(w).all() or np.count_nonzero(w)!=len(idx) or not w[a,b].all():
            raise ValueError('changed projection support')
        copy=bytearray(raw)
        np.frombuffer(copy,'<f8',edges,offset)[idx]=w[a,b]
        return sha256(copy).hexdigest()
    return digest


def manifests():
    meta=json.loads((ROOT/'crossed_weights98/manifest.json').read_text())
    cells=json.loads((DATA/'compiled/l1em_connectome_v0.json').read_text())['neurons']
    ids={k:i for i,k in enumerate(sorted((n['skid'] for n in cells if n['winding_2023']),key=int))}
    kc,mb=([ids[k] for k in meta[g]] for g in ('kc','mbon'))
    panels=[{},{}]
    channels={}
    initial={}
    for s in range(6):
        logs=json.loads((ROOT/f'matched_movement98/{s}.json').read_text())
        ch,={r['channels'] for r in logs}
        channels[s,1]=ch
        with np.load(ROOT/f'matched_a98/{s}-AB-A+-1.npz') as z:
            channels[s,0]=str(z['channels'])
        for i,b in product(range(2),repeat=2):
            order=('AB','BA')[i]
            group='AB'[b]+'+'
            raw=(TRAIN/f'{s}-{order.index(group[0])+1}-{group}.olb').read_bytes()
            digest=projection(raw,kc,mb)
            with np.load(OUT/f'{s}-{order}-{group}.npz') as z:
                assert digest(z['trained'])==str(z['graph'])==sha256(raw).hexdigest()
                for j,a in product(range(2),repeat=2):
                    name=f'{s}-{a}-{sha256(raw).hexdigest()}-{2*j-1}.npz'
                    base=ROOT/('matched_a98','matched_movement98')[a]
                    initial.setdefault(name,[]).append(base/f'{s}-{order}-{group}-{2*j-1}.npz')
                for u,m in product(range(2),repeat=2):
                    branch=('AB','BA')[u]
                    for panel,phase in zip(panels,(branch+('_retrained','_no_sugar')[m],
                                                (branch,'rest_retrained')[m])):
                        h=digest(z[phase])
                        for j,a in product(range(2),repeat=2):
                            key=','.join(map(str,(s,i,u,b,m,j,a)))
                            panel[key]=f'{s}-{a}-{h}-{2*j-1}.npz'
    return panels,channels,initial


def verify(partial=False):
    panels,channels,initial=manifests()
    checked=set()
    repeated=0
    for prefix,panel in zip(('','stages-'),panels):
        assert len(panel)==384
        path=DEST/(prefix+'files.json')
        if path.exists() or not partial:
            if json.loads(path.read_text())!=panel:
                raise ValueError('condition to graph mapping mismatch')
        for name in set(panel.values())-checked:
            if partial and not (DEST/name).exists():
                continue
            s,a,h,k=name[:-4].split('-',3)
            with np.load(DEST/name) as z:
                assert str(z['graph'])==h and str(z['channels'])==channels[int(s),int(a)]
                assert z['gy']==5000*int(k)
                for original in initial.get(name,[]):
                    with np.load(original) as source:
                        np.testing.assert_array_equal(z['trace'],source['trace'])
                    repeated+=1
            checked.add(name)
    expected=[set(p.values()) for p in panels]
    print('primary, additional, verified',len(expected[0]),len(expected[1]-expected[0]),len(checked))
    print('initial traces reproduced',repeated)
    return panels


if __name__=='__main__':
    import sys
    verify('--partial' in sys.argv)
