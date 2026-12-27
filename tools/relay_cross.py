"""Cross inferred relay output signs on frozen B recall and matched h/j/k restoration."""
from concurrent.futures import ProcessPoolExecutor
from probe_hjk_restore import ix,reset,OUT,SOURCE,replace,np,json,os

CUT=os.environ.get('RELAY_ABLATE')=='1'
DEST=OUT.parent/('relay_ablate98' if CUT else 'relay_cross98')
IDS=(2714,2757)


def crossed(w,ids):
    result=w.copy()
    if len(set(ids))!=len(ids):
        raise ValueError('duplicate relay')
    for i in ids:
        row=result.data[result.indptr[i]:result.indptr[i+1]]
        if not row.size or not (np.all(row>0) or np.all(row<0)):
            raise ValueError('ambiguous relay output')
        row*=-1
    return result


def ablate(w,targets):
    result=w.copy()
    count=0
    for i in IDS:
        start,end=result.indptr[i:i+2]
        positions=np.flatnonzero(np.isin(result.indices[start:end],targets))+start
        result.data[positions]=0
        count+=len(positions)
    result.eliminate_zeros()
    if (result!=w).nnz!=count:
        raise ValueError('off-target ablation')
    return result,count


def run(s):
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    state=ix.learned.cond._S
    kc,mb=state['kc'],state['mbon']
    groups=dict(app=mb[state['app_local']],av=mb[state['av_local']],kc=kc,MDN=ctx.groups['MDN'],
                forward=ctx.groups['dVNC_to_A8_A9'],**ix.learned._C['steer'])
    groups['PDM-DN']=ctx.groups['PDM-DN']
    for key in ('left','right'):
        groups[key+'_ex']=np.setdiff1d(groups[key],[2714])
    for i in IDS:
        groups[str(i)]=np.array([i])
    manifest=json.loads((SOURCE/'manifest.json').read_text())
    cols=[i for k in 'hjk' for i in manifest['columns'][k]]
    baseline=json.loads((OUT/'rows.json').read_text())
    net=ctx.network(s)
    assert [int(net.skids[i]) for i in IDS]==[17379420,17537254]
    mats=np.load(SOURCE/f'seed{s}.npz')
    for mask in (range(1,4) if CUT else range(4)):
        path=DEST/f'{s}_{mask}.json'
        records=[]
        for row in baseline:
            if row['seed']!=s:
                continue
            slot,g=row['slot'],row['group']
            graph=ix.GRAPHS/f'{s}-{slot}-{g}.olb'
            assert ix.base.digest(graph)==row['graph']
            orig=ix.restore(graph,net,s)
            w,n=reset(orig.weights,kc,mb,cols,mats['initial'])
            assert n==row['changed']
            flip=[i for j,i in enumerate(IDS) if mask&(1<<j)]
            rec=dict(seed=s,mask=mask,slot=slot,group=g,graph=row['graph'])
            for arm,m in [('original',orig.weights),('restored',w)]:
                if CUT:
                    targets=np.concatenate([groups[k] for j,k in enumerate(('forward','PDM-DN')) if mask&(1<<j)])
                    weights,count=ablate(m,targets)
                    assert count==[0,4,2,6][mask]
                    network=replace(orig,weights=weights)
                else:
                    network=replace(orig,weights=crossed(m,flip))
                rec['signs']=[int(np.sign(network.weights[i].data[0])) for i in IDS]
                rec[arm]={}
                for mode,odor in [('blank','A'),('triangle','B')]:
                    ids=state['odor_'+odor.lower()]
                    sides=tuple(np.sort(ids[labels[ids]%4==b]) for b in (1,2))
                    r=ix.read_snapshot(s,g,'paired',ref['parameters'],groups,network,
                        receptors=sides,odor=odor,indexed=True,blank=mode=='blank')
                    if mask==0:
                        for a,b in zip(r['bins_hz'],row[arm][mode]['bins_hz'],strict=True):
                            assert all(a[k]==v for k,v in b.items())
                    rec[arm][mode]={k:r[k] for k in [*groups,'valence']}
            records.append(rec)
        assert len(records)==4
        path.write_text(json.dumps(records))
        print(s,mask,rec['signs'],flush=True)


if __name__=='__main__':
    assert os.environ.get('PYTHONHASHSEED')=='0'
    DEST.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(run,range(6)))
