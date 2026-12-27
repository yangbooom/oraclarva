"""Symmetric frozen-recall intervention at both n1 output rows."""
from square_descending import OUT,ix,np,os,Path,tempfile,ThreadPoolExecutor,subprocess,prepare,hashlib
from square_cancellation import stable,contrasts
from dataclasses import replace


def change(w,rows,sign):
    if sign not in (-1,0,1):
        raise ValueError('unexpected sign')
    x=w.copy()
    for j in rows:
        sl=slice(x.indptr[j],x.indptr[j+1])
        x.data[sl]=sign*np.abs(x.data[sl])
    x.eliminate_zeros()
    return x


def main(root):
    native=ix.base.ROOT/'native'
    exe=root/'keys'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN','-DORACLARVA_PULSE_CLOCK',*(native/f'{k}.cpp' for k in
        ('lif_core','mobile_brain','mobile_plasticity','square_keys')),'-o',exe],check=True)
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    odors=[list(map(str,st['odor_'+a])) for a in 'ab']+[[]]
    with np.load(OUT/'key_cells.npz') as z:
        ids=list(map(str,z['ids']))
        original=z['counts']
        f=z['forward']
    events=np.load(OUT/'keys.npz')['events']
    rows=[ids.index(str(v)) for v in (15398730,6703240)]
    nets=[ctx.network(s) for s in range(6)]
    jobs=[]
    for key,folder,sha,_,h in prepare(root,ref,ctx,st):
        g,s,i,b=map(int,key.split('-'))
        idx=g,s,i,b//2,b%2,h
        if not h:
            source=ix.restore(folder/'brain.olb',nets[s],s)
            assert list(map(str,source.skids))==ids
            for sign in (1,-1,0):
                w=change(source.weights,rows,sign)
                graph=folder/f'n1_{sign}.olb'
                ix.base.export_graph(graph,replace(source,weights=w),ctx.background_hz,ctx.background_mv,s)
                assert (ix.restore(graph,nets[s],s).weights!=w).nnz==0
        for sign in (1,-1,0):
            jobs.append((idx,sign,folder,sha))
    def run(job):
        idx,sign,folder,sha=job
        h=idx[-1]
        graph=folder/f'n1_{sign}.olb'
        raw=subprocess.check_output([exe,graph,folder/'brain.orn',*odors[h]])
        pos=0
        c=np.empty((6,len(ids)),np.int32)
        for k in range(6 if h!=2 else 1):
            c[k]=np.frombuffer(raw,np.int64,len(ids),pos)
            pos+=8*len(ids)
            size=int(np.frombuffer(raw,np.uint32,1,pos)[0])
            pos+=4
            if h==2:
                assert size==0
                c[1:]=c[0]
            else:
                assert hashlib.sha256(raw[pos:pos+4*size]).hexdigest()==events[h,k]
            pos+=4*size
        assert pos==len(raw)
        same=ix.base.digest(graph)==sha
        if same:
            np.testing.assert_array_equal(c,original[idx])
        return idx,sign,c,same
    data=np.full((3,*original.shape),-1,np.int32)
    checks=0
    with ThreadPoolExecutor(6) as pool:
        for j,(idx,sign,c,same) in enumerate(pool.map(run,jobs),1):
            data[((1,-1,0).index(sign),*idx)]=c
            checks+=same
            if not j%144: print(j,checks,flush=True)
    assert checks and (data>=0).all()
    np.savez_compressed(OUT/'n1_sign.npz',counts=data,rows=rows,forward=f,pdm=ctx.groups['PDM-DN'])
    for name,c in zip(('original','positive','negative','off'),[original,*data]):
        x=contrasts(np.stack([c[...,rows].sum(-1),c[...,f].sum(-1),-c[...,ctx.groups['PDM-DN']].sum(-1)],-1))
        print(name,stable(x),x[...,1].mean((1,4)).round(2).tolist())


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
