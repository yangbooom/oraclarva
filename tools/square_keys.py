"""Cross positive ORN event keys while retaining each circuit and background."""
from square_descending import (OUT,ix,np,os,Path,tempfile,ThreadPoolExecutor,
                               subprocess,prepare,hashlib)


def main(root):
    native=ix.base.ROOT/'native'
    exe=root/'keys'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN','-DORACLARVA_PULSE_CLOCK',*(native/f'{k}.cpp' for k in
        ('lif_core','mobile_brain','mobile_plasticity','square_keys')),'-o',exe],check=True)
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    groups=[st['mbon'][st[k+'_local']] for k in ('app','av')]
    groups.extend([ctx.groups['dVNC_to_A8_A9'],ctx.groups['PDM-DN']])
    n=len(ctx.network(0).skids)
    odors=[list(map(str,st['odor_'+a])) for a in 'ab']
    jobs=prepare(root,ref,ctx,st)
    def run(job):
        key,folder,sha,y,h=job
        g,s,i,b=map(int,key.split('-'))
        with np.load(OUT/f'{key}-{h}.npz') as z:
            assert z['graph']==sha
            original=z['counts']
        hashes=[]
        if h==2:
            c=np.tile(original,(6,1))
        else:
            raw=subprocess.check_output([exe,folder/'brain.olb',folder/'brain.orn',*odors[h]])
            pos=0
            c=np.zeros((6,n),np.int64)
            for k in range(6):
                c[k]=np.frombuffer(raw,np.int64,n,pos)
                pos+=8*n
                size=int(np.frombuffer(raw,np.uint32,1,pos)[0])
                pos+=4
                events=np.frombuffer(raw,np.uint32,size,pos)
                assert size and np.isin(events%4096,st['odor_'+'ab'[h]]).all()
                assert events.min()//4096>=10000 and events.max()//4096<30000
                hashes.append(hashlib.sha256(events.tobytes()).hexdigest())
                pos+=4*size
            assert pos==len(raw)
            np.testing.assert_array_equal(c[s],original)
        app,av,fwd,pdm=[c[:,ids].mean(1)/2 for ids in groups]
        v=np.stack([app-av,fwd,-pdm],axis=1)
        np.testing.assert_allclose(v[s],y[:3]*[1,1,-1],atol=1e-10)
        return (g,s,i,b//2,b%2,h),v,hashes,c
    panel=np.full((2,6,2,2,2,3,6,3),np.nan)
    counts=np.full((*panel.shape[:-1],n),-1,np.int32)
    expected={}
    with ThreadPoolExecutor(6) as pool:
        for j,(key,v,hashes,c) in enumerate(pool.map(run,jobs),1):
            panel[key]=v
            counts[key]=c
            assert expected.setdefault(key[-1],hashes)==hashes
            if not j%48: print(j,flush=True)
    assert np.isfinite(panel).all()
    events=np.array([expected[0],expected[1]])
    if (OUT/'keys.npz').exists():
        with np.load(OUT/'keys.npz') as z:
            np.testing.assert_array_equal(z['values'],panel)
            np.testing.assert_array_equal(z['events'],events)
    else:
        np.savez_compressed(OUT/'keys.npz',values=panel,events=events)
    assert (counts>=0).all()
    np.savez_compressed(OUT/'key_cells.npz',counts=counts,ids=ctx.network(0).skids,
                        forward=groups[2],mbon=st['mbon'],app=groups[0],av=groups[1])


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
