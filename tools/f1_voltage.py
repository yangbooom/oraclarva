"""Read-only 0.1 ms observation of the two f1 neurons in frozen recall."""
from square_descending import OUT,ix,np,os,Path,tempfile,ThreadPoolExecutor,subprocess,prepare,hashlib
from square_cancellation import contrasts,stable


def main(root):
    native=ix.base.ROOT/'native'
    exe=root/'keys'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN','-DORACLARVA_PULSE_CLOCK','-DORACLARVA_F1_OBSERVER',
        *(native/f'{k}.cpp' for k in ('lif_core','mobile_brain','mobile_plasticity','square_keys')),
        '-o',exe],check=True)
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    odors=[list(map(str,st['odor_'+a])) for a in 'ab']+[[]]
    with np.load(OUT/'key_cells.npz') as z:
        counts=z['counts']
        np.testing.assert_array_equal(z['ids'][[468,1880]].astype(str),['4598109','15253921'])
    hashes=np.load(OUT/'keys.npz')['events']
    def run(job):
        key,folder,sha,_,h=job
        g,s,i,b=map(int,key.split('-'))
        idx=g,s,i,b//2,b%2,h
        raw=subprocess.check_output([exe,folder/'brain.olb',folder/'brain.orn',*odors[h]])
        pos=0
        log=np.empty((6,2,5))
        for k in range(1 if h==2 else 6):
            log[k]=np.frombuffer(raw,np.float64,10,pos).reshape(2,5)
            pos+=80
            c=np.frombuffer(raw,np.int64,3066,pos)
            np.testing.assert_array_equal(c,counts[idx][k])
            np.testing.assert_array_equal(log[k,:,4],c[[468,1880]])
            pos+=8*3066
            size=int(np.frombuffer(raw,np.uint32,1,pos)[0])
            pos+=4
            if h==2:
                assert size==0
                log[1:]=log[0]
            else:
                assert hashlib.sha256(raw[pos:pos+4*size]).hexdigest()==hashes[h,k]
            pos+=4*size
        assert pos==len(raw)
        return idx,log
    data=np.full((*counts.shape[:-1],2,5),np.nan)
    with ThreadPoolExecutor(5) as pool:
        for j,(idx,log) in enumerate(pool.map(run,prepare(root,ref,ctx,st)),1):
            data[idx]=log
            if j%48==0: print(j,flush=True)
    assert np.isfinite(data).all()
    np.save(OUT/'f1_voltage.npy',data)
    for i in range(5):
        print(i,stable(contrasts(data[...,i])))


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
