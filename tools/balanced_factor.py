"""Cross rate ceiling, bilateral averaging, and background inhibition removal."""
from balanced_dynamic import DEST,CACHE,ix,np,os,Path,tempfile,ThreadPoolExecutor,subprocess,main


def factor(root,jobs,st):
    exe=root/'factor'
    native=ix.base.ROOT/'native'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN','-DORACLARVA_FACTOR_PROBE',*(native/f'{k}.cpp' for k in
        ('lif_core','mobile_brain','mobile_plasticity','balanced_factor')),'-o',exe],check=True)
    with np.load(DEST/'onset.npz') as z:
        times=z['onset']
        ref=z['terms']
    with np.load(DEST/'dynamic.npz') as z:
        lookup={tuple(map(int,r[:-1])):r[-1] for r in z['index']}
    panel=np.full((6,2,2,4,8,53),np.nan)
    batch=[]
    for (folder,sha,_,_),items in jobs.items():
        active=[r for r in items if r[0][2] in (1,2) and r[0][3]==0 and r[0][4]<4
                and times[r[0][0],r[0][1],r[0][4]]<20000]
        if active: batch.append((folder,sha,active))
    def totals(name,t):
        with np.load(CACHE/(name+'.npz')) as z:
            x=z['events'][t:t+2000].sum(0,dtype=np.int64)
        return np.r_[x[:5],x[7:]]
    def replay(job):
        folder,sha,rows=job
        (s,i,g,a,h),graph,c,_=rows[0]
        t=times[s,i,h]
        raw=subprocess.check_output([exe,folder,graph,str(t)],input=c[:t+2000].tobytes())
        y=np.frombuffer(raw,np.int64).reshape(8,53)
        for key,_,_,_ in rows:
            s,i,g,a,h=key
            assert t==times[s,i,h]
            np.testing.assert_array_equal(y[0],totals(lookup[key],t))
            panel[s,i,g-1,h]=y-totals(lookup[s,i,g,a,4],t)
    print('unique',len(batch),flush=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(replay,batch))
    assert np.isfinite(panel[:5]).all() and np.isnan(panel[5]).all()
    mb=panel[...,5:]
    val=mb[...,st['app_local']].mean(-1)-mb[...,st['av_local']].mean(-1)
    np.testing.assert_allclose(val[:5,...,0],ref[:5,:,1:3,0,:,0,0],atol=1e-10)
    d=(val[:5,:,0]-val[:5,:,1]).mean((1,2))
    print('seed x mask',d.round(3),'mean',d.mean(0).round(3),'positive',(d>0).sum(0))
    np.savez_compressed(DEST/'factor.npz',panel=panel,aligned=d,times=times)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),factor)
