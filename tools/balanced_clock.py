"""Control for naturally varying odor onset without changing pulse shape."""
from balanced_dynamic import DEST,ix,np,os,Path,tempfile,ThreadPoolExecutor,subprocess,main


def clock(root,jobs,st):
    exe=root/'clock'
    native=ix.base.ROOT/'native'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN','-DORACLARVA_ONSET_PROBE',*(native/f'{k}.cpp' for k in
        ('lif_core','mobile_brain','mobile_plasticity','retention_onset')),'-o',exe],check=True)
    with np.load(DEST/'onset.npz') as z:
        times=z['onset']
    y=np.full((6,2,5,2,5,3),np.nan)
    work={}
    for (folder,sha,_,_),items in jobs.items():
        for (s,i,g,a,h),graph,_,_ in items:
            if h>4: continue
            t=1000 if h==4 else int(times[s,i,h])
            if t==20000: continue
            work.setdefault((folder,graph,t),[]).append((s,i,g,a,h))
    def run(item):
        (folder,graph,t),keys=item
        raw=subprocess.check_output([exe,folder,graph,str(t),'clock'])
        x=np.frombuffer(raw,np.int64).reshape(2,53)
        m=x[:,5:]
        v=np.column_stack(((m[:,st['app_local']].mean(1)-m[:,st['av_local']].mean(1))/2,
                           x[:,3]/58,x[:,4]/4))
        for key in keys: y[key]=v[0]-v[1]
    print('unique',len(work),flush=True)
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(run,work.items()))
    for s in range(6):
        with np.load(DEST/f'{s}.npz') as z:
            r=z['values'][...,:3]
        np.testing.assert_allclose(y[s,:,:,:,4],r[:,:,:2]-r[:,:,2:],atol=1e-12,rtol=0)
    valid=(times!=20000).all((1,2))
    np.testing.assert_array_equal(valid,[True]*5+[False])
    for v in (y[valid,...,4,:],y[valid,...,:4,:].mean(-2)):
        a=v[:,:,1:,:,0].mean(1).reshape(5,2,2,2)
        d=(a[:,:,0]-a[:,:,1])*np.array([[1,-1],[-1,1]])
        print(d.round(3).reshape(5,4),(d>0).all((1,2)).sum())
    np.savez_compressed(DEST/'clock.npz',values=y,times=times)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),clock)
