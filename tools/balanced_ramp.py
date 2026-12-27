"""Separate the initial rise from sustained bilateral odor input."""
from balanced_dynamic import DEST,ix,np,os,Path,tempfile,ThreadPoolExecutor,subprocess,main
from audit_movement_exposure import adaptation_drive


def ramp(root,jobs,st):
    exe=root/'ramp'
    native=ix.base.ROOT/'native'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN','-DORACLARVA_FACTOR_PROBE','-DORACLARVA_ONSET_PROBE',
        *(native/f'{k}.cpp' for k in ('lif_core','mobile_brain','mobile_plasticity','balanced_ramp')),
        '-o',exe],check=True)
    with np.load(DEST/'factor.npz') as z:
        times=z['times']
        ref=z['panel'][...,5,5:]
    with np.load(DEST/'clock.npz') as z:
        square=z['values']
    values=np.full((6,2,2,4,4,48),np.nan)
    lags=np.full((6,2,4),-1)
    batch=[]
    for (folder,_,_,_),items in jobs.items():
        rows=[r for r in items if r[0][2] in (1,2) and r[0][3]==0 and r[0][4]<4]
        if not rows: continue
        (s,i,g,a,h),graph,c,_=rows[0]
        t=times[s,i,h]
        ticks=np.flatnonzero((adaptation_drive(c)[t:t+2000]*48000>=150).all(1))
        if ticks.size: batch.append((folder,graph,c,t,ticks[0],rows))
    def replay(item):
        folder,graph,c,t,lag,rows=item
        raw=subprocess.check_output([exe,folder,graph,str(t),str(lag)],input=c[:t+2000].tobytes())
        x=np.frombuffer(raw,np.int64).reshape(5,48)
        v=x[:4]-x[4]
        for (s,i,g,a,h),_,_,_ in rows:
            assert times[s,i,h]==t
            np.testing.assert_array_equal(v[3],ref[s,i,g-1,h])
            value=(v[0,st['app_local']].mean()-v[0,st['av_local']].mean())/2
            np.testing.assert_allclose(value,square[s,i,g,0,h,0],atol=1e-12)
            lags[s,i,h]=lag
            values[s,i,g-1,h]=v
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(replay,batch))
    assert np.array_equal(np.isfinite(values).all((2,4,5)),lags>=0)
    v=values[...,st['app_local']].mean(-1)-values[...,st['av_local']].mean(-1)
    d=v[:,:,0]-v[:,:,1]
    print('hit',np.sum(lags>=0,axis=(1,2)),'lag',np.unique(lags,return_counts=True))
    print('exact',np.sum((values[...,2,:]==values[...,3,:]).all((2,4))))
    print('per seed',np.nanmean(d[:5],axis=(1,2)).round(4))
    np.savez_compressed(DEST/'ramp.npz',values=values,lags=lags,d=d)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),ramp)
