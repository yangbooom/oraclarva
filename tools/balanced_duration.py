"""Factor pulse start and exposure length with matched blanks."""
from balanced_dynamic import DEST,ix,np,os,Path,tempfile,ThreadPoolExecutor,subprocess,main


def duration(root,jobs,st,pulse=False):
    exe=root/'duration'
    native=ix.base.ROOT/'native'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN','-DORACLARVA_ONSET_PROBE',*(['-DORACLARVA_PULSE_CLOCK'] if pulse else []),*(native/f'{k}.cpp' for k in
        ('lif_core','mobile_brain','mobile_plasticity','balanced_pulse' if pulse else 'balanced_duration')),'-o',exe],check=True)
    with np.load(DEST/'ramp.npz') as z:
        lag=z['lags']
        ref=z['values']
    if pulse:
        with np.load(DEST/'duration.npz') as z:
            ref=z['values']
    with np.load(DEST/'onset.npz') as z:
        times=z['onset']
    values=np.full((6,2,2,4,2,2,48),np.nan)
    work={}
    for (folder,_,_,_),items in jobs.items():
        for (s,i,g,a,h),graph,_,_ in items:
            if h>=4 or a or g not in (1,2) or lag[s,i,h]<0: continue
            work.setdefault((folder,graph,times[s,i,h],lag[s,i,h]),[]).append((s,i,g-1,h))
    def run(item):
        (folder,graph,t,l),keys=item
        raw=subprocess.check_output([exe,folder,graph,str(t),str(l)])
        if pulse:
            x=np.frombuffer(raw,np.int64).reshape(2,3,48)
            v=x[:,:2]-x[:,2:]
        else:
            x=np.frombuffer(raw,np.int64).reshape(2,2,2,48)
            v=x[:,0]-x[:,1]
        for key in keys:
            if pulse:
                np.testing.assert_array_equal(v[[0,1],[0,1]],ref[key][:,1])
            else:
                np.testing.assert_array_equal(v[0,1],ref[key][0])
                np.testing.assert_array_equal(v[1,0],ref[key][1])
            values[key]=v
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(run,work.items()))
    assert np.array_equal(np.isfinite(values).all((2,4,5,6)),lag>=0)
    v=values[...,st['app_local']].mean(-1)-values[...,st['av_local']].mean(-1)
    d=v[:,:,0]-v[:,:,1]
    hz=d/2 if pulse else d/np.stack((2-lag/1000,np.full_like(lag,2)),axis=-1)[...,None,:]
    for a in (d,hz):
        m=np.nanmean(a[:5],axis=(1,2))
        print(m.round(3).reshape(5,4),(m>0).sum(0))
    np.savez_compressed(DEST/('pulse.npz' if pulse else 'duration.npz'),values=values,d=d,hz=hz,lag=lag)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        import sys
        from functools import partial
        main(Path(tmp),partial(duration,pulse="--pulse" in sys.argv))
