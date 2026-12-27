"""Replay 50 ms KC histories and verify MBON totals in each arm."""
from balanced_dynamic import DEST,CACHE,ix,np,os,Path,tempfile,ThreadPoolExecutor,subprocess,main


def replay(root,jobs,st):
    exe=root/'kc'
    native=ix.base.ROOT/'native'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN','-DORACLARVA_FACTOR_PROBE','-DORACLARVA_ONSET_PROBE',
        *(native/f'{k}.cpp' for k in ('lif_core','mobile_brain','mobile_plasticity','balanced_ramp')),
        '-o',exe],check=True)
    with np.load(DEST/'ramp.npz') as z:
        lags=z['lags']
        ref=z['values']
    with np.load(DEST/'dynamic.npz') as z:
        lookup={tuple(map(int,r[:-1])):r[-1] for r in z['index']}
    with np.load(DEST/'onset.npz') as z:
        times=z['onset']
    bins=np.full((6,2,2,4,6,40,222),-1,np.int32)
    work=[]
    for (folder,_,_,_),items in jobs.items():
        rows=[r for r in items if r[0][2] in (1,2) and r[0][3]==0 and r[0][4]<4 and r[0][0]<5]
        if rows:
            (folder/'kc.txt').write_text(' '.join(map(str,st['kc'])))
            work.append((folder,rows))
    def run(item):
        folder,rows=item
        (s,i,g,a,h),graph,c,_=rows[0]
        t=times[s,i,h]
        lag=lags[s,i,h]
        raw=subprocess.check_output([exe,folder,graph,str(t),str(lag if lag>=0 else 2000),'kc'],
                                    input=c[:t+2000].tobytes())
        x=np.frombuffer(raw,dtype=[('kc','i4',(40,222)),('mb','i8',(48,))])
        assert len(x)==6
        for key,_,_,_ in rows:
            s,i,g,a,h=key
            assert times[s,i,h]==t and lags[s,i,h]==lag
            if lag>=0:
                np.testing.assert_array_equal(x['mb'][:4]-x['mb'][4],ref[s,i,g-1,h])
            for arm,idx in [(5,key),(4,(s,i,g,a,4))]:
                with np.load(CACHE/(lookup[idx]+'.npz')) as z:
                    np.testing.assert_array_equal(x['mb'][arm],z['events'][t:t+2000,7:].sum(0))
            bins[s,i,g-1,h]=x['kc']
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(run,work))
    assert bins[:5].min()>=0 and (bins[5]==-1).all()
    np.savez_compressed(DEST/'kc_recall.npz',bins=bins,lags=lags,ids=st['kc'])
    print(len(work),'unique histories')


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),replay)
