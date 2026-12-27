"""Replay identical concentration prefixes across odor, acquired graph and cutoff."""
from choice_neural import (ARMS,read,DEST,ix,np,tempfile,Path,subprocess,prepare,
                           ThreadPoolExecutor,os,shutil,concentrations)

OUT=DEST/'forward'


def run(root):
    exe=root/'prefix'
    native=ix.base.ROOT/'native'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN','-DORACLARVA_ODOR_CUT','-DORACLARVA_PREFIX_REPLAY',
        '-DORACLARVA_TEST_FORWARD_LAYOUT',*(native/f'{k}.cpp' for k in
        ('lif_core','mobile_brain','mobile_plasticity','mobile_cast','matched_odor_probe')),'-o',exe],check=True)
    jobs={j[0]:j for j in prepare(root,8)}
    ids=ix.learned.cond._S['mbon']
    OUT.mkdir(exist_ok=True)
    def replay(row):
        arm,s,i,b,a,j,end,t=row[:8]
        key=(s,i,b,a,j)
        path=OUT/('-'.join(map(str,row[:6]))+'.npz')
        if path.exists(): return
        x,_=read(key,ARMS[0])
        z,cut=read(key,ARMS[arm+1])
        assert t==end and cut<=t
        np.testing.assert_array_equal(x[:t,:39],z[:t,:39])
        base=jobs[key][1]
        width=float((base/'body.params').read_text().split()[21])/1000
        c=concentrations(x,2*j-1,width)[:t+1].tobytes()
        with np.load(DEST/'neural'/('-'.join(map(str,key))+'.npz')) as f:
            ref=f['events'][[0,arm+1],:t+1]
        events=np.empty((2,2,2,t-cut+1,34),np.uint8)
        cells=None
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            d=Path(tmp)
            (d/'mbon.txt').write_text(' '.join(map(str,ids)))
            for name in ('cast','cast.steer','cast.hold'):
                shutil.copyfile(base/name,d/name)
            for g,h in np.ndindex(2,2):
                _,folder,channel,*_=jobs[s,i,g,h,j]
                shutil.copyfile(channel,d/'brain.orn')
                for q in range(2):
                    result=subprocess.run([exe,d,folder/'brain.olb',str(t+1)],input=c,
                        env=dict(os.environ,ORACLARVA_CUT_MS=str(cut if q else 20000)),capture_output=True,check=True)
                    y=np.frombuffer(result.stdout,np.int64).reshape(t+1,84)
                    layout=np.fromstring(result.stderr.decode(),sep=' ',dtype=int)
                    assert len(set(layout))==29
                    if cells is None: cells=layout
                    np.testing.assert_array_equal(cells,layout)
                    np.testing.assert_array_equal(y[:,55:].sum(1),y[:,3])
                    if (g,h)==(b,a): np.testing.assert_array_equal(y[:,:55],ref[q])
                    if q: np.testing.assert_array_equal(y[:cut],before)
                    else: before=y[:cut]
                    assert y.min()>=0 and y.max()<256
                    events[g,h,q]=np.column_stack((y[cut:,:5],y[cut:,55:]))
        tmpfile=path.with_suffix('.partial.npz')
        np.savez_compressed(tmpfile,events=events,cells=cells,row=row,cut=cut)
        tmpfile.replace(path)
    with ThreadPoolExecutor(5) as pool:
        for n,_ in enumerate(pool.map(replay,np.load(DEST/'axial_prefix.npy')),1):
            if n%15==0: print(n,flush=True)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    with tempfile.TemporaryDirectory() as tmp:
        run(Path(tmp))
