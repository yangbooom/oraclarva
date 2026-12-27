"""Test convergence with baseline current dynamics; collect the full axial event panel."""
from shared_crawl import (host,clock,transform,baseline,d,extract,metrics,np,json,Path,
                          tempfile,shutil,subprocess,ThreadPoolExecutor,DEST as PRIOR)

DEST=PRIOR.parent/'relay_crawl98'


def apply_relay(folder):
    path=folder/'axial'
    bridge=folder/'axial.bridge'
    bridge.write_text(clock(bridge.read_text(),path.read_text()))
    path.write_text(transform(path.read_text(),True))


def run(exe,root,s,initial):
    source=host.ROOT/f'data/local/research98/seed{s}'
    assert host.verify(source)['seed']==s
    folder=root/str(s)
    shutil.copytree(source,folder)
    apply_relay(folder)
    raw=subprocess.check_output([exe,folder])
    a=np.frombuffer(raw,dtype=[('trace','<f8',46),('events','u1',44)]).reshape(120000)
    x,y=a['trace'],a['events']
    np.testing.assert_array_equal(x[:,39:45],y[:,13:19])
    assert not y[:,3].any()
    arrays,lengths,center,heading=extract(x)
    row=metrics(s,initial,arrays,lengths,center,heading)
    with np.load(d.STEP.with_suffix('')/f'seed{s}.npz') as ref:
        parity=host.compare_trace(x,ref)
        parity['different']=[k for k in ref.files if not np.array_equal(ref[k],arrays[k])]
    file=DEST/f'seed{s}.npz'
    np.savez_compressed(file,**arrays,events=y)
    result=dict(run=row,trace=d.digest(file),speed_residual=d.check_trace(row,file),parity=parity)
    (DEST/f'{s}.json').write_text(json.dumps(result,indent=2))
    print(s,parity,flush=True)


if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    ref=baseline()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=host.build(root,driver='relay_crawl')
        with ThreadPoolExecutor(6) as pool:
            jobs=[]
            for s in range(6):
                body,_=d.crawl.nav.make_larva(dict(ref['parameters'],seed=s))
                initial=body.body.mujoco.node_positions_m()[:,:2]*1e6
                jobs.append(pool.submit(run,exe,root,s,initial))
            for job in jobs:
                job.result()
