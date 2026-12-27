"""120-s uniform regression on the same experimental relay as the touch assay."""
from shared_conductance import (DEST as TOUCH,build,clock,transform,host,Path,ThreadPoolExecutor,
                                shutil,subprocess,np,tempfile,json)
from track_d_native import extract,metrics,d
from oraclarva.research_baseline import baseline

DEST=TOUCH.parent/'shared_crawl98'


def run(exe,root,s,initial):
    source=host.ROOT/f'data/local/research98/seed{s}'
    assert host.verify(source)['seed']==s
    folder=root/str(s)
    shutil.copytree(source,folder)
    path=folder/'axial'
    bridge=folder/'axial.bridge'
    bridge.write_text(clock(bridge.read_text(),path.read_text()))
    path.write_text(transform(path.read_text(),True))
    raw=subprocess.check_output([exe,folder,'120000'])
    x=np.frombuffer(raw[:-8],np.float64).reshape(120000,46)
    low=float(np.frombuffer(raw[-8:],np.float64)[0])
    assert np.isfinite(low) and low<=-.065
    arrays,lengths,center,heading=extract(x)
    row=metrics(s,initial,arrays,lengths,center,heading)
    file=DEST/f'seed{s}.npz'
    np.savez_compressed(file,**arrays)
    residual=d.check_trace(row,file)
    result=dict(run=row,low=low,trace=d.digest(file),speed_residual=residual)
    (DEST/f'{s}.json').write_text(json.dumps(result,indent=2))
    print(s,low,row['all_cycles'],flush=True)


if __name__=='__main__':
    assert json.loads((TOUCH/'report.json').read_text())['passed']
    DEST.mkdir(exist_ok=True)
    ref=baseline()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=build(root,driver='research_host')
        with ThreadPoolExecutor(6) as pool:
            jobs=[]
            for s in range(6):
                body,_=d.crawl.nav.make_larva(dict(ref['parameters'],seed=s))
                initial=body.body.mujoco.node_positions_m()[:,:2]*1e6
                jobs.append(pool.submit(run,exe,root,s,initial))
            for job in jobs:
                job.result()
