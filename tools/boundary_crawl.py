"""120-s uniform regression on the same experimental relay as the touch assay."""
from shared_conductance import (DEST as TOUCH,build,clock,host,Path,ThreadPoolExecutor,
                                shutil,subprocess,np,tempfile,json)
from track_d_native import extract,metrics,d
from oraclarva.research_baseline import baseline

from boundary_loop import isolate, context, DEFAULT, export_graph, extend
DEST=TOUCH.parent/'boundary_crawl98'
TOUCH=TOUCH.parent/'boundary_conductance98'


def run(exe,root,s,initial,graph):
    source=host.ROOT/f'data/local/research98/seed{s}'
    assert host.verify(source)['seed']==s
    folder=root/str(s)
    shutil.copytree(source,folder)
    path=folder/'axial'
    bridge=folder/'axial.bridge'
    bridge.write_text(clock(bridge.read_text(),path.read_text()))
    path.write_text(isolate(path.read_text()))
    shutil.copyfile(graph,folder/"brain.olb")
    raw=subprocess.check_output([exe,folder,'120000'])
    x=np.frombuffer(raw[:-8],np.float64).reshape(120000,46)
    low=float(np.frombuffer(raw[-8:],np.float64)[0])
    assert -.075<=low<=-.065
    arrays,lengths,center,heading=extract(x)
    row=metrics(s,initial,arrays,lengths,center,heading)
    file=DEST/f'seed{s}.npz'
    np.savez_compressed(file,**arrays)
    residual=d.check_trace(row,file)
    result=dict(run=row,low=low,trace=d.digest(file),speed_residual=residual)
    (DEST/f'{s}.json').write_text(json.dumps(result,indent=2))
    print(s,low,row['all_cycles'],flush=True)


if __name__=='__main__':
    verified=json.loads((TOUCH/'verified.json').read_text())['summary']
    assert verified["candidate"]["success"]>verified["baseline"]["success"]
    ctx,_=context(DEFAULT)
    edges=json.loads(ctx.fit.COMPILED.read_text())["edges"]
    DEST.mkdir(exist_ok=True)
    ref=baseline()
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=build(root,driver='research_host',preserve_feedback=True,pair_boundary=True)
        with ThreadPoolExecutor(3) as pool:
            jobs=[]
            for s in range(6):
                body,_=d.crawl.nav.make_larva(dict(ref['parameters'],seed=s))
                initial=body.body.mujoco.node_positions_m()[:,:2]*1e6
                graph=root/f"{s}.olb"
                export_graph(graph,extend(ctx,s,edges),np.r_[ctx.background_hz,np.zeros(6)],ctx.background_mv,s)
                jobs.append(pool.submit(run,exe,root,s,initial,graph))
            for job in jobs:
                job.result()
