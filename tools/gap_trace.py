"""Host-only trace accounting in a private copy of the compiled training kernel."""
from matched_delay import OUT as GAP,ProcessPoolExecutor,sha256,patch,sim,ix,np,json,ORDERS,graph_for,os,Path,tempfile
from mbe_restore import IDS
import importlib.util

OUT=GAP.parent/'gap_trace98'
BOUNDS=np.array([0,20000,35000,55000,70000,90000,100000])


def instrument(path,reset=False):
    text=Path(sim._run_kernel.py_func.__code__.co_filename).read_text()
    def insert(old,new):
        nonlocal text
        assert text.count(old)==1
        text=text.replace(old,new)
    insert('replay_start=35000,','replay_start=35000, accounting=None,')
    insert('        slot = step % delay','''        if accounting is not None:
            bounds, targets, old_trace, stats = accounting
            if step == 0:
                stage = 0
            if step == bounds[stage+1]:
                stage += 1
            if step == 20000:
                old_trace[:] = kc_tr
            if step == bounds[stage]:
                stats[stage,0] = kc_tr.sum()
                stats[stage,1] = old_trace.sum()
                stats[stage,2] = dan_tr.sum()
        slot = step % delay''')
    insert('                    for kc in range(n_kc):','''                    if accounting is not None:
                        for j in range(2):
                            if da[targets[j]] > 0:
                                stats[stage,3+j] += 1
                                stats[stage,5+j] += da[targets[j]]
                    for kc in range(n_kc):''')
    insert('                                km[kc, m] *= f','''                                prior = km[kc,m]
                                km[kc, m] *= f
                                if accounting is not None and (m==targets[0] or m==targets[1]):
                                    delta = abs(prior)-abs(km[kc,m])
                                    stats[stage,7] += delta
                                    stats[stage,8] += delta * old_trace[kc]/kc_tr[kc]''')
    insert('                kc_tr[kc] *= kc_decay','''                kc_tr[kc] *= kc_decay
                if accounting is not None:
                    old_trace[kc] *= kc_decay''')
    if reset:
        insert('                old_trace[:] = kc_tr','                kc_tr[:] = 0.0')
    path.write_text(text.replace('@njit(cache=True)','@njit(cache=False)'))


def run(job):
    s,path,reset=job
    folder=OUT/"reset" if reset else OUT
    spec=importlib.util.spec_from_file_location('gap_kernel',path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    net=ctx.network(s)
    targets=np.array([list(st['mbon']).index(net.skids.index(i)) for i in IDS])
    refs=json.loads((GAP/f'{s}.json').read_text())
    for o in ORDERS:
        for e in (0,1,2):
            g=o[e%2]+'+'
            r,=[v for v in refs if (v['order'],v['group'])==(o,g)]
            hits=np.load(GAP/f'{s}-{o}-{g}.npz')['hits']
            if e==2:
                hits=np.zeros_like(hits)
            stats=np.zeros((3,6,9))
            cycle=0
            def wrapped(*args):
                nonlocal cycle
                audit=np.zeros((100000,1+(len(net.skids)+63)//64),np.uint64)
                assert np.array_equal(args[23],st['mbon'])
                old=np.zeros(len(st['kc']))
                mod.run_kernel(*args,None,(False,True,(e%2)*70000,hits[cycle],audit),35000,
                               (BOUNDS,targets,old,stats[cycle]))
                assert sha256(audit).hexdigest()==r['background_odor'][cycle]
                cycle+=1
            with patch.object(sim,'_run_kernel',wrapped):
                trained,_=ix.base.d.train_memory(net,ctx,st,s,g,'paired',second=bool(e%2),match_draws=True)
            dest=GAP/f'{s}-{o}-{g}.olb' if e!=2 else graph_for(s,o,'omit')
            assert cycle==3
            if reset:
                with np.load(OUT/f'{s}-{o}-{e}.npz') as baseline:
                    np.testing.assert_array_equal(stats[0,0],baseline['stats'][0,0])
                ix.base.export_graph(folder/f'{s}-{o}-{e}.olb',trained,ctx.background_hz,ctx.background_mv,s)
            else:
                assert (ix.restore(dest,net,s).weights!=trained.weights).nnz==0
            cols=st['mbon'][targets]
            loss=abs(net.weights[st['kc']][:,cols]).sum()-abs(trained.weights[st['kc']][:,cols]).sum()
            np.testing.assert_allclose(stats[:,:,7].sum(),loss,atol=1e-8,rtol=0)
            np.savez_compressed(folder/f'{s}-{o}-{e}.npz',stats=stats,bounds=BOUNDS)
            print(s,o,e,round(float(loss),3),flush=True)


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    import sys
    reset='--reset' in sys.argv
    OUT.mkdir(exist_ok=True)
    if reset:
        (OUT/'reset').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp,ProcessPoolExecutor(6) as pool:
        path=Path(tmp)/'gap_kernel.py'
        instrument(path,reset)
        list(pool.map(run,[(s,path,reset) for s in range(6)]))
