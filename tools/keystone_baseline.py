"""Count Keystone spikes in the matched blank prefix, auditing all original outputs."""
import sys
import balanced_dynamic as bd
from balanced_dynamic import np,DEST,ix,Path,tempfile,subprocess,ThreadPoolExecutor


def probe(root,jobs,st):
    native=ix.base.ROOT/'native'
    exe=root/'short'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
        '-DORACLARVA_PROBE_THIN','-DORACLARVA_PREFIX_REPLAY',*(native/f'{k}.cpp' for k in
        ('lif_core','mobile_brain','mobile_plasticity','mobile_cast','matched_odor_probe')),'-o',exe],check=True)
    _,ctx,_=ix.base.d.load_reference()
    tasks=[]
    physical="--physical" in sys.argv
    cut="--cut" in sys.argv or physical
    nets=[ctx.network(s) for s in range(6)]
    for (folder,sha,ch,h),rows in jobs.items():
        for key,graph,c,_ in rows:
            s,i,g,a,j=key
            if j!=4 or not g or a: continue
            ids=list(map(int,nets[s].skids))
            cells=[ids.index(k) for k in (5030808,10831005)]
            (folder/'mbon.txt').write_text(' '.join(map(str,cells+list(st['mbon'][2:]))))
            if cut:
                net=ix.restore(graph,nets[s],s)
                w=net.weights.copy()
                for cell in cells:
                    lo,hi=w.indptr[cell:cell+2]
                    assert hi>lo
                    w.data[lo:hi]=0
                w.eliminate_zeros()
                from dataclasses import replace
                graph=graph.with_suffix('.cut')
                ix.base.export_graph(graph,replace(net,weights=w),ctx.background_hz,ctx.background_mv,s)
                restored=ix.restore(graph,nets[s],s).weights
                assert not restored[cells].nnz
                assert set((restored!=net.weights).nonzero()[0])==set(cells)
            tasks.append((key,folder,graph,c[:5000],sha,ch,h))
    assert len(tasks)==48
    if physical:
        return body(root,tasks,cache)
    def run(task):
        key,folder,graph,c,sha,ch,h=task
        raw=subprocess.check_output([exe,folder,graph,'5000'],input=c.tobytes())
        x=np.frombuffer(raw,np.int64).reshape(5000,55)
        with np.load(cache/(index[key]+'.npz')) as z:
            assert z['graph']==sha and z['channels']==ch and z['history']==h
            y=z['events'][:5000]
            if cut:
                return key,[int(q[:,5:7].any()) for q in (y,x)]+[int((x[:,a:b]!=y[:,a:b]).any()) for a,b in ((5,7),(0,5),(9,55))]
            np.testing.assert_array_equal(x[:,:7],y[:,:7])
            np.testing.assert_array_equal(x[:,9:],y[:,9:])
        return key,x[:,7:9].sum(0)
    with ThreadPoolExecutor(4) as pool:
        rows=list(pool.map(run,tasks))
    v=np.array([r[1] for r in rows])
    print(cache,v.sum(0),(v>0).sum(0),flush=True)
    np.savez_compressed(DEST/(cache.name+('_keystone_cut.npz' if cut else '_keystone.npz')),keys=[r[0] for r in rows],counts=v)


def body(root,tasks,cache):
    import shutil
    exe=ix.base.build(root,counter=True,thin=True)
    with np.load(DEST/(cache.name+'_keystone_cut.npz')) as z:
        expected={tuple(k):v[:2] for k,v in zip(z['keys'],z['counts'])}
    def run(job):
        task,arm=job
        key,folder,cut,_,sha,ch,_=task
        base=ix.base.ROOT/f'data/local/research98/seed{key[0]}'
        graph=cut if arm else cut.with_suffix('.olb')
        assert ix.base.digest(folder/'brain.orn')==ch
        assert (ix.base.digest(graph)==sha)==(arm==0)
        with tempfile.TemporaryDirectory(dir=root) as tmp:
            d=Path(tmp)
            shutil.copytree(base,d,dirs_exist_ok=True)
            shutil.copyfile(graph,d/'brain.olb')
            shutil.copyfile(folder/'brain.orn',d/'brain.orn')
            raw=subprocess.check_output([exe,d,'5000','0'],stderr=subprocess.PIPE)
        x=np.frombuffer(raw,np.float64).reshape(5000,46)
        assert np.isfinite(x).all() and x[:,45].any()==expected[key][arm]
        delta=x[:,:2]-x[:,9:11]
        angle=np.degrees(np.arctan2(delta[:,1],-delta[:,0]))
        hit=np.flatnonzero(abs(angle)>=30)
        return (*key,arm),angle,int(hit[0]) if hit.size else -1
    with ThreadPoolExecutor(6) as pool:
        results=list(pool.map(run,[(t,a) for t in tasks for a in range(2)]))
    keys,angles,times=zip(*results)
    hits=np.array(times).reshape(-1,2)>=0
    print(cache,hits.sum(0),'lost',sum(hits[:,0]&~hits[:,1]),'gained',sum(~hits[:,0]&hits[:,1]),flush=True)
    np.savez_compressed(DEST/(cache.name+'_keystone_body.npz'),keys=keys,angles=angles,times=times)


if __name__=='__main__':
    for gap in (False,True):
        cache=DEST/('dynamic_gap' if gap else 'dynamic')
        with np.load(cache.with_suffix('.npz')) as z:
            index={tuple(map(int,r[:-1])):r[-1] for r in z['index']}
        with tempfile.TemporaryDirectory() as tmp:
            bd.main(Path(tmp),clock=probe,gap=gap)
