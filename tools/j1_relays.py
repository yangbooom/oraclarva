"""Read actual bilateral output spikes on the archived matched j1 trajectory panel."""
from mbe_restore import (OUT,ORDERS,ix,paths,np,json,Path,tempfile,ThreadPoolExecutor,
                         subprocess,shutil,IDS)
import hashlib
DEST=OUT/'relays'
PAIRS=((1885,722),(1880,468),(2396,905),(2600,1238),(698,552))


def build(root):
    native=ix.base.ROOT/'native'
    source=(native/'hjk_sensory_replay.cpp').read_text()
    marker='std::cout.write(reinterpret_cast<char*>(row),sizeof(row));'
    assert source.count(marker)==1
    cells=','.join(str(i) for pair in PAIRS for i in pair)
    extra='for(int i:{'+cells+'}){auto n=loop.brain().counts().at(i);std::cout.write(reinterpret_cast<char*>(&n),sizeof(n));}'
    p=root/'relays.cpp'
    p.write_text(source.replace(marker,marker+extra))
    exe=root/'probe'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
                    '-DORACLARVA_PROBE_THIN','-I',native,p,*(native/f'{k}.cpp' for k in
                    ('lif_core','mobile_brain','mobile_plasticity','mobile_cast')),'-o',exe],check=True)
    return exe


def cut_graph(path,folder,ctx,net,s,ids):
    from dataclasses import replace
    graph=ix.restore(path,net,s)
    w=graph.weights.tolil(copy=True)
    targets=np.array(PAIRS[:3]).ravel()
    for i in ids:
        w[i,targets]=0
    w=w.tocsr()
    w.eliminate_zeros()
    diff=graph.weights-w
    assert set(diff.nonzero()[0])==set(ids) and set(diff.nonzero()[1])==set(targets)
    assert (diff.data<0).all()
    dest=folder/path.name
    ix.base.export_graph(dest,replace(graph,weights=w),ctx.background_hz,ctx.background_mv,s)
    assert (ix.restore(dest,net,s).weights!=w).nnz==0
    return dest


def main(root,cut=False,order='AB',cross=False,omit=False,reset=False):
    omit=omit or reset
    assert sum((cut,cross,omit))<=1
    dest=DEST/'reset' if reset else DEST/'omit' if omit else DEST/'cross' if cross else DEST/'cut' if cut else DEST
    dest.mkdir(exist_ok=True)
    ref,ctx,labels=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    exe=build(root)
    jobs={}
    for s in range(6):
        net=ctx.network(s)
        ids=[net.skids.index(k) for k in IDS]
        assert ids==[1889,196]
        data=json.loads((OUT/f'{s}.json').read_text())
        for odor in 'AB':
            folder=root/f'{s}{odor}'
            folder.mkdir()
            for suffix in ('','.steer','.hold'):
                name='cast'+suffix
                shutil.copyfile(ix.base.ROOT/f'data/local/research98/seed{s}'/name,folder/name)
            (folder/'mbon.txt').write_text(''.join(f'1 {i}\n' for i in ids))
            orn=st['odor_b']
            lr=[ix.learned._C['a_left'],ix.learned._C['a_right']] if odor=='A' else [
                np.sort(orn[labels[orn]%4==j]) for j in (1,2)]
            channel=ix.base.SimpleNamespace(state=dict(zip(('odor_left','odor_right'),lr)),groups=ctx.groups)
            ix.base.export_channels(folder/'brain.orn',channel,ix.learned._C['steer'],ref['parameters'],s)
            for row in data:
                o,e=row['order'],row['event']
                if cut and (o,e)!=(order,0):
                    continue
                a,_,b=paths(s,o,e)
                assert [ix.base.digest(a),ix.base.digest(b)]==row['hashes'][::2]
                if omit:
                    from mbe_restore import restore,replace,graph_for
                    u=ix.restore(a,net,s)
                    donor_path=graph_for(s,o,'omit')
                    if reset:
                        from gap_trace import OUT as GAP_TRACE
                        donor_path=GAP_TRACE/'reset'/f'{s}-{o}-{e}.olb'
                    donor=ix.restore(donor_path,net,s)
                    w=restore(u.weights,donor.weights,st['kc'],ids)
                    b=folder/f'{o}-{e}-omit.olb'
                    ix.base.export_graph(b,replace(u,weights=w),ctx.background_hz,ctx.background_mv,s)
                    assert (ix.restore(b,net,s).weights!=w).nnz==0
                if cut:
                    a,b=[cut_graph(p,folder,ctx,net,s,ids) for p in (a,b)]
                    assert a!=b
                for k in (-1,1):
                    for r in ((0,) if cut or omit else (0,1)):
                        history=o[::-1] if cross else o
                        tag=f'{s}-{history}-{e}-{odor}-{k}-{r}'
                        with np.load(OUT/'panel'/f'{tag}.npz') as z:
                            key=(folder,a,b,hashlib.sha256(z['concentration'].tobytes()).digest())
                        jobs.setdefault(key,[]).append(tag)
    def run(job):
        (folder,a,b,digest),tags=job
        with np.load(OUT/'panel'/f'{tags[0]}.npz') as z:
            raw=subprocess.check_output([exe,folder,a,b],input=z['concentration'].tobytes())
        x=np.frombuffer(raw,np.int64).reshape(20000,2,19)
        assert x.min()>=0 and x.max()<256
        np.testing.assert_array_equal(x[:-1,:,17:].sum(2),x[1:,:,4])
        for tag in tags:
            if omit:
                with np.load(OUT/'panel'/f'{tag}.npz') as z,np.load(DEST/f'{tag}.npz') as q:
                    np.testing.assert_array_equal(x[:,0,:9],z['events'][:,0])
                    np.testing.assert_array_equal(x[:,0,9:],q['events'][:,0])
                np.savez_compressed(dest/f'{tag}.npz',events=x.astype(np.uint8),ids=PAIRS)
                continue
            if cross:
                np.savez_compressed(dest/f'{tag}.npz',events=x.astype(np.uint8),ids=PAIRS,
                                    concentration_hash=digest.hex(),graphs=[ix.base.digest(p) for p in (a,b)])
                continue
            if cut:
                np.savez_compressed(dest/f'{tag}.npz',events=x.astype(np.uint8),ids=PAIRS)
                continue
            with np.load(OUT/'panel'/f'{tag}.npz') as z:
                np.testing.assert_array_equal(x[:,:,:9],z['events'])
            np.savez_compressed(DEST/f'{tag}.npz',events=x[:,:,9:].astype(np.uint8),ids=PAIRS)
        return len(tags)
    print(len(jobs),flush=True)
    with ThreadPoolExecutor(6) as pool:
        for i,n in enumerate(pool.map(run,jobs.items())):
            if i%12==0: print(i,n,flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        import sys
        main(Path(tmp),'--cut' in sys.argv,'BA' if '--ba' in sys.argv else 'AB','--cross' in sys.argv,'--omit' in sys.argv,'--reset' in sys.argv)
