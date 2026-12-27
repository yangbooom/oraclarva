"""Step 98 host-only two-segment propagation using the existing Python LIF circuit."""
from unittest.mock import patch
from event150 import (SOURCE,graph_for,ix,json,np,os,subprocess,tempfile,Path,
                      ThreadPoolExecutor,shutil,prepare,extract,events)
from export_mobile_cast import nav,baseline,write_graph

DEST=SOURCE.parent/'shift_two98'


def native_sources(root):
    native=root/'native'
    native.mkdir()
    for p in (ix.base.ROOT/'native').iterdir():
        if p.suffix in ('.hpp','.cpp','.h'):
            shutil.copyfile(p,native/p.name)
    p=native/'mobile_cast.cpp'
    text=p.read_text()
    for old,new in [('hold.neuron_count == 45','hold.neuron_count == 43'),
                    ('origin_[src+2] = origin_[src]','origin_[src+4] = origin_[src]')]:
        assert text.count(old)==1
        text=text.replace(old,new)
    p.write_text(text)
    return native


def build(root):
    native_sources(root)
    with patch.dict(ix.base.build.__globals__,ROOT=root):
        return ix.base.build(root,counter=True,thin=True)


def fixture(root):
    circuits=[]
    for shift in (1,2):
        model,_=nav.make_larva(dict(baseline()['parameters'],seed=0,turn_hold_shift=shift))
        h=model.turn_hold
        assert h.shift==shift and h.network.neuron_count==47-2*shift
        write_graph(root/f'hold{shift}',h.network)
        circuits.append(h)
    a,b=circuits
    assert a.sources==b.sources and a.labels[:29]==b.labels[:29]
    assert a.labels[31:]==b.labels[29:]
    assert (root/'hold1').read_bytes()==(ix.base.ROOT/'data/local/research98/seed0/cast.hold').read_bytes()
    return root/'hold2'


def run(exe,root,s,field,hold):
    src=ix.base.ROOT/f'data/local/research98/seed{s}'
    assert ix.base.verify(src)['seed']==s
    folder=root/str(s)
    if field:
        folder.mkdir()
        assert len(list(prepare(folder,s)))==8
    else:
        shutil.copytree(src,folder)
    shutil.copyfile(hold,folder/'cast.hold')
    def record(tag,k):
        path=DEST/f'{tag}.npz'
        meta={key:ix.base.digest(folder/file) for key,file in [('hold','cast.hold'),('muscles','muscles.map'),
              ('graph','brain.olb'),('channels','brain.orn')]}
        if path.exists():
            with np.load(path) as z:
                assert z['gy']==k*5000 and all(z[n].item()==v for n,v in meta.items())
                return z['trace']
        n=20000 if k else 120000
        raw=subprocess.check_output([exe,folder,str(n),str(k*5000)])
        x=np.frombuffer(raw,np.float64).reshape(n,46)
        assert np.isfinite(x).all() and np.isin(x[:,39:],[0,1]).all()
        tmp=path.with_suffix('.partial.npz')
        np.savez_compressed(tmp,trace=x,gy=k*5000,**meta)
        tmp.replace(path)
        print(tag,flush=True)
        return x
    if not field:
        nodes,casts,waves=extract(record(str(s),0))
        with np.load(DEST.parent/f'crawl_v98/seed{s}.npz') as ref:
            np.testing.assert_array_equal(casts,ref['casts'])
            return events(ref['nodes_um'],casts,[ref[f'spikes_A{i}'] for i in range(5,0,-1)],nodes,waves)
    for arm in ('B+','omit'):
        shutil.copyfile(graph_for(s,'AB',arm),folder/'brain.olb')
        for k in (-1,1):
            tag=f'{s}-AB-{arm}-{k}'
            x=record(tag,k)
            with np.load(SOURCE/f'{tag}.npz') as z:
                ref=z['trace']
            t=np.flatnonzero(ref[:,45])
            stop=int(t[0])+1 if t.size else len(ref)
            np.testing.assert_array_equal(ref[:stop],x[:stop])


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        root=Path(tmp)
        hold=fixture(root)
        exe=build(root)
        for field in (False,True):
            work=root/str(field)
            work.mkdir()
            jobs=[pool.submit(run,exe,work,s,field,hold) for s in range(6)]
            rows=[j.result() for j in jobs]
            if not field:
                (DEST/'turns.json').write_text(json.dumps(rows,indent=2))
