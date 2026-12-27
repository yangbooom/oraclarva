"""Replay axial circuits and record all segmental spikes without changing the loop."""
from pair_gate_lesion import OUT,DEST,np,json,cut,ix,Path,tempfile,shutil,subprocess,ThreadPoolExecutor
import check_native_research as host


def build(root):
    native=root/'native'
    native.mkdir()
    for ext in ('cpp','hpp','h','inc'):
        for p in (host.ROOT/'native').glob('*.'+ext):
            shutil.copyfile(p,native/p.name)
    p=native/'recast_axial.cpp'
    text=p.read_text()
    start=text.index('#ifdef ORACLARVA_RESTART_OBSERVER')
    end=text.index('    std::cout.write',start)
    p.write_text(text[:start]+'''    unsigned char row[344]{};
    for(auto id:spikes) row[id]=1;
'''+text[end:])
    prev=host.ROOT
    try:
        host.ROOT=root
        return host.build(root,driver='recast_axial')
    finally:
        host.ROOT=prev


def run(exe,root,name):
    seed=int(name.split('-')[0])
    source=ix.base.ROOT/f'data/local/research98/seed{seed}'
    folder=root/name
    folder.mkdir()
    spec=ix.base.verify(source)
    assert spec['seed']==seed
    for key in spec['files']:
        shutil.copyfile(source/key,folder/key)
    links=(folder/'axial').read_text().splitlines()
    assert 'synapse 8 16 1.8e-09 excitatory 570' in links
    assert all(f'synapse {i} {i+1} 1.8e-09 excitatory 590' in links for i in range(25,30))
    events=[]
    for base in (DEST,OUT):
        if base==OUT:
            bridge=folder/'axial.bridge'
            bridge.write_text(cut(bridge.read_text()))
        with np.load(base/name) as z:
            x=z['trace']
        raw=subprocess.check_output([exe,folder],input=x.tobytes())
        y=np.frombuffer(raw,np.uint8).reshape(20000,344)
        np.testing.assert_array_equal(y[:,13:19],x[:,39:45])
        if base==DEST:
            with np.load(DEST/('axial-'+name)) as z:
                np.testing.assert_array_equal(y[:,[18,9,17,43,3,23,10]],z['events'])
        events.append(y)
    ticks=np.flatnonzero(events[0][:,3])
    end=int(ticks[0])+1 if ticks.size else 20000
    np.testing.assert_array_equal(events[0][:end],events[1][:end])
    np.savez_compressed(OUT/('events-'+name),original=events[0],lesion=events[1])
    print(name,flush=True)


if __name__=='__main__':
    rows=json.loads((OUT/'report.json').read_text())
    assert len(rows)==6
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=build(root)
        with ThreadPoolExecutor(6) as pool:
            jobs=[pool.submit(run,exe,root,r['name']) for r in rows]
            for job in jobs:
                job.result()
