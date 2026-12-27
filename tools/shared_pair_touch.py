"""Isolate convergence onto the same posterior inhibitory relay in the touch loop."""
from touch_reignition import cases_for_touch,DEST as REF,DT
from check_native_touch import measure
from longitudinal_restart import host,ThreadPoolExecutor,Path,np,json,tempfile,shutil,subprocess

DEST=REF.parent/'shared_pair_touch98'


def transform(text,shared):
    lines=text.splitlines(keepends=True)
    edge='synapse 2 3 1.8e-09 excitatory 0'
    incoming=[v.strip() for v in lines if v.startswith('synapse ') and v.split()[2] in ('3','43')]
    outgoing=[v.strip() for v in lines if v.startswith('synapse 3 ') or v.startswith('synapse 43 ')]
    expected=[f'synapse {i} {j} 4e-09 inhibitory 0' for i in (3,43) for j in range(13 if i==3 else 17,19)]
    if incoming!=[edge] or sorted(outgoing)!=sorted(expected):
        raise ValueError('unexpected relay topology')
    if shared:
        return text.replace(edge,'synapse 2 43 1.8e-09 excitatory 0')
    return ''.join(v for v in lines if v.strip() not in expected[:4])


def build(root):
    native=root/'native'
    native.mkdir()
    for ext in ('cpp','hpp','h','inc'):
        for p in (host.ROOT/'native').glob('*.'+ext):
            shutil.copyfile(p,native/p.name)
    p=native/'mobile_axial.hpp'
    text=p.read_text()
    line='if (std::find(spikes.begin(), spikes.end(), pair_index_) != spikes.end()) pair_gate_ = 1.;'
    assert text.count(line)==1
    p.write_text(text.replace(line,'// No persistent gate in either diagnostic arm.'))
    prev=host.ROOT
    try:
        host.ROOT=root
        return host.build(root,driver='research_reignition')
    finally:
        host.ROOT=prev


def run(exe,root,case,mode):
    source,s,stimulus,_,_=case
    folder=root/f'{s}-{mode}'
    shutil.copytree(source,folder)
    path=folder/'axial'
    path.write_text(transform(path.read_text(),mode=='shared'))
    raw=subprocess.check_output([exe,folder],input=stimulus)
    a=np.frombuffer(raw,DT).reshape(40000)
    x,y=a['trace'],a['events']
    np.testing.assert_array_equal(x[:,39:45],y[:,13:19])
    if mode=='shared':
        assert not y[:,3].any()
    with np.load(REF/f'{s}_original.npz') as z:
        t=np.flatnonzero(z['events'][:,2])
        end=int(t[0])+1 if t.size else 40000
        np.testing.assert_array_equal(x[:end],z['trace'][:end])
        np.testing.assert_array_equal(y[:end],z['events'][:end])
    np.savez_compressed(DEST/f'{s}-{mode}.npz',trace=x,events=y)
    r=measure(x)
    print(s,mode,round(r['backup_um'],2),round(r['resume_um'],2),flush=True)


if __name__=='__main__':
    cases=cases_for_touch()
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=build(root)
        with ThreadPoolExecutor(6) as pool:
            jobs=[pool.submit(run,exe,root,c,m) for m in ('shared','split') for c in cases]
            for j in jobs:
                j.result()
