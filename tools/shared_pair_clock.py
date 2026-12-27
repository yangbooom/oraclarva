"""Keep the MDN-coupled gate timing while testing shared posterior inhibition."""
from shared_pair_touch import (DEST as PREV,REF,DT,transform,measure,cases_for_touch,host,
    Path,ThreadPoolExecutor,np,tempfile,subprocess,shutil)
from score_shared_pair_touch import main as score

DEST=PREV.parent/'shared_pair_clock98'


def clock(text,axial):
    links=[r.split() for r in axial.splitlines() if r.startswith('synapse ') and r.split()[2] in ('3','25')]
    if sorted(links)!=sorted([['synapse','2',str(i),'1.8e-09','excitatory','0'] for i in (3,25)]):
        raise ValueError('not equivalent input')
    lines=text.splitlines(keepends=True)
    if lines[4].split()!=['3','2.0','4e-09']:
        raise ValueError('unexpected gate')
    lines[4]='25 2.0 4e-09\n'
    return ''.join(lines)


def run(exe,root,case,mode):
    source,s,stimulus,_,_=case
    folder=root/f'{s}-{mode}'
    shutil.copytree(source,folder)
    path=folder/'axial'
    bridge=folder/'axial.bridge'
    bridge.write_text(clock(bridge.read_text(),path.read_text()))
    path.write_text(transform(path.read_text(),mode=='shared'))
    raw=subprocess.check_output([exe,folder],input=stimulus)
    a=np.frombuffer(raw,DT).reshape(40000)
    x,y=a['trace'],a['events']
    np.testing.assert_array_equal(x[:,39:45],y[:,13:19])
    with np.load(REF/f'{s}_original.npz') as z:
        np.testing.assert_array_equal(z['events'][:,3],z['events'][:,25])
    if mode=='split':
        np.testing.assert_array_equal(y[:,3],y[:,25])
    with np.load(PREV/f'{s}-{mode}.npz') as z:
        hits=np.flatnonzero(z['events'][:,25])
        end=int(hits[0])+1 if hits.size else 40000
        np.testing.assert_array_equal(x[:end],z['trace'][:end])
        np.testing.assert_array_equal(y[:end],z['events'][:end])
    np.savez_compressed(DEST/f'{s}-{mode}.npz',trace=x,events=y)
    print(s,mode,flush=True)


if __name__=='__main__':
    cases=cases_for_touch()
    DEST.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=host.build(root,driver='research_reignition')
        with ThreadPoolExecutor(6) as pool:
            jobs=[pool.submit(run,exe,root,c,m) for m in ('shared','split') for c in cases]
            for j in jobs:
                j.result()
    score(DEST)
