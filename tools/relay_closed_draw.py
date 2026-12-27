"""Repeat intact B recall with the first prespecified alternate ORN draw key."""
from relay_onset import ix,prepare,DEST,np,json,Path,tempfile,os,subprocess,ThreadPoolExecutor
from check_relay_movement import contrast
from indexed_kinematics import components
import check_native_research as native
import shutil

OUT=DEST.parent/'relay_closed_draw98'


def build(root):
    local=root/'native'
    local.mkdir()
    for pattern in ('*.cpp','*.hpp','*.h','*.inc'):
        for f in (native.ROOT/'native').glob(pattern):
            shutil.copyfile(f,local/f.name)
    p=local/'mobile_brain.cpp'
    src=p.read_text()
    for old,new in [('ProbeDraw(seed_,tick_', 'ProbeDraw(seed_+16u,tick_'),
                    ('ProbeDraw(seed_^0x80000000u','ProbeDraw((seed_+16u)^0x80000000u')]:
        assert src.count(old)==1
        src=src.replace(old,new)
    p.write_text(src)
    old=native.ROOT
    try:
        native.ROOT=root
        return native.build(root,counter=True,thin=True)
    finally:
        native.ROOT=old


def run(exe,folder,s,jobs):
    rows=[]
    for root,l,g,_,trial,_ in jobs:
        sign=trial['sign']
        graph=ix.GRAPHS/f'{s}-{l}-{g}.olb'
        assert ix.base.digest(graph)==trial['graph']
        shutil.copyfile(graph,folder/'brain.olb')
        raw=subprocess.check_output([exe,folder,'20000',str(sign*ix.base.d.GRADIENT)])
        x=np.frombuffer(raw,np.float64).reshape(20000,46)
        tag=f'{s}-{l}-{g}-{sign}'
        with np.load(root/'intact/paired'/f'seed{s}'/f'{g}B_{sign}.npz') as z:
            orig=components(z['trace'])
        assert orig['center']==trial['displacement_y_um']
        rows.append(dict(seed=s,slot=l,group=g,sign=sign,graph=trial['graph'],original=orig,alternate=components(x)))
        np.savez_compressed(OUT/f'{tag}.npz',trace=x)
    assert len(rows)==8
    (OUT/f'{s}.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    assert os.environ.get('PYTHONHASHSEED')=='0'
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=build(root)
        with ThreadPoolExecutor(6) as pool:
            tasks=[]
            for s in range(6):
                folder=root/str(s)
                folder.mkdir()
                tasks.append(pool.submit(run,exe,folder,s,list(prepare(folder,s))))
            for job in tasks:
                job.result()
    rows=[r for s in range(6) for r in json.loads((OUT/f'{s}.json').read_text())]
    for arm in ('original','alternate'):
        c=contrast({(r['seed'],r['slot'],r['group'],r['sign']):r[arm]['center'] for r in rows})
        print(arm,c,c.mean(0))
