"""Remove only ORN inhibition, preserving scheduled background and positive inputs."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import shutil
import tempfile
import subprocess
import numpy as np
import check_native_research as host
from recast_lesion import DEST,FIRST,GRAPHS,base,read,prepare,first,classify
from score_recast_lesion import contrast

OUT=DEST/'no_thin'


def build(root):
    native=root/'native'
    native.mkdir()
    for pattern in ('*.cpp','*.hpp','*.inc','*.h'):
        for path in (host.ROOT/'native').glob(pattern):
            shutil.copyfile(path,native/path.name)
    file=native/'mobile_brain.cpp'
    src=file.read_text()
    marker='brain_.retention_[i] = factor;'
    if src.count(marker)!=1:
        raise ValueError('unexpected input mechanism')
    file.write_text(src.replace(marker,'brain_.retention_[i] = 1.;'))
    previous=host.ROOT
    try:
        host.ROOT=root
        return host.build(root,counter=True,thin=True,driver='odor_onset')
    finally:
        host.ROOT=previous


def run(exe,root,r):
    s,l,g,k=r['tag']
    tag=f'{s}-{l}-{g}'
    graph=GRAPHS/f'{tag}.olb'
    assert base.digest(graph)==r['graph']
    ref=read(r['tag'])
    start=r['original']['cast_tick']
    with np.load(FIRST.parent/f'hjk_precast98/{tag}.npz') as z:
        sensory=z['sensory']
        assert len(sensory)==(start+1 if start is not None else 20000)
        np.testing.assert_array_equal(sensory[:,:,[4,7]],1.)
    if start is None:
        assert s==5
        return
    stem=f'{tag}-{k}'
    folder=root/stem
    shutil.copytree(root/f'seed{s}',folder)
    shutil.copyfile(graph,folder/'brain.olb')
    path=OUT/f'{stem}.npz'
    if not path.exists():
        raw=subprocess.check_output([exe,folder,str(k*base.d.GRADIENT),'0'])
        x=np.frombuffer(raw,np.float64).reshape(20000,53)
        assert np.isfinite(x).all()
        np.testing.assert_array_equal(x[:start+1],ref[:start+1])
        np.testing.assert_array_equal(x[:,45],x[:,51:].any(1))
        with tempfile.NamedTemporaryFile(dir=OUT,delete=False) as tmp:
            np.savez_compressed(tmp,trace=x,graph=r['graph'])
        Path(tmp.name).replace(path)
    print(stem,flush=True)


def report(rows):
    result=[]
    values=[{},{}]
    for r in rows:
        tag=tuple(r['tag'])
        s,l,g,k=tag
        x=read(tag)
        start=r['original']['cast_tick']
        if start is None:
            y=x
        else:
            with np.load(OUT/('-'.join(map(str,tag))+'.npz')) as z:
                assert str(z['graph'])==r['graph']
                y=z['trace']
            np.testing.assert_array_equal(x[:start+1],y[:start+1])
        a,b=(classify(t[:,:46],k) for t in (x,y))
        assert a==r['original']
        for v,h in zip(values,[a,b]):
            v[tag]=h['y_um']
        def next_cast(t):
            ids=np.flatnonzero(t[:,45])
            return int(ids[1]) if len(ids)>1 else None
        result.append(dict(tag=tag,original=a,cut=b,ran=start is not None,
                           xyz=first((x[:,:39]!=y[:,:39]).any(1)),
                           next_original=next_cast(x),next_cut=next_cast(y)))
    scores=[contrast(v).tolist() for v in values]
    expected=json.loads((FIRST.parent/'indexed_second98/report.json').read_text())['B']['values']
    np.testing.assert_allclose(scores[0],expected,atol=1e-10,rtol=0)
    (OUT/'report.json').write_text(json.dumps(dict(rows=result,B=scores),indent=2))
    print(scores)
    from collections import Counter
    print(Counter((r['original']['first5'],r['original']['center'],r['cut']['center']) for r in result))


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    rows=json.loads((DEST/'panel.json').read_text())
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        prepare(root)
        exe=build(root)
        with ThreadPoolExecutor(5) as pool:
            list(pool.map(lambda r:run(exe,root,r),rows))
    report(rows)
