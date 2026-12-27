"""Host-only test of the instantaneous source-state transfer, separate from delayed synapses."""
from unittest.mock import patch
from hold_regions import (OUT,DEST,unique,ix,graph_for,prepare,build,run,cut,os,
                          Path,tempfile,ThreadPoolExecutor,shutil,np,json)
from score_hold_regions import sample,head_sweeps,outcome

TARGET=DEST/'origin'
COPY='if (origin_[src] != absent) origin_[src+2] = origin_[src];'


def disable(code):
    if code.count(COPY)!=1:
        raise ValueError('unexpected source transfer')
    return code.replace(COPY,'(void)src;')


def compile_control(root):
    native=root/'native'
    native.mkdir()
    for src in (ix.base.ROOT/'native').iterdir():
        if src.suffix in ('.cpp','.hpp','.h'):
            shutil.copyfile(src,native/src.name)
    cast=native/'mobile_cast.cpp'
    cast.write_text(disable(cast.read_text()))
    with patch.object(ix.base,'ROOT',root),patch.dict(ix.base.build.__globals__,ROOT=root):
        return build(root)


def trial(exe,work,key,i):
    tag='-'.join(map(str,key))
    s,o,a,k=key
    folder=work.parent/f'{tag}_{i}'
    shutil.copytree(work,folder)
    shutil.copyfile(graph_for(s,o,a),folder/'brain.olb')
    if i:
        hold=folder/'cast.hold'
        hold.write_text(cut(hold.read_text()))
    with np.load(OUT/f'{tag}_{i}0.npz') as z:
        ref=z['trace']
    x=run(exe,folder,ref[:,53:].copy())
    np.testing.assert_array_equal(x[:,46:],ref[:,46:])
    n=np.flatnonzero(ref[:,45])[0]+1
    np.testing.assert_array_equal(x[:n],ref[:n])
    with np.load(OUT/f'{tag}_00.npz') as z:
        t=int(head_sweeps(sample(z['trace']))[1][0])
    diff=np.flatnonzero((x!=ref).any(1))
    np.savez_compressed(TARGET/f'{tag}_{i}.npz',trace=x)
    result=dict(on=outcome(ref,t),off=outcome(x,t),first=int(diff[0]) if diff.size else None)
    print(tag,i,result['first'],result['off']['bend'],flush=True)
    return result


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    TARGET.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        root=Path(tmp)
        exe=compile_control(root)
        for s in (2,3):
            work=root/str(s)
            work.mkdir()
            assert len(list(prepare(work,s)))==8
        jobs={'-'.join(map(str,k)):[pool.submit(trial,exe,root/str(k[0]),k,i) for i in (0,1)]
              for k in unique()}
        result={}
        for tag,pair in jobs.items():
            a,b=[j.result() for j in pair]
            ratio=(a['off']['bend']-b['off']['bend'])/(a['on']['bend']-b['on']['bend'])
            result[tag]=dict(intact=a,cut=b,ratio=ratio)
        (TARGET/'report.json').write_text(json.dumps(result,indent=2))
