"""Separate measured descending histories at the two PDM branch points."""
import os
from itertools import product
from t1_single import OUT,ix,shutil,Path,np,tempfile,subprocess,ThreadPoolExecutor,json


def build(root):
    native=ix.base.ROOT/'native'
    text=(native/'research_loop.hpp').read_text()
    for a,b in [('auto counts = brain_.Advance(sample(true), sample(false), input.brain);',
                 '(void)sample; auto counts = ::delivered;'),
                ('const auto sez_input = counts[4];','const auto sez_input = ::axial_pdm;')]:
        assert text.count(a)==1
        text=text.replace(a,b)
    (root/'branches.hpp').write_text(text.replace('#include "',f'#include "{native}/'))
    shutil.copyfile(native/'t1_branches.cpp',root/'driver.cpp')
    return ix.base.build(root,driver=os.path.relpath(root/'driver',native),counter=True,thin=True)


def pack(dn,r,c,a):
    if dn.shape!=(2,20000,5) or not np.isfinite(dn).all() or (dn<0).any() or not np.array_equal(dn,dn.astype(np.int64)):
        raise ValueError('invalid delayed events')
    return np.column_stack([dn[r,:,:4],dn[c,:,4],dn[a,:,4]]).astype(np.int64)


def run(exe,folder,ref,key):
    u=pack(ref[:,:,46:51],*key)
    raw=subprocess.check_output([exe,folder],input=u.tobytes())
    x=np.frombuffer(raw,np.float64).reshape(20000,53)
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(x[:,46:51],u[:,:5])
    np.testing.assert_array_equal(x[:,51:],ref[key[1],:,51:53])
    if len(set(key))==1:
        np.testing.assert_array_equal(x,ref[key[0],:,:53])
    np.savez_compressed(OUT/('branch%d%d%d.npz'%key),trace=x,axial=u[:,5])
    print(key,flush=True)
    return x[-1,1:39:3].mean()*1e6


def score(y):
    if y.shape!=(2,2,2) or not np.isfinite(y).all():
        raise ValueError('incomplete panel')
    total=y[1,1,1]-y[0,0,0]
    out=dict(endpoint=y.tolist(),total=float(total))
    for i,k in enumerate(('other','cast','axial','both')):
        d=np.diff(y,axis=i).ravel() if i<3 else y[:,1,1]-y[:,0,0]
        out[k]=dict(delta=d.tolist(),supported=bool((d>max(0,total/2)).all()))
    return out


def main():
    ref=np.load(OUT/'history.npy')[0]
    folder=ix.base.ROOT/'data/local/research98/seed2'
    assert ix.base.verify(folder)['seed']==2
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        exe=build(Path(tmp))
        jobs={k:pool.submit(run,exe,folder,ref,k) for k in product(range(2),repeat=3)}
        y=np.empty((2,2,2))
        for k,j in jobs.items():
            y[k]=j.result()
    result=score(y)
    print(result)
    (OUT/'branches.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
