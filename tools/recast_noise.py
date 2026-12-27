"""Cross training noise streams after the native first cast in fixed histories."""
import tempfile
import subprocess
import shutil
from pathlib import Path
import json
import numpy as np
from recast_lesion import DEST,FIRST,base


def build(tmp):
    native=base.ROOT/'native'
    src=(native/'mobile_cast.hpp').read_text()
    marker='  double gate() const'
    assert src.count(marker)==1
    src=src.replace(marker,'''  void CopyStateKeepNoise(const MobileCast& original) {
    const auto state=state_, inc=increment_;
    *this=original;
    state_=state;
    increment_=inc;
  }
'''+marker)
    (tmp/'mobile_cast.hpp').write_text(src)
    for name in ('mobile_cast.cpp','recast_noise.cpp'):
        shutil.copyfile(native/name,tmp/name)
    exe=tmp/'noise'
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-Wall','-Wextra','-Werror',
                    '-I',native,tmp/'recast_noise.cpp',tmp/'mobile_cast.cpp',native/'lif_core.cpp','-o',exe],check=True)
    return exe


def order(a,b):
    x,y=np.array(a),np.array(b)
    return np.sign(np.where(y<0,20000,y)-np.where(x<0,20000,x)).tolist()


def main():
    paths=[base.ROOT/f'data/local/research98/seed{i}/cast' for i in range(6)]
    for i,p in enumerate(paths):
        assert base.verify(p.parent)['seed']==i
        assert p.read_text().splitlines()[3:]==paths[0].read_text().splitlines()[3:]
        for suffix in ('.steer','.hold'):
            assert p.with_suffix(suffix).read_bytes()==paths[0].with_suffix(suffix).read_bytes()
    panel=json.loads((FIRST.parent/'hjk_movement98/after_sweep.json').read_text())
    assert len(panel)==20
    results=[]
    with tempfile.TemporaryDirectory() as tmp:
        exe=build(Path(tmp))
        for r in panel:
            s,l,g,side=(r[k] for k in ('seed','slot','group','side'))
            row=dict(seed=s,slot=l,group=g)
            for label,k in [('high',side),('low',-side),('uniform',0)]:
                with np.load(FIRST.parent/f'hjk_replay98/{s}-{l}-{g}-{k}.npz') as z:
                    x=z['original']
                casts=np.flatnonzero(x[:,5:].any(1))
                t=int(casts[0])
                if label=='high':
                    ref=x[:t+1]
                np.testing.assert_array_equal(x[:t+1],ref)
                raw=subprocess.check_output([exe,str(s),*paths],input=x.astype(np.int64).tobytes())
                events=np.fromstring(raw,sep=' ',dtype=int).reshape(6,2)
                assert events[s,0]==(casts[1] if len(casts)>1 else -1)
                row[label]=dict(tick=events[:,0].tolist(),sides=events[:,1].tolist())
            for label in ('high','uniform'):
                row['low_before_'+label]=order(row['low']['tick'],row[label]['tick'])
            results.append(row)
    (DEST/'noise.json').write_text(json.dumps(results,indent=2))
    for key in ('low_before_high','low_before_uniform'):
        a=np.array([r[key] for r in results])
        print(key,np.unique(a,return_counts=True),np.sum((a==1).all(1)),a.reshape(5,4,6).sum((1,2)))


if __name__=='__main__':
    main()
