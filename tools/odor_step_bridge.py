"""Measure transmission under crossed PDM and bilateral histories."""
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from odor_step_pair import DEST,base


def cross(exe,path,x):
    targets=[line.split()[2:] for line in path.read_text().splitlines()[6:8]]
    assert all(len(t)==25 for t in targets) and not set(targets[0])&set(targets[1])
    inputs=np.stack([np.column_stack((x[i,:,:2],x[j,:,4])) for i in (0,1) for j in (0,1)])
    out=subprocess.check_output([exe,path,targets[0][0],targets[1][0]],input=inputs.tobytes())
    y=np.frombuffer(out,np.float64).reshape(2,2,3000,8)
    for k in (0,1):
        np.testing.assert_array_equal(y[k,k,:,4:6],x[k,:,5:7])
    return [[int(np.any(np.diff(y[:,:,:,i:i+2],axis=axis)!=0)) for i in (0,2,4,6)] for axis in (0,1)]


if __name__=='__main__':
    native=base.ROOT/'native'
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'cross'
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-Wall','-Wextra','-Werror',
                        *(native/f'{k}.cpp' for k in ('lif_core','mobile_cast','odor_step_bridge')),
                        '-o',exe],check=True)
        result={}
        for s in range(6):
            path=base.ROOT/f'data/local/research98/seed{s}/cast'
            for slot in (1,2):
                for g in ('A+','B+'):
                    tag=f'{s}-{slot}-{g}'
                    with np.load(DEST/f'{tag}.npz') as z:
                        result[tag]=[cross(exe,path,x) for x in z['trace']]
        print(np.sum(list(result.values()),axis=0))
        (DEST/'bridge.json').write_text(json.dumps(result,indent=2))
