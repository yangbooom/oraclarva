"""Isolated PDM crossover at fixed left/right touch inputs."""
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from touch_gate import DEST, original
from touch_sham import ROOT


def variants(timing):
    x=timing[:,:,[0,1,4]]
    if x.shape!=(2,40000,3) or not np.array_equal(x,x.astype(np.uint8)):
        raise ValueError('invalid delivered counts')
    np.testing.assert_array_equal(x[0,:12000],x[1,:12000])
    cut=x.copy()
    cut[:,12000:,2]=0
    swap=x.copy()
    swap[:,:,2]=x[::-1,:,2]
    return np.stack([x,cut,swap]).astype(np.uint8)


def compare(exe,s):
    modes=['full','sham']
    with np.load(DEST/f'{s}_full.npz') as a,np.load(DEST/f'{s}_sham.npz') as b:
        timing=np.stack([a['timing'],b['timing']])
    data=variants(timing)
    raw=subprocess.check_output([exe,ROOT/f'data/local/research98/seed{s}/cast'],input=data.tobytes())
    normal,cut,swap=np.frombuffer(raw,np.uint8).reshape(3,2,40000,2)
    np.testing.assert_array_equal(cut,timing[:,:,5:])
    for i,m in enumerate(modes):
        np.testing.assert_array_equal(normal[i].any(1),original(s,m)[:,45])
    t=slice(12000,22000)
    changed=not np.array_equal(normal[0,t],normal[1,t])
    follows=np.array_equal(normal[::-1,t],swap[:,t])
    return dict(seed=s,changed=changed,follows=follows,normal=normal[:,t].sum((1,2)).tolist(),
                mismatch=int((normal[::-1,t]!=swap[:,t]).sum()))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        exe=Path(tmp)/'replay'
        subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off',
                        *(ROOT/f'native/{k}.cpp' for k in ('lif_core','mobile_cast','touch_cast_replay')),
                        '-o',exe],check=True)
        rows=[compare(exe,s) for s in range(6)]
    print(rows)
    (DEST/'swap.json').write_text(json.dumps(dict(rows=rows,support=sum(r['changed'] and r['follows'] for r in rows)>=5),indent=2))
