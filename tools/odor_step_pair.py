"""Replay weak and saturated equal-mean lateral steps on frozen B graphs."""
import json
import os
from pathlib import Path
import subprocess
import tempfile
import struct
import numpy as np
from observe_bilateral import prepare
from indexed_signal import FIRST,SECOND,GRAPHS,base
from hjk_mirror_prefix import first

DEST=FIRST.parent/'odor_step_pair98'


def main():
    DEST.mkdir(exist_ok=True)
    native=base.ROOT/'native'
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        prepare(root)
        exe=root/'step'
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
                        '-DORACLARVA_PROBE_THIN',*(native/f'{k}.cpp' for k in
                        ('lif_core','mobile_brain','mobile_plasticity','mobile_cast','odor_step_pair')),
                        '-o',exe],check=True)
        for s in range(6):
            folder=root/f'seed{s}'
            channels=folder/'brain.orn'
            assert struct.unpack_from('<3d',channels.read_bytes(),12)==(48000.,1.,1.)
            for slot,source in enumerate((FIRST,SECOND),1):
                meta=json.loads((source/f'intact/paired/{s}.json').read_text())
                for g in ('A+','B+'):
                    tag=f'{s}-{slot}-{g}'
                    graph=GRAPHS/f'{tag}.olb'
                    assert {(r['graph'],r['channels']) for r in meta['trials'] if r['group']==g and r['odor']=='B'}=={(base.digest(graph),base.digest(channels))}
                    raw=subprocess.check_output([exe,folder,graph])
                    x=np.frombuffer(raw,np.int64).reshape(2,2,3000,7)
                    with np.load(FIRST.parent/f'hjk_replay98/{tag}-0.npz') as z:
                        np.testing.assert_array_equal(x[:,:,:1000],np.broadcast_to(z['original'][:1000],(2,2,1000,7)))
                    np.savez_compressed(DEST/f'{tag}.npz',trace=x)
            print(s,flush=True)


def report():
    for mode in (0,1):
        data=[]
        for s in range(6):
            for slot in (1,2):
                for g in ('A+','B+'):
                    with np.load(DEST/f'{s}-{slot}-{g}.npz') as z:
                        a,b=z['trace'][mode,:,1000:]
                    diff=a!=b
                    steer=(b[:,1]-b[:,0]).sum()-(a[:,1]-a[:,0]).sum()
                    data.append([first(diff[:,:5].any(1)),first(diff[:,5:].any(1)),int(steer),float((a[:,4]+b[:,4]).sum()/2)])
        x=np.array(data,float).reshape(6,2,2,4)
        print(mode,np.isfinite(x).sum((0,1,2)),np.nanmedian(x[:,:,:,0]),x[:,:,:,2].mean((1,2)),np.diff(x[:,:,:,3].mean(1),axis=1).ravel())
        (DEST/f'panel{mode}.json').write_text(json.dumps(data))


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    main()
    report()
