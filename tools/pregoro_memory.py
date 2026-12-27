"""Separate odor-evoked from h/j/k-dependent dVNC drive on the original paths."""
import json
from pathlib import Path
import os
import subprocess
import tempfile
import numpy as np
from hjk_movement import prepare
from pregoro_loop import OUT,DEST,FIRST,base


def main():
    data=json.loads((DEST/'cells.json').read_text())
    pair=[data['skids'].index(k) for k in ('3620633','3946166')]
    native=base.ROOT/'native'
    changes={}
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        exe=root/'cells'
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
                        '-DORACLARVA_PROBE_THIN',*(native/f'{k}.cpp' for k in
                        ('lif_core','mobile_brain','mobile_plasticity','recast_cells')),'-o',exe],check=True)
        for s in range(5):
            folder=root/str(s)
            folder.mkdir()
            graphs={(l,g):p for _,l,g,_,_,p in prepare(folder,s)}
            for r in data['rows']:
                seed,l,g,k=r['tag']
                if seed!=s:
                    continue
                graph=graphs[l,g]
                tag=f'{s}-{l}-{g}'
                stop=r['tick']+1001
                values=[]
                for label,sign in [('high',-k),('uniform',0)]:
                    with np.load(DEST/f'cells-{tag}-{label}.npz') as z:
                        ids=z['ids'].astype('<u4')
                        orig=z['counts']
                    with np.load(FIRST.parent/f'hjk_replay98/{tag}-{sign}.npz') as z:
                        c=z['concentration'][:stop]
                        ref=z['restored'][:stop,:5]
                        np.testing.assert_array_equal(orig.sum(1),z['original'][:stop,3])
                    raw=subprocess.check_output([exe,graph,folder/'brain.orn',str(stop)],input=ids.tobytes()+c.tobytes())
                    x=np.frombuffer(raw,np.int64).reshape(stop,34)
                    np.testing.assert_array_equal(x[:,:5],ref)
                    np.testing.assert_array_equal(x[:,5:].sum(1),ref[:,3])
                    values.append((orig[-1000:]-x[-1000:,5:]).sum(0))
                changes[s,l,g]=values[0]-values[1]
            print(s,flush=True)
    contrast=np.array([[(changes[s,l,'B+']-changes[s,3-l,'A+']).tolist() for l in (1,2)] for s in range(5)])
    d=contrast.mean(1)
    all_cells=d.sum(1)
    two=d[:,pair].sum(1)
    print('all',all_cells,'pair',two,'other',all_cells-two)
    (OUT/'memory.json').write_text(json.dumps(dict(ids=data['skids'],contrast=contrast.tolist(),
            changes={'-'.join(map(str,k)):v.tolist() for k,v in changes.items()}),indent=2))


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    main()
