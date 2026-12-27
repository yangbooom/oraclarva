"""Trace observed individual outputs behind the modeled A6 aggregate."""
import os
import json
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from recast_lesion import DEST,FIRST,GRAPHS,base,prepare
from uniform_events import context
from local_replay import SOURCE


def run():
    ctx=context()
    ids=np.asarray(ctx.groups['dVNC_to_A8_A9'],dtype='<u4')
    assert ids.shape==(29,) and len(set(ids))==29
    skids=[ctx.state['base'].skids[i] for i in ids]
    cells={n['skid']:n for n in json.loads(SOURCE.read_text())['neurons']}
    native=base.ROOT/'native'
    rows=json.loads((DEST/'axial.json').read_text())
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        prepare(root)
        exe=root/'cells'
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
                        '-DORACLARVA_PROBE_THIN',*(native/f'{k}.cpp' for k in
                        ('lif_core','mobile_brain','mobile_plasticity','recast_cells')),'-o',exe],check=True)
        for r in rows:
            s,l,g,k=r['tag']
            tag=f'{s}-{l}-{g}'
            stop=r['tick']+1001
            for arm,sign in [('high',-k),('uniform',0)]:
                with np.load(FIRST.parent/f'hjk_replay98/{tag}-{sign}.npz') as z:
                    c=z['concentration'][:stop]
                    ref=z['original'][:stop,:5]
                raw=subprocess.check_output([exe,GRAPHS/f'{tag}.olb',root/f'seed{s}/brain.orn',str(stop)],
                    input=ids.tobytes()+c.tobytes())
                y=np.frombuffer(raw,np.int64).reshape(stop,34)
                np.testing.assert_array_equal(y[:,:5],ref)
                np.testing.assert_array_equal(y[:,5:].sum(1),ref[:,3])
                r[arm]['individual']=y[-1000:,5:].sum(0).tolist()
                np.savez_compressed(DEST/f'cells-{tag}-{arm}.npz',counts=y[:,5:],ids=ids)
            print(tag,flush=True)
    delta=np.array([np.subtract(r['high']['individual'],r['uniform']['individual']) for r in rows])
    total=delta.sum(0)
    print(total.sum(),[(skids[i],cells[skids[i]]['name'],int(total[i])) for i in np.argsort(-total)[:6]])
    (DEST/'cells.json').write_text(json.dumps(dict(skids=skids,rows=rows,delta=total.tolist()),indent=2))


if __name__=='__main__':
    assert os.environ['PYTHONHASHSEED']=='0'
    run()
