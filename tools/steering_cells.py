"""Compare individual Step 98 dVNC outputs with archived aggregate events."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import subprocess
import tempfile
import numpy as np
from pdm_routes import DEST,ROOT,verify,build
from audit_steering_targets import BrainContext,baseline,steering_groups


def inputs():
    ref=baseline()
    p=ref['parameters']
    ctx=BrainContext.load(ref['fit'],p['bg_hz'],p['bg_mv'],{'PDM-DN':p['pdm_input_gain']})
    groups=steering_groups(ctx)
    pools=json.loads((DEST/'steering_targets.json').read_text())['pools']
    indices=np.concatenate([groups['left'],groups['right']])
    ids=[ctx.state['base'].skids[i] for i in indices]
    if ids!=pools['left']+pools['right'] or len(pools['left'])!=46:
        raise ValueError('wrong steering population')
    return ids,' '.join(map(str,indices)).encode()


def verify_counts(x,reference):
    if x.shape!=(40000,97) or x.min()<0 or x.max()>255:
        raise ValueError('invalid counts')
    np.testing.assert_array_equal(x[:,:5],reference[:,46:51])
    cells=x[:,5:].reshape(-1,2,46)
    np.testing.assert_array_equal(cells.sum(2),x[:,:2])
    return cells.reshape(-1,92).astype(np.uint8)


def run(exe,ids,raw,s):
    folder=ROOT/f'data/local/research98/seed{s}'
    if verify(folder)['seed']!=s:
        raise ValueError('wrong seed')
    output=subprocess.check_output([exe,folder],input=raw)
    x=np.frombuffer(output,np.int64).reshape(40000,97)
    with np.load(DEST/f'{s}_11.npz') as z:
        counts=verify_counts(x,z['x'])
    np.savez_compressed(DEST/f'cells_{s}.npz',ids=ids,counts=counts)
    print(s,'verified',flush=True)


if __name__=='__main__':
    ids,raw=inputs()
    with tempfile.TemporaryDirectory() as tmp:
        exe=build(Path(tmp),driver='steering_cells')
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda s:run(exe,ids,raw,s),range(6)))
