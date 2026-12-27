"""Recover sub-ms brain events and validate the delayed aggregate histories."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from steering_cells import ROOT,DEST,build,verify,baseline,BrainContext,steering_groups


def context():
    ref=baseline()
    p=ref['parameters']
    return BrainContext.load(ref['fit'],p['bg_hz'],p['bg_mv'],{'PDM-DN':p['pdm_input_gain']})


def run(exe,ctx,s):
    folder=ROOT/f'data/local/research98/seed{s}'
    if verify(folder)['seed']!=s:
        raise ValueError('wrong bundle')
    raw=subprocess.check_output([exe,folder/'brain.olb'])
    events=np.frombuffer(raw,np.uint32)
    if np.any(events[1:]<=events[:-1]) or events[-1]>=400000*3066:
        raise ValueError('invalid sequence')
    t,i=divmod(events,3066)
    ms=t//10+1
    groups=steering_groups(ctx)
    with np.load(DEST/f'{s}_11.npz') as z:
        x=z['x']
    for j,group in enumerate([groups['left'],groups['right'],ctx.groups['MDN'],
                              ctx.groups['dVNC_to_A8_A9'],ctx.groups['PDM-DN']]):
        actual=np.bincount(ms[np.isin(i,group)],minlength=40001)[:40000]
        np.testing.assert_array_equal(actual,x[:,46+j])
    with np.load(DEST/f'cells_{s}.npz') as z:
        lut=np.full(3066,-1)
        lut[ctx.state['base'].ids(z['ids'].tolist())]=np.arange(92)
        keep=(lut[i]>=0)&(ms<40000)
        actual=np.zeros((40000,92),np.uint8)
        np.add.at(actual,(ms[keep],lut[i[keep]]),1)
        np.testing.assert_array_equal(actual,z['counts'])
    np.save(DEST/f'brain_ticks_{s}.npy',events)
    print(s,len(events),flush=True)


if __name__=='__main__':
    ctx=context()
    with tempfile.TemporaryDirectory() as tmp:
        exe=build(Path(tmp),driver='record_uniform')
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda s:run(exe,ctx,s),range(6)))
