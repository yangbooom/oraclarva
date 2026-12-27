"""Recorded seed-0 A5 threshold crossing with matched current/conductance replay."""
from relay_crawl import DEST,PRIOR,host,apply_relay,Path,np,tempfile,subprocess,shutil,ThreadPoolExecutor
import shared_conductance
import pair_touch_factorial
from longitudinal_a5 import inputs
import json


def reconstruct(y,conductance):
    # Relay 43 supplies posterior inhibition, 25 supplies the MDN-linked clock.
    z=y[:,[18,9,17,43,25,23,10]]
    current=inputs(z)
    v=np.zeros(len(y))
    ready=0
    for t in range(len(y)):
        if t<ready:
            continue
        last=v[t-1] if t>ready else 0.
        denom=1.-.5*current[t,1:].sum() if conductance else 1.
        v[t]=(.95*last+5.*current[t].sum())/denom
        if v[t]>=15:
            ready=t+3
    return v


def run(exe,folder,mode):
    raw=subprocess.check_output([exe,folder,'34000'])
    a=np.frombuffer(raw,dtype=[('x','<f8',46),('y','u1',44)]).reshape(34000)
    x,y=a['x'],a['y']
    np.testing.assert_array_equal(x[:,39:45],y[:,13:19])
    with np.load((PRIOR if mode=='conductance' else DEST)/'seed0.npz') as z:
        result=host.compare_trace(x,z)
        print(mode,result,flush=True)
        if mode=='conductance':
            assert result['exact']
    np.savez_compressed(DEST/f'phase-{mode}.npz',events=y)
    return y.copy()


def analyze():
    with np.load(DEST/'seed0.npz') as z:
        panels={'clock':z['events'][:34000]}
    for mode in ('current','conductance'):
        with np.load(DEST/f'phase-{mode}.npz') as z:
            panels[mode]=z['events']
    out={}
    for mode,y in panels.items():
        v=reconstruct(y,mode=='conductance')
        np.testing.assert_array_equal(v>=15,y[:,17])
        t,=np.flatnonzero(y[25500:26500,9])+25500+570
        start=int(t)
        tick=int(t+np.argmax(v[t:t+100]))
        out[mode]=dict(arrival=start,peak_tick=tick,peak=float(v[tick]),
            last_sez=int(np.flatnonzero(y[:t,43])[-1]),
            a5=np.flatnonzero(y[26000:27000,17]).size,
            alternate_peak=float(reconstruct(y,mode!='conductance')[t:t+100].max()))
        print(mode,out[mode])
    (DEST/'phase.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        folder=root/'seed0'
        shutil.copytree(host.ROOT/'data/local/research98/seed0',folder)
        apply_relay(folder)
        with ThreadPoolExecutor(2) as pool:
            jobs=[]
            for mode,module in [('current',pair_touch_factorial),('conductance',shared_conductance)]:
                sub=root/mode
                sub.mkdir()
                exe=module.build(sub,driver='relay_crawl')
                jobs.append(pool.submit(run,exe,folder,mode))
            for job in jobs:
                job.result()
    analyze()
