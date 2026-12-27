"""Observe feedback and axial events in archived trajectories with unchanged dynamics."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import tempfile
import subprocess
import shutil
from longitudinal_phases import DEST,ORDERS,ARMS,np,json,trains
import check_native_research as host

NAMES=('a6','sensor9','a5','sez','pair1','posterior','recovery')


def build(root):
    native=root/'native'
    native.mkdir()
    for ext in ('cpp','hpp','h','inc'):
        for p in (host.ROOT/'native').glob('*.'+ext):
            shutil.copyfile(p,native/p.name)
    src=native/'recast_axial.cpp'
    src.write_text('#define ORACLARVA_RESTART_OBSERVER\n'+src.read_text())
    prev=host.ROOT
    try:
        host.ROOT=root
        return host.build(root,driver='recast_axial')
    finally:
        host.ROOT=prev


def restart(x,y):
    paths=trains(x)
    if not paths:
        return dict(status='no_wave')
    t=paths[0][-1]
    if t+5000>=len(x):
        return dict(status='censored',t=t)
    def ticks(col):
        return (np.flatnonzero(y[t+1:t+5001,col])+1).tolist()
    events={name:ticks(i) for i,name in enumerate(NAMES)}
    arrivals=(np.flatnonzero(y[t+1-570:t+5001-570,1])+1).tolist()
    tail=x[t:t+5001,36]*1e6
    return dict(status='restart' if events['a5'] else 'missing',t=t,events=events,
                arrivals=arrivals,tail_dx=float(tail[-1]-tail[0]),
                cast=int(x[t+1:t+5001,45].sum()))


def run(exe,s):
    body=host.ROOT/f'data/local/research98/seed{s}'
    assert host.verify(body)['seed']==s
    links=[line for line in (body/'axial').read_text().splitlines() if line.startswith('synapse 9 17 ')]
    assert links==['synapse 9 17 1.8e-09 excitatory 570']
    rows=[]
    for o in ORDERS:
        for a in ARMS:
            for k in (-1,1):
                name=f'{s}-{o}-{a}-{k}.npz'
                with np.load(DEST/name) as z:
                    x=z['trace']
                raw=subprocess.check_output([exe,body],input=x.tobytes())
                y=np.frombuffer(raw,np.uint8).reshape(20000,7)
                np.testing.assert_array_equal(y[:,[0,2]],x[:,[44,43]])
                np.savez_compressed(DEST/('axial-'+name),events=y,names=NAMES)
                rows.append(dict(seed=s,order=o,arm=a,sign=k,**restart(x,y)))
    print(s,flush=True)
    return rows


if __name__=='__main__':
    from collections import Counter
    with tempfile.TemporaryDirectory() as tmp:
        exe=build(Path(tmp))
        with ThreadPoolExecutor(6) as pool:
            rows=[r for group in pool.map(lambda s:run(exe,s),range(6)) for r in group]
    print(Counter(r['status'] for r in rows))
    for r in rows:
        if r['status']=='missing':
            print(r['seed'],r['order'],r['arm'],r['sign'],r['t'],len(r['arrivals']),
                  [len(v) for v in r['events'].values()],round(r['tail_dx'],2))
    (DEST/'restart.json').write_text(json.dumps(rows,indent=2))
