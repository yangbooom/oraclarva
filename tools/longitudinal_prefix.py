"""Attribute the first change of motor control on each observed shared pose."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import tempfile
import subprocess
from pathlib import Path
from hjk_prefix import order,driver
from longitudinal_phases import DEST,ORDERS,ARMS,first,np,json


def run(exe,s,o,k,a):
    traces=[]
    for g in ('B+',a):
        with np.load(DEST/f'{s}-{o}-{g}-{k}.npz') as z:
            traces.append(z['trace'])
    x,y=traces
    end=first(x[:,:39]!=y[:,:39])
    assert end is not None
    pair=np.stack([x[:end+1],y[:end+1]],axis=1)
    assert pair.shape==(end+1,2,53) and np.isfinite(pair).all()
    np.testing.assert_array_equal(pair[:,:,45],pair[:,:,51:].any(2))
    diff=(pair[:,0,46:51]!=pair[:,1,46:51]).any(0)
    varying=sum(1<<j for j,v in enumerate([diff[:2].any(),*diff[2:],diff[4]]) if v)
    folder=order.ROOT/f'data/local/research98/seed{s}'
    out=subprocess.check_output([exe,folder,str(varying)],input=pair.tobytes())
    ctrl,thorax,abd,motor,xyz,*masks=map(int,out.split())
    assert xyz==end and 0<=ctrl<=xyz
    label=driver(masks)
    print(s,o,k,a,ctrl,label,flush=True)
    return dict(seed=s,order=o,sign=k,against=a,ctrl=ctrl,thorax=thorax,abd=abd,
                motor=motor,xyz=xyz,masks=masks,driver=label,varying=varying)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        exe=order.build(Path(tmp),driver='motor_prefix')
        with ThreadPoolExecutor(6) as pool:
            jobs=[]
            for s in range(6):
                assert order.verify(order.ROOT/f'data/local/research98/seed{s}')['seed']==s
                jobs.extend(pool.submit(run,exe,s,o,k,a) for o in ORDERS for k in (-1,1) for a in ARMS[1:])
            rows=[job.result() for job in jobs]
    for a in ARMS[1:]:
        print(a,Counter(r['driver'] for r in rows if r['against']==a))
    (DEST/'drivers.json').write_text(json.dumps(rows,indent=2))
