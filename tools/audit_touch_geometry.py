"""Touch-relative geometry from the two archived sets of six traces."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]/'data/local/l1em_public_connectome/runs/control/mujoco_v1'


def unit(d):
    n=np.linalg.norm(d,axis=-1,keepdims=True)
    if np.any(n<=1e-10):
        raise ValueError('degenerate axis')
    return d/n


def geometry(trace,t):
    xy=trace[t-1:t+10000,:39].reshape(10001,13,3)[:,:,:2]*1e6
    if not np.isfinite(xy).all():
        raise ValueError('nonfinite pose')
    h=unit(xy[0,0]-xy[0,6])
    p=unit(xy[:,6]-xy[:,12])
    trunk=xy[:,4:11].mean(1)
    d=xy[-1]-xy[0]
    center=d.mean(0)
    body=trunk[-1]-trunk[0]
    dynamic=(np.diff(trunk,axis=0)*p[:-1]).sum()
    angle=np.degrees(np.arccos(np.clip(h@p[0],-1,1)))
    return np.array([angle,center@h,center@p[0],body@h,body@p[0],dynamic,d[0]@p[0],d[12]@p[0]])


if __name__=='__main__':
    root=ROOT/'touch_phase98'
    saved=json.loads((root/'report.json').read_text())['rows']
    if sorted(r['seed'] for r in saved)!=list(range(6)):
        raise ValueError('missing seed')
    for key,t in [('early',12000),('late',14500)]:
        data=[]
        for r in sorted(saved,key=lambda r:r['seed']):
            s=r['seed']
            path=ROOT/'touch_reignition98'/f'{s}_original.npz' if key=='early' else root/f'{s}.npz'
            with np.load(path) as z:
                row=geometry(z['trace'],t)
            np.testing.assert_allclose(row[1],r[key]['backup'],rtol=0,atol=1e-7)
            print(key,s,row.round(2))
            data.append(row)
        print('below',(np.array(data)[:,1:] < -20).sum(0))
