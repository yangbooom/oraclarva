"""Factorial replay only through the last common input pose."""
from cast_motion_order import DEST,A,SOURCE,np,json,Counter
from motor_prefix import order
from matched_odor_cross import Path,tempfile,subprocess,ThreadPoolExecutor

NAMES=('steer','mdn','forward','cast_pdm','sez_pdm')


def identify(m):
    if len(m)!=32 or m[0]!=2 or m[-1]!=1 or not set(m)<={1,2,3}:
        raise ValueError('invalid mask references')
    for i,name in enumerate(NAMES):
        if all(v==(1 if j&(1<<i) else 2) for j,v in enumerate(m)):
            return name
    return 'mixed'


def run(exe,r):
    s,o,k,d,t=[r[key] for key in ('seed','order','k','odor','motion')]
    if t==20000:
        return dict(**r,driver='no_motion_difference')
    pair=np.empty((t+1,2,53))
    for j,g in enumerate(('omit',r['arm'])):
        with np.load((A if d=='A' else SOURCE)/f'{s}-{o}-{g}-{k}.npz') as z:
            pair[:,j,:46]=z['trace'][:t+1]
        with np.load(DEST/f'{s}-{o}-{k}-{g}-{d}-{d}.npz') as z:
            pair[:,j,46:]=z['events'][:t+1,:7]
    diff=(pair[:,0,46:51]!=pair[:,1,46:51]).any(0)
    mask=int(diff[:2].any())+2*int(diff[2])+4*int(diff[3])+24*int(diff[4])
    base=order.ROOT/f'data/local/research98/seed{s}'
    raw=subprocess.check_output([exe,base,str(mask)],input=pair.tobytes())
    v=list(map(int,raw.split()))
    assert v[4]==t and 0<=v[0]<=t
    return dict(**r,driver=identify(v[5:]),times=v[:5],masks=v[5:])


if __name__=='__main__':
    rows=json.loads((DEST/'motion_order.json').read_text())
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        exe=order.build(Path(tmp),driver='motor_prefix')
        out=list(pool.map(lambda r:run(exe,r),rows))
    print(Counter((r['label'],r['driver']) for r in out))
    (DEST/'motor_order.json').write_text(json.dumps(out,indent=2))
