"""Observe A2 shortening sensor in exact saved motion replays."""
from matched_pregoro_loop import OUT,ORDERS,GROUPS,product,ix,np,Path,subprocess,tempfile,ThreadPoolExecutor,json
from collections import Counter


def pair(events):
    s5,a1,a2=[np.flatnonzero(events[:,i]) for i in range(3)]
    rows=[]
    for t in a2:
        if t+900>=len(events):
            continue
        hits=a1[(a1>=t+300)&(a1<=t+900)]
        last=s5[s5<=t+900-572]
        rows.append(dict(t=int(t),hit=bool(len(hits)),last_gap=int(last[-1]-last[-2]) if len(last)>1 else None,
                         last_delay=int(last[-1]+572-t) if len(last) else None))
    return rows


def run(exe,key):
    a,s,o,g,k=key
    folder=ix.base.ROOT/f'data/local/research98/seed{s}'
    with np.load(OUT/f'{a}-{s}-{o}-{g}-{k}.npz') as z:
        x=z['trace']
    raw=subprocess.check_output([exe,folder],input=x.tobytes())
    events=np.frombuffer(raw,np.float64).reshape(20000,4)
    np.testing.assert_array_equal(events[:,1:3],x[:,39:41])
    s5,a1=[np.flatnonzero(events[:,i]) for i in range(2)]
    expected=s5+572
    exact=np.array_equal(a1,expected[expected<len(events)])
    focus=s==4 and k==-1 and g!='B+'
    if focus:
        np.testing.assert_array_equal(s5[:3],[5094,10102,15110])
        assert exact
    return dict(key=key,focus=focus,exact=exact,s5=s5.tolist(),a1=a1.tolist(),
                before=events[s5-1,3].tolist(),pairs=pair(events))


if __name__=='__main__':
    keys=list(product('AB',range(6),ORDERS,GROUPS,(-1,1)))
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        exe=ix.base.build(Path(tmp),driver='a1_observer')
        rows=list(pool.map(lambda k:run(exe,k),keys))
    print(len(rows),sum(r['focus'] for r in rows),sum(r['exact'] for r in rows))
    print(Counter((p['hit'],p['last_gap']==5008,p['last_gap'] is None) for r in rows for p in r['pairs']))
    (OUT/'sensor5.json').write_text(json.dumps(rows,indent=2))
