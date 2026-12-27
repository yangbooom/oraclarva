"""Cross the forward channel at fixed odor history before motor divergence."""
from matched_motor_order import (DEST,A,SOURCE,np,json,Counter,order,Path,tempfile,
                                 subprocess,ThreadPoolExecutor)


def classify(stop,times):
    original,other,baseline,reward,check=times
    if original!=stop or check!=-1:
        raise ValueError('forward alone did not reproduce reward')
    if baseline==reward==-1:
        if other!=stop:
            raise ValueError('inconsistent pair')
        return 'identical'
    if other==-1:
        return 'lost'
    return 'earlier' if other<stop else 'same_time_changed'


def run(exe,r):
    s,o,k,d,g=[r[key] for key in ('seed','order','k','odor','arm')]
    stop=r['times'][0]
    data=np.empty((stop+1,108))
    hashes=set()
    for j,group in enumerate(('omit',g)):
        with np.load((A if d=='A' else SOURCE)/f'{s}-{o}-{group}-{k}.npz') as z:
            data[:,53*j:53*j+46]=z['trace'][:stop+1]
        for odor in 'AB':
            with np.load(DEST/f'{s}-{o}-{k}-{group}-{odor}-{d}.npz') as z:
                hashes.add(str(z['history']))
                if odor==d:
                    data[:,53*j+46:53*j+53]=z['events'][:stop+1,:7]
                else:
                    data[:,106+j]=z['events'][:stop+1,3]
    assert len(hashes)==1 and np.isfinite(data).all()
    np.testing.assert_array_equal(data[:stop,:39],data[:stop,53:92])
    folder=order.ROOT/f'data/local/research98/seed{s}'
    raw=subprocess.check_output([exe,folder,str(stop)],input=data.tobytes())
    times=list(map(int,raw.split()))
    delta=data[:,102]-data[:,49]
    alt=data[:,107]-data[:,106]
    return dict(seed=s,order=o,k=k,odor=d,arm=g,times=times,result=classify(stop,times),
                equal=bool(np.array_equal(delta,alt)),totals=[int(delta.sum()),int(alt.sum())],
                first=int(np.flatnonzero(delta)[0]))


if __name__=='__main__':
    rows=[r for r in json.loads((DEST/'motor_order.json').read_text()) if r['driver']=='forward']
    assert len(rows)==48
    with tempfile.TemporaryDirectory() as tmp,ThreadPoolExecutor(6) as pool:
        exe=order.build(Path(tmp),driver='forward_odor_prefix')
        out=list(pool.map(lambda r:run(exe,r),rows))
    (DEST/'forward_odor.json').write_text(json.dumps(out,indent=2))
    print(Counter((r['result'],r['equal'],r['arm']) for r in out))
    print(Counter((r['seed'],r['result']) for r in out))
