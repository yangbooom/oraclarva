"""Score A3 recruitment without equating number of neurons and tendons."""
from motor_overlap import DEST,d,mapping,ix,np,json


def force_components(force,selected):
    if force.ndim!=2 or force.shape[1]!=46 or selected.shape!=(46,):
        raise ValueError('expected 23 tendons on each side')
    if not np.array_equal(selected[:23],selected[23:]):
        raise ValueError('unpaired outputs')
    def signed(x):
        return x[:,:23].sum(1)-x[:,23:].sum(1)
    held=signed(force*selected)
    other=signed(force*~selected)
    total=signed(force)
    np.testing.assert_allclose(held+other,total,rtol=0,atol=1e-8)
    return [float(abs(v).sum()*.001) for v in (total,held,other)]


def measure(probe,t,active,selected):
    if t<100 or t+2000>len(probe):
        raise ValueError('incomplete observation')
    drive=probe[t-100:t+101,:12]
    spikes=probe[t:t+101,12:24]
    force=probe[t:t+2000,24:]
    recruited=spikes.any(0)
    return dict(t=int(t),current=bool(drive.any()),all=bool(recruited[active].all()),
                count=int(recruited[active].sum()),sides=recruited.tolist(),
                asym=force_components(force,selected),
                share=float(force[:,selected].sum()/force.sum()) if force.sum() else None)


def score(s):
    src=ix.base.ROOT/f'data/local/research98/seed{s}'
    ids,act,owners=mapping(src)
    active=np.isin(ids,owners)
    selected=np.isin(owners,ids)
    assert active.sum()==10 and selected.sum()==12
    incoming={int(p[2]) for p in (line.split() for line in (src/'axial').read_text().splitlines())
              if p[0]=='synapse' and p[1]=='15' and p[4]=='excitatory'}
    assert set(ids)<=incoming
    with np.load(DEST/f'{s}.npz') as z:
        x,ev=z['probe'],z['events']
    assert x.shape==(120000,70) and ev.shape==(120000,7)
    spikes={f'A{i+1}':np.flatnonzero(ev[:,i]).tolist() for i in range(6)}
    cycles,_=d.crawl.interval_audit(spikes)
    rows=[]
    for a,b in cycles:
        t,=[v for v in spikes['A3'] if a<=v<b]
        if t+2000>len(x):
            raise ValueError('short force record')
        row=measure(x,t,active,selected)
        rows.append(dict(row,cast=bool(ev[a:b,6].any())))
    eligible=[r for r in rows if not r['cast'] and not r['current']]
    n=sum(r['all'] for r in eligible)
    return dict(seed=s,n=len(eligible),all=n,passed=bool(eligible and n>=.8*len(eligible)),rows=rows)


if __name__=='__main__':
    rows=[score(s) for s in range(6)]
    print([(r['n'],r['all']) for r in rows],sum(r['passed'] for r in rows))
    for cast in (False,True):
        for drive in (False,True):
            group=[v for r in rows for v in r['rows'] if v['cast']==cast and v['current']==drive]
            if group:
                print(cast,drive,len(group),sum(v['all'] for v in group),np.median([v['share'] for v in group]),
                      np.median([v['asym'] for v in group],0))
    (DEST/'report.json').write_text(json.dumps(rows,indent=2))
