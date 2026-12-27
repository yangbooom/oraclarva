"""Score single-region replay against intact and all-copy-cut histories."""
from hold_regions import DEST,OUT,REGIONS,unique,ix,graph_for,remove,np,json,sha256
from hold_history_bend import sample,head_sweeps
from score_pregoro import trains


def rear(x,t):
    if t<0 or t+10000>=len(x):
        raise ValueError('incomplete 10 s observation')
    xy=x[t:t+10001,:39].reshape(-1,13,3)[:,:,:2]
    def turn(i,j):
        d=xy[:,i]-xy[:,j]
        theta=np.degrees(np.unwrap(np.arctan2(d[:,1],d[:,0])))
        return theta-theta[0]
    front=turn(0,3)[:3001]
    peak=front[np.argmax(abs(front))]
    return float(np.sign(peak)*turn(9,12)[-1])


def outcome(x,t):
    bend=sample(x)
    events=head_sweeps(bend)
    return dict(bend=float(abs(bend[t])),second=events[1][0] if len(events)>1 else None,
                rear=rear(x,int(np.flatnonzero(x[:,45])[0])),waves=len(trains(x)))


def fraction(base,full,part):
    if not np.isfinite([base,full,part]).all() or base<=full:
        raise ValueError('no reference reduction')
    return (base-part)/(base-full)


def score(key):
    s,o,a,k=key
    tag='-'.join(map(str,key))
    with np.load(OUT/f'{tag}_00.npz') as z,np.load(OUT/f'{tag}_10.npz') as w:
        original,full=z['trace'],w['trace']
    t=int(head_sweeps(sample(original))[1][0])
    result=dict(original=outcome(original,t),full=outcome(full,t))
    src=ix.base.ROOT/f'data/local/research98/seed{s}/cast.hold'
    for region in REGIONS:
        with np.load(DEST/f'{tag}_{region}.npz') as z:
            assert z['graph'].item()==ix.base.digest(graph_for(s,o,a))
            assert z['hold'].item()==sha256(remove(src.read_text(),region).encode()).hexdigest()
            assert z['history'].item()==sha256(original[:,53:].copy()).hexdigest()
            x=z['trace']
        np.testing.assert_array_equal(x[:,46:],original[:,46:])
        m=outcome(x,t)
        m['fraction']=fraction(result['original']['bend'],result['full']['bend'],m['bend'])
        m['exact_original']=np.array_equal(x,original)
        m['exact_full']=np.array_equal(x,full)
        result[region]=m
    return result


if __name__=='__main__':
    rows={'-'.join(map(str,k)):score(k) for k in unique()}
    assert len(rows)==7
    for name in REGIONS:
        vals=[r[name] for r in rows.values()]
        for m in ('fraction','rear','exact_original','exact_full'):
            print(name,m,np.round([float(v[m]) for v in vals],4))
    (DEST/'report.json').write_text(json.dumps(rows,indent=2))
