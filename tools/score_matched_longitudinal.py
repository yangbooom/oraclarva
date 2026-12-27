"""Compare appetitive learning and output before the earliest cast on either field."""
from matched_longitudinal import DEST,SOURCE,ORDERS,ARMS,ix,np,json,graph_for
from verify_matched_movement import paired,stats
from matched_first_cast import first
from score_matched_replay import read


def prefix(traces,blank):
    if blank.shape!=(20000,2,9) or set(traces)!=set(ARMS):
        raise ValueError('incomplete matched trials')
    casts=[first(v[:,51:]) for v in traces.values()]
    stop=min(t for t in [*casts,20000] if t is not None)
    diff=traces['B+'][:stop,46:51]-traces['omit'][:stop,46:51]
    ref=blank[:stop,0,:5]-blank[:stop,1,:5]
    delta=diff-ref
    position=first(traces['B+'][:,:39]!=traces['omit'][:,:39])
    change=first(delta)
    return dict(stop=stop,first_change=change,position=position,
                same_input=change is not None and (position is None or change<=position),
                steer=first(delta[:,:2]),
                pdm=first(delta[:,4:5]),drive=first(delta[:,3:4]),mdn=first(delta[:,2:3]))


def main():
    values={}
    rows=[]
    for s in range(6):
        source=json.loads((SOURCE/f'{s}.json').read_text())
        for o in ORDERS:
            blank=read(s,o,'blank',0)
            for k in (-1,1):
                traces={}
                for a in ARMS:
                    r,=[r for r in source if (r['order'],r['arm'],r['sign'])==(o,a,k)]
                    with np.load(DEST/f'{s}-{o}-{a}-{k}.npz') as z:
                        assert z['graph'].item()==ix.base.digest(graph_for(s,o,a))==r['graph']
                        assert z['channels'].item()==r['channels'] and z['gx'].item()==5000*k
                        x=z['trace']
                    assert x.shape==(20000,53) and np.isfinite(x).all()
                    assert (x[:,46:]>=0).all() and (x[:,46:]==np.floor(x[:,46:])).all()
                    np.testing.assert_array_equal(x[:,45],x[:,51:].any(1))
                    traces[a]=x
                    values[s,o,a,k]=float(x[-1,:39:3].mean()*1e6)
                rows.append(dict(seed=s,order=o,sign=k,**prefix(traces,blank)))
    result={key:stats(v) for key,v in paired(values).items()}
    changes=np.array([r['first_change'] is not None for r in rows]).reshape(6,4).sum(1)
    for key,r in result.items():
        print(key,r['mean'],r['positive'],np.round(r['seed'],2))
    print('same pose through input',sum(r['same_input'] for r in rows))
    print('early changes',changes,{k:sum(r[k] is not None for r in rows)
                                   for k in ('steer','pdm','drive','mdn')})
    (DEST/'report.json').write_text(json.dumps(dict(metrics=result,rows=rows,changes=changes.tolist(),
                     early_supported=bool((changes>2).sum()>=5)),indent=2))


if __name__=='__main__':
    main()
