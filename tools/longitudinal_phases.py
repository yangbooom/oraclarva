"""Matched fixed-time and wave partitions of the ±X diagnostic."""
from score_matched_longitudinal import DEST,ORDERS,ARMS,np,json,paired,stats,first
from score_pregoro import trains


def measure(x,stop):
    if x.shape!=(20000,53) or not 0<=stop<=len(x) or not np.isfinite(x).all():
        raise ValueError('invalid longitudinal trace or cutoff')
    center=x[:,:39:3].mean(1)*1e6
    dx=np.diff(center,prepend=center[0])
    mask=np.zeros(len(x),bool)
    seq=trains(x)
    for path in seq:
        mask[path[0]:path[-1]+1]=True
    cast=first(x[:,51:])
    assert cast is None or cast>=stop
    return dict(early=dx[:stop].sum(),late=dx[stop:].sum(),during=dx[mask].sum(),
                outside=dx[~mask].sum(),initial=center[0],end=center[-1],
                restricted_ms=len(x) if cast is None else cast,cast=int(cast is not None),
                waves=len(seq),complete_before=sum(p[-1]<stop for p in seq),
                wave_before=sum(p[0]<stop for p in seq))


def main():
    ref=json.loads((DEST/'report.json').read_text())
    rows={}
    for s in range(6):
        for o in ORDERS:
            for k in (-1,1):
                traces={}
                for a in ARMS:
                    with np.load(DEST/f'{s}-{o}-{a}-{k}.npz') as z:
                        traces[a]=z['trace']
                stop=min([20000]+[int(t) for x in traces.values() for t in np.flatnonzero(x[:,45])[:1]])
                r,=[r for r in ref['rows'] if (r['seed'],r['order'],r['sign'])==(s,o,k)]
                assert r['stop']==stop
                for a,x in traces.items():
                    rows[s,o,a,k]=measure(x,stop)
    out={}
    for key in next(iter(rows.values())):
        out[key]={g:stats(v) for g,v in paired({i:r[key] for i,r in rows.items()}).items()}
        print(key,[(round(r['mean'],3),r['positive']) for r in out[key].values()])
    for g in ref['metrics']:
        v=lambda key:np.asarray(out[key][g]['orders'])
        for a,b in [('early','late'),('during','outside')]:
            np.testing.assert_allclose(v(a)+v(b)+v('initial'),ref['metrics'][g]['orders'],atol=1e-8,rtol=0)
    for g in ARMS:
        for k in (-1,1):
            group=[r for (_,_,a,d),r in rows.items() if (g,k)==(a,d)]
            print(g,k,sum(r['cast'] for r in group),np.mean([r['restricted_ms'] for r in group]),
                  sum(r['waves'] for r in group))
    (DEST/'phases.json').write_text(json.dumps(out,indent=2))


if __name__=='__main__':
    main()
