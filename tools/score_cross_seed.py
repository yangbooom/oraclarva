"""Check all cross-seed replay pairs against matched static and diagonal events."""
from cross_seed_exposure import np, json, DEST, OUT


def first(mask):
    t=np.flatnonzero(mask)
    return int(t[0]) if len(t) else None


def compare(x,ref):
    if x.shape!=(20000,2,9) or ref.shape!=x.shape or not np.isin(x[:,:,5:7],(0,1)).all():
        raise ValueError('invalid panel')
    rows=[]
    for a in range(2):
        cast=first(x[:,a,5:7].any(axis=1))
        end=20000 if cast is None else cast
        delta=x[:end,a]!=ref[:end,a]
        rows.append(dict(cast=cast,steer=first(delta[:,:2].any(axis=1)),pdm=first(delta[:,4]),
                         any_dn=first(delta[:,:5].any(axis=1))))
    return rows


def score():
    rows=[]
    for s in range(6):
        with np.load(DEST/f'{s}-AB-blank-0.npz') as z:
            ref=z['events']
        for d in range(6):
            with np.load(OUT/f'{s}-{d}.npz') as z,np.load(DEST/f'{d}-AB-B+-1.npz') as src:
                x=z['events']
                np.testing.assert_array_equal(z['concentration'],src['concentration'])
                if s==d:
                    np.testing.assert_array_equal(x,src['events'])
                if d>=4:
                    np.testing.assert_array_equal(x,ref)
                rows.append(dict(seed=s,donor=d,pair=compare(x,ref)))
    for a in range(2):
        t=np.array([r['pair'][a]['cast'] for r in rows]).reshape(6,6)
        print(t)
        for s in (4,5):
            sub=[r['pair'][a] for r in rows if r['seed']==s and r['donor']<4]
            print(s,{k:sum(r[k] is not None for r in sub) for k in sub[0]})
    (OUT/'report.json').write_text(json.dumps(rows,indent=2))


if __name__=='__main__':
    score()
