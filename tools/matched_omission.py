"""Anchor reciprocal contrasts to identical odors and backgrounds without sugar."""
from matched_training import OUT,train,ProcessPoolExecutor,NAMES,json,np,os,ix
OMIT=OUT/'omission'


def load(folder,s):
    rows=json.loads((folder/f'{s}.json').read_text())
    data={}
    for r in rows:
        l,g=r['slot'],r['group']
        assert r['seed']==s and ix.base.digest(folder/f'{s}-{l}-{g}.olb')==r['graph']
        data[l,g,r['mode'],r['odor']]=np.array([r[k] for k in NAMES])
    assert len(rows)==len(data)==16
    return data


def score():
    out={}
    for s in range(6):
        paired,blank=load(OUT,s),load(OMIT,s)
        for l in (1,2):
            assert ix.base.digest(OMIT/f'{s}-{l}-A+.olb')==ix.base.digest(OMIT/f'{s}-{3-l}-B+.olb')
            for mode in ('triangle','square'):
                for odor in 'AB':
                    key=mode+odor
                    a=(l,'A+',mode,odor)
                    b=(3-l,'B+',mode,odor)
                    np.testing.assert_array_equal(blank[a],blank[b])
                    y=np.stack([paired[a]-blank[a],paired[b]-blank[b]])
                    if odor=='B':
                        y=y[::-1]
                    out.setdefault(key,[]).append(y.tolist())
    for key,v in out.items():
        values=np.array(v).reshape(6,2,2,-1).mean(1)
        print(key,'rewarded vs other',values.mean(0).round(4),'positive',(values>0).sum(0))
    (OMIT/'contrasts.json').write_text(json.dumps(dict(names=NAMES,data=out)))


if __name__=='__main__':
    assert os.environ.get('PYTHONHASHSEED')=='0'
    OMIT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        list(pool.map(train,range(6),[True]*6))
    score()
