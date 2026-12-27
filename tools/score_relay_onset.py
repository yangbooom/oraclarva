"""Separate exposure, stochastic acceptance, ORN firing and projection delays."""
from relay_onset import DEST,np,json


def metrics(r,i):
    d=r[str(i)]
    pos,bg=d['positive'],d['background']
    t=min(v for v in (pos,bg) if v>=0)
    if not r['concentration']*10<=t<=d['spike']<=d['orn']<d['downstream']*10:
        raise ValueError('unexpected sensory order')
    return np.array([r['concentration'],t/10-r['concentration'],d['orn']/10-t/10,
                     d['downstream']-d['orn']/10,d['delta'],int(t==bg),
                     int(d['orn']==d['spike']),d['downstream']])


def report(rows):
    assert len(rows)==len({r['tag'] for r in rows})==48
    for seeds in [(0,1,2,3,4,5),(2,4),(0,1,3,5)]:
        subset=[r for r in rows if r['seed'] in seeds and r['concentration'] is not None]
        x=np.stack([metrics(r,i) for r in subset for i in (0,1)])
        print(seeds,len(subset),'medians',np.median(x,axis=0),'background / ORN first',x[:,5:7].sum(0))
        print('input delay range',x[:,1].min(),x[:,1].max(),'same ms',sum(x[:,1]<1))
        print('paired input equality',sum(np.array_equal(metrics(r,0)[:2],metrics(r,1)[:2]) for r in subset))


if __name__=='__main__':
    report(json.loads((DEST/'onset.json').read_text()))
