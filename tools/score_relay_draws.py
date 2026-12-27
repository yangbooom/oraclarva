"""Summarize paired draw sensitivity, retaining censored paths."""
from relay_onset import DEST,np,json


def summarize(rows,draws):
    assert len(rows)==len(draws)==48
    for group in [(0,1,2,3,4,5),(2,4),(0,1,3,5)]:
        selected=[r for r in rows if r['concentration'] is not None and r['seed'] in group]
        x=np.stack([draws[r['tag']] for r in selected])
        assert x.shape==(len(selected),129,2)
        times=x[:,:,0]
        valid=times>=0
        lag=np.where(valid,times/10-np.array([r['concentration'] for r in selected])[:,None],np.inf)
        assert (lag>=0).all()
        p=lag[:,1:]
        print(group,len(selected),'censored',np.isinf(p).sum(),'same ms',(p<1).sum(),
              'repeat medians',np.percentile(np.median(p,axis=0),[0,25,50,75,100]),
              'positive first',(x[:,1:,1]==1).sum(),'bg first',(x[:,1:,1]==2).sum(),
              'switches',((x[:,1:,1]!=x[:,0:1,1]) & valid[:,1:]).any(1).sum())


if __name__=='__main__':
    summarize(json.loads((DEST/'onset.json').read_text()),json.loads((DEST/'draws.json').read_text()))
