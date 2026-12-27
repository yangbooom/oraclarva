"""Direction-averaged bilateral firing differences on matched A+ recall paths."""
from score_mbe_panel import ROOT,ORDERS,measure,np,json


def main():
    refs=json.loads((ROOT/'report.json').read_text())
    x=np.empty((6,2,2,2,2,2,4))
    for s,j,e,i,k,r in np.ndindex(x.shape[:-1]):
        tag=f'{s}-{ORDERS[j]}-{e}-{"AB"[i]}-{2*k-1}-{r}'
        with np.load(ROOT/f'{tag}.npz') as z:
            t,d=measure(z['events'])
            assert refs[tag]['cast']==t
            x[s,j,e,i,k,r]=d
    diff=x[:,:,:,0]-x[:,:,:,1]
    for n in (3,2,0):
        v=diff[...,n].mean((1,2,3))
        print(('cast','steer','PDM','j1')[n],v.mean(1),v.mean(),(v<0).all(1).sum())


if __name__=='__main__':
    main()
