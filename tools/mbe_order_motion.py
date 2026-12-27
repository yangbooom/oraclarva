"""Order and sugar-event stratification of the archived j1 movement contrast."""
from mbe_accept import load_trace, OUT, ORDERS, np, json
from indexed_kinematics import components


def main():
    x=np.zeros((6,2,2,2,2,4))
    for s,j,e,i,r in np.ndindex(x.shape[:-1]):
        for k in (-1,1):
            _,trace,_=load_trace(s,ORDERS[j],e,r,'AB'[i],k)
            v=components(trace)
            x[s,j,e,i,r]+=k*np.array([v[n] for n in ('center','forward','backward','lateral')])
    d=x[:,:,:,0]-x[:,:,:,1]
    effect=d[:,:,:,0]-d[:,:,:,1]
    prior=json.loads((OUT/'report.json').read_text())['movement']['seed']
    np.testing.assert_allclose(-effect[...,0].mean((1,2)),prior,atol=1e-8)
    for j,o in enumerate(ORDERS):
        for e in [0,1,None]:
            a=d[:,j,e] if e is not None else d[:,j].mean(1)
            v=a[:,0]-a[:,1]
            print(o,e,'base/restored',a[:,:,0].mean(0).round(3),'effect',v.mean(0).round(3),
                  'positive',(v>1e-8).sum(0),'seed',v[:,0].round(2))
    print('BA-AB',(effect[:,1]-effect[:,0]).mean(1).round(2))


if __name__=='__main__':
    main()
