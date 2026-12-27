"""First heading choice, follow-through and matched displacement on archived runs."""
from threshold_motion import MOTION,A,SOURCE,ORDERS,ix,np,assess,json,components
from audit_movement_exposure import concentrations,adaptation_drive


def first(y):
    hit=np.flatnonzero(np.abs(y)>=30)
    return (int(hit[0]),int(np.sign(y[hit[0]]))) if hit.size else (-1,0)


def measure(x,k,width):
    xy=x[:,:39].reshape(-1,13,3)[:,:,:2]
    def heading(i,j):
        d=xy[:,i]-xy[:,j]
        return first(np.degrees(np.arctan2(d[:,1],-d[:,0])))
    onset=np.flatnonzero((np.abs(adaptation_drive(concentrations(x,k,width)))>1e-12).any(1))
    events=np.flatnonzero(x[:,45])
    return (*heading(0,3),*heading(6,12),events[0] if events.size else -1,
            onset[0] if onset.size else -1,components(x)['center'])


def score(y):
    h,hs,r,rs,c,on,d=np.moveaxis(y,-1,0)
    change=hs[:,:,0]!=hs[:,:,1]
    parts=[np.where(mask[:,:,None],d,0) for mask in (change,~change)]
    np.testing.assert_array_equal(sum(parts),d)
    out={k:assess(v) for k,v in zip(('head','rear','center','changed','same'),(hs,rs,d,*parts))}
    np.testing.assert_allclose(np.add(out['changed']['seed'],out['same']['seed']),out['center']['seed'],atol=1e-9)
    out['counts']=list(map(int,[(hs!=0).sum(),(rs!=0).sum(),((hs==rs)&(hs!=0)&(r>h)).sum(),
        (c>=0).sum(),((c>=0)&((on<0)|(c<on))).sum(),((h>=0)&((on<0)|(h<on))).sum(),
        change.sum(),(hs[...,0]!=hs[...,1]).sum(),(on<0).sum()]))
    return out


def partition(y):
    h=y[...,1]
    d=y[...,6]
    prod=h[:,:,0]*h[:,:,1]
    masks={'reverse':prod<0,'one':(h[:,:,0]==0)^(h[:,:,1]==0),
           'both':prod>0,'neither':(h[:,:,0]==0)&(h[:,:,1]==0)}
    np.testing.assert_array_equal(sum(masks.values()),np.ones_like(prod))
    return {k:(int(m.sum()),assess(np.where(m[:,:,None],d,0))) for k,m in masks.items()}


if __name__=='__main__':
    panel=np.empty((2,6,2,2,2,2,7))
    for key in np.ndindex(6,2,2,2,2):
        s,i,b,a,j=key
        k=2*j-1
        base=ix.base.ROOT/f'data/local/research98/seed{s}'
        width=float((base/'body.params').read_text().split()[21])/1000
        paths=((A,SOURCE)[a]/f"{s}-{ORDERS[i]}-{'AB'[b]}+-{k}.npz",MOTION/('-'.join(map(str,key))+'.npz'))
        for m,path in enumerate(paths):
            with np.load(path) as z:
                panel[(m,*key)]=measure(z['trace'],k,width)
    with np.load(MOTION/'panel.npz') as z:
        np.testing.assert_allclose(panel[...,6],np.moveaxis(z['center'],-1,0),atol=1e-9)
    report={str(8-2*m):score(y) for m,y in enumerate(panel)}
    for name,out in report.items():
        print(name,out['counts'])
        for k,v in list(out.items())[:-1]:
            print(k,np.round(v['mean'],4),v['positive'],v['both'])
    np.savez_compressed(MOTION/'choice.npz',panel=panel)
    for m,y in enumerate(panel):
        report[str(8-2*m)]['partition']=partition(y)
    (MOTION/'choice.json').write_text(json.dumps(report,indent=2))
