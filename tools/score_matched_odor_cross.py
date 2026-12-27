"""Reciprocal training specificity at identical observed bilateral odor concentrations."""
from matched_odor_cross import DEST,ORDERS,GROUPS,np,json,ix,graph_for

NAMES=('value48','PDM','app','av','j1','forward','MDN','cast','cast_side')


def summarize(x):
    # seed, order, gradient, training arm, test odor, trajectory donor, output
    if x.shape!=(6,2,2,3,2,2,len(NAMES)) or not np.isfinite(x).all():
        raise ValueError('incomplete odor panel')
    diff=x[:,:,:,:2]-x[:,:,:,2:3]
    same=np.stack((diff[:,:,:,0,0],diff[:,:,:,1,1]),axis=3)
    other=np.stack((diff[:,:,:,0,1],diff[:,:,:,1,0]),axis=3)
    v=(same-other).mean((1,2,4))
    ok=(v[:,:,0]>0)&(v[:,:,1]<0)
    joint=int(ok.all(1).sum())
    metrics={}
    for j,name in enumerate(NAMES):
        scale=48 if j==0 else 1
        q=v[:,:,j]/scale
        metrics[name]=dict(same=(same[...,j].mean((0,1,2,4))/scale).tolist(),
                           other=(other[...,j].mean((0,1,2,4))/scale).tolist(),
                           mean=q.mean(0).tolist(),seed=q.tolist(),
                           positive=(q>0).sum(0).tolist(),negative=(q<0).sum(0).tolist())
    return dict(metrics=metrics,joint=joint,supported=bool(joint>=5 and
        (v[:,:,0].mean(0)>0).all() and (v[:,:,1].mean(0)<0).all()))


def main():
    x=np.empty((6,2,2,3,2,2,len(NAMES)))
    totals=np.empty((*x.shape[:-1],48),dtype=np.int64)
    history={}
    layout=None
    for s,j,k,g,i,d in np.ndindex(x.shape[:-1]):
        o=ORDERS[j]
        sign=2*k-1
        path=DEST/f'{s}-{o}-{sign}-{GROUPS[g]}-{"AB"[i]}-{"AB"[d]}.npz'
        with np.load(path) as z:
            assert z['graph'].item()==ix.base.digest(graph_for(s,o,GROUPS[g]))
            h=z['history'].item()
            assert history.setdefault((s,j,k,d),h)==h
            mb,app,av=[z[key].tolist() for key in ('mb','app','av')]
            if layout is None:
                layout=(mb,app,av)
            assert layout==(mb,app,av) and len(set(mb))==48 and not set(app)&set(av)
            a=z['events']
        assert a.shape==(20000,55) and a[:,5:7].max()<=1
        t=a.sum(0,dtype=np.int64)
        m=t[7:]
        totals[s,j,k,g,i,d]=m
        p,n=m[app].sum(),m[av].sum()
        x[s,j,k,g,i,d]=[3*p-4*n,t[4],p,n,m[[mb.index(1889),mb.index(196)]].sum(),
                          t[3],t[2],t[5]+t[6],sign*(t[5]-t[6])]
    result=summarize(x)
    for name,v in result['metrics'].items():
        print(name,np.round(v['mean'],3),v['positive'],v['negative'])
    print('joint',result['joint'])
    np.savez_compressed(DEST/'counts.npz',panel=x,totals=totals,mb=mb,app=app,av=av)
    (DEST/'report.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
