"""Matched 2x2 k1 effects. Within each background subtract omission-donor activity."""
from matched_k1 import BASE,DEST,ORDERS,GROUPS,ix,np,json,counts,panel,read,swap,graph_for


def effects(orig,crossed):
    if orig.shape!=crossed.shape or orig.shape!=(20000,2,9):
        raise ValueError('expected matched events')
    return (orig-crossed)*np.array([1,-1])[None,:,None]


def measure(s,o,a,k):
    orig=read(s,o,a,k)
    name=f'{s}-{o}-{a}-{k}.npz'
    with np.load(DEST/name) as z,np.load(BASE/name) as base:
        np.testing.assert_array_equal(z['concentration'],base['concentration'])
        assert z['graphs'].tolist()==[ix.base.digest(DEST/f'{s}-{o}-{i}.olb') for i in range(2)]
        x=z['events']
    assert x.min()>=0 and x[:,:,5:7].max()<=1 and not x[0,:,:5].any()
    return effects(orig,x)


def main():
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    y=np.zeros((2,6,2,2,2,7),dtype=np.int64)
    changed=[]
    for s in range(6):
        net=ctx.network(s)
        cols=net.ids(['16846805','18028397'])
        assert len(cols)==2
        for i,o in enumerate(ORDERS):
            orig=[ix.restore(graph_for(s,o,g),net,s) for g in GROUPS]
            for b in range(2):
                hybrid=ix.restore(DEST/f'{s}-{o}-{b}.olb',net,s)
                target=orig[1-b].weights[st['kc']][:,cols].toarray()
                np.testing.assert_array_equal(hybrid.weights[st['kc']][:,cols].toarray(),target)
                assert (hybrid.weights!=orig[b].weights).nnz==np.count_nonzero(
                    target!=orig[b].weights[st['kc']][:,cols].toarray())
            blank=measure(s,o,'blank',0)
            for j,a in enumerate(GROUPS):
                for h,k in enumerate((-1,1)):
                    d=measure(s,o,a,k)
                    for b in range(2):
                        net_effect=d[:,b]-blank[:,b]
                        y[b,s,i,j,h]=counts(net_effect.sum(0),k)
                        changed.append(dict(seed=s,order=o,source=a,sign=k,background=GROUPS[b],
                            cast=bool(d[:,b,5:7].any()),net_cast=bool(net_effect[:,5:7].any()),
                            net_steer=bool(net_effect[:,:2].any()),net_mbon=bool(net_effect[:,7:].any())))
    v=y.sum((2,3,4))
    joint=((v[:,:,0]>0)&(v[:,:,1]<0)).all(0)
    result=dict(joint=int(joint.sum()),supported=bool(joint.sum()>=5 and (v[:,:,0].sum(1)>0).all()
                     and (v[:,:,1].sum(1)<0).all()),changed=changed,counts=y.tolist())
    for b,g in enumerate(GROUPS):
        result[g]=panel(y[b])
        print(g,result[g]['n'],{k:round(float(np.mean(vals)),5) for k,vals in result[g]['rates'].items()})
        print({k:sum(r[k] for r in changed if r['background']==g) for k in ('cast','net_cast','net_steer','net_mbon')})
    print('joint',result['joint'],result['supported'])
    (DEST/'verified.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
