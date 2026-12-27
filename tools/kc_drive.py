"""Separate signed recall input changes from the weight and activity changes."""
from threshold_paths import DEST,ORDERS,ix,np,json


def decompose(n,w):
    if (n.shape[0]!=2 or w.shape[0]!=2 or n.shape[-1]!=w.shape[1] or
            not np.isfinite(n).all() or not np.isfinite(w).all()):
        raise ValueError('unmatched groups')
    weight=n.mean(0)@(w[0]-w[1])
    activity=(n[0]-n[1])@w.mean(0)
    total=n[0]@w[0]-n[1]@w[1]
    np.testing.assert_allclose(weight+activity,total,rtol=1e-11,atol=1e-8)
    return weight,activity,total


def summary(x):
    aligned=x*[1,-1]
    return dict(seed=aligned.tolist(),mean=aligned.mean(0).tolist(),
                positive=(aligned>0).sum(0).tolist(),both=int((aligned>0).all(1).sum()))


def run():
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    app,av=st['app_local'],st['av_local']
    manifest=json.loads((DEST.parent.parent/'crossed_weights98/manifest.json').read_text())
    result={}
    for mode in ('raw','cap'):
        with np.load(DEST/f'sensory_{mode}.npz') as z:
            spikes=z['counts'][...,6:]
            output=z['panel'][...,0]
        for h,root in enumerate((DEST.parent,DEST)):
            terms=np.empty((6,2,3,2,48))
            for s in range(6):
                net=ctx.network(s)
                for k,l in [('kc','kc'),('mbon','mbon')]:
                    assert [net.skids[j] for j in st[k]]==manifest[l]
                for i,o in enumerate(ORDERS):
                    weights=[]
                    for g in ('A+','B+'):
                        with np.load(root/f'{s}-{o}-{g}.npz') as z:
                            np.testing.assert_array_equal(z['naive'],net.weights[st['kc']][:,st['mbon']].toarray())
                            weights.append(z['trained'])
                    x=spikes[h,s,i]
                    n=(x[...,:2,:].mean(-2)-x[...,2,:]).mean(2)
                    terms[s,i]=decompose(n,np.stack(weights))
            v=terms.mean(1)
            drive=v[...,app].mean(-1)-v[...,av].mean(-1)
            y=output[h,...,:2].mean(-1)-output[h,...,2]
            actual=(y[:,:,0]-y[:,:,1]).mean((1,3))
            key=f'{8-2*h}-{mode}'
            r={name:summary(drive[:,k]) for k,name in enumerate(('weight','activity','total'))}
            r['output']=summary(actual)
            for name,cols in [('app',app),('av',av)]:
                r[name]=summary(v[:,0][:,:,cols].mean(-1))
            result[key]=r
            print(key,[(k,np.round(t['mean'],2).tolist(),t['positive'],t['both']) for k,t in r.items()])
    (DEST/'kc_drive.json').write_text(json.dumps(result,indent=2))


if __name__=='__main__':
    run()
