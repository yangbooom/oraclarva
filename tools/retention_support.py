"""Bound the fraction of depression without a common direct DAN input."""
from matched_retention import OUT,ORDERS,ix,np,product
import json


def support(dk,dm,loss):
    if not np.isfinite(loss).all() or (loss<0).any() or (loss[:,~(dm>0).any(0)]>0).any():
        raise ValueError('unexpected change outside modulation support')
    absent=~((dk>0).T@(dm>0))
    return [int((loss>0).sum()),int((loss[absent]>0).sum()),float(loss.sum()),float(loss[absent].sum())]


def main():
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    st=ix.learned.cond._S
    rows=[]
    for s in range(6):
        net=ctx.network(s)
        dk,dm=[net.contacts[st['dan']][:,st[k]].toarray() for k in ('kc','mbon')]
        for o,g in product(ORDERS,('A+','B+')):
            with np.load(OUT/f'{s}-{o}-{g}.npz') as z:
                pairs=[('naive','trained','train')]
                for u in ORDERS:
                    pairs.extend([('retained',u,'exposure'),(u,u+'_retrained','reward'),
                                  (u,u+'_no_sugar','omit')])
                for before,after,phase in pairs:
                    loss=np.abs(z[before])-np.abs(z[after])
                    rows.append(dict(seed=s,order=o,group=g,phase=phase,after=after,
                                     counts=support(dk,dm,loss)))
    for phase in ('train','exposure','reward','omit'):
        x=np.array([r['counts'] for r in rows if r['phase']==phase]).sum(0)
        print(phase,x,x[1::2]/x[::2])
    (OUT/'support.json').write_text(json.dumps(rows))


if __name__=='__main__':
    main()
