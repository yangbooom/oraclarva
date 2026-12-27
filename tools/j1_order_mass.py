"""Absolute and signed differences between A+ and matched intervening sugar at j1."""
from j1_relays import OUT,ORDERS,ix,paths,np,json,IDS


def main():
    ref,ctx,_=ix.base.d.load_reference()
    ix.setup(ref['fit'],ref['parameters'])
    kc=ix.learned.cond._S['kc']
    mass=np.zeros((6,2,2,2))
    for s in range(6):
        net=ctx.network(s)
        ids=[net.skids.index(k) for k in IDS]
        for r in json.loads((OUT/f'{s}.json').read_text()):
            o,e=r['order'],r['event']
            files=paths(s,o,e)
            assert [ix.base.digest(p) for p in files]==r['hashes']
            u,gap,v=[ix.restore(p,net,s).weights[kc][:,ids].toarray() for p in files]
            np.testing.assert_array_equal(gap,v)
            mass[s,ORDERS.index(o),e]=[abs(v-u).sum(),(abs(v)-abs(u)).sum()]
    print('absolute',mass[:,:,:,0].mean(2).round(3))
    print('order, event, abs/signed',mass.mean(0).round(3))


if __name__=='__main__':
    main()
