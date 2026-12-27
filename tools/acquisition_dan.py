"""Diagnostic whole-row swaps of DAN afferents, never a fitted graph."""
from dataclasses import replace
from acquisition_cross import OUT, ix, np, os, restore, Path, tempfile, ORDERS, ARMS, schedule


def hybrid(net, donor, mask):
    assert net.skids == donor.skids
    a, b = net.weights.copy(), donor.weights
    np.testing.assert_array_equal(a.indptr, b.indptr)
    np.testing.assert_array_equal(a.indices, b.indices)
    np.testing.assert_array_equal(abs(a.data), abs(b.data))
    take = np.repeat(mask, np.diff(a.indptr))
    a.data[take] = b.data[take]
    return replace(net, weights=a, signs=np.where(mask, donor.signs, net.signs))


def main(group="all", hosts=range(6)):
    assert os.environ['PYTHONHASHSEED'] == '0'
    ref, ctx, _ = ix.base.d.load_reference()
    ix.setup(ref['fit'], ref['parameters'])
    st = ix.learned.cond._S
    nets = [ctx.network(i) for i in range(6)]
    mask = np.zeros(len(nets[0].skids), bool)
    mask[nets[0].contacts[:, st['dan']].nonzero()[0]] = True
    if group != "all":
        receives = np.asarray(nets[0].contacts[st['mbon']].sum(0)).ravel() > 0
        mask &= receives if group == "mb" else ~receives
    print('afferents, variable', mask.sum(), (mask & np.any(
        [n.signs != nets[0].signs for n in nets], axis=0)).sum(), flush=True)
    base = np.stack([np.load(OUT/f'{i}.npz')['weights'] for i in range(6)])
    w = np.empty_like(base)
    prefix = "dan" if group == "all" else f"dan_{group}"
    for s in hosts:
        net = nets[s]
        with tempfile.TemporaryDirectory() as tmp:
            p, _, _ = restore(s, 'AB', 'A+', net, ctx, st, Path(tmp)/'check.olb')
        initial = p.km_initial.copy()
        for d, donor in enumerate(nets):
            stripped = p.attach(hybrid(net, donor, mask))
            np.testing.assert_array_equal(initial, p.km_initial)
            for i, b in np.ndindex(2, 2):
                p.km[:] = initial
                for t in range(3):
                    ix.base.d.cond.simulate(stripped, 10000., seed=s*100+t, plasticity=p,
                        background_hz=ctx.background_hz, background_weight_mv=ctx.background_mv,
                        **schedule(st, ORDERS[i], ARMS[b+1]))
                w[d,s,i,b] = p.km
                if d == s:
                    np.testing.assert_array_equal(p.km, base[d,s,i,b])
        np.save(OUT/f'{prefix}_host{s}.npy', w[:,s])
        print('host', s, flush=True)
    if len(hosts) == 6:
        from score_acquisition_dan import residual
        print('residual', residual(base, w, st['av_local']))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["all", "mb", "other"], default="all")
    parser.add_argument("--half", type=int, choices=[0,1])
    args = parser.parse_args()
    main(args.group, range(6) if args.half is None else range(args.half,6,2))
