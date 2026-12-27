"""Replay a saved A1 train through Python thoracic LIF with T1 multiplicity isolated."""
from collections import Counter
from map_thoracic_candidate import make_larva, baseline
from oraclarva.lif import SparseLIFNetwork
from wave_follow import DEST, d, np


def main():
    larva,_ = make_larva(dict(baseline()['parameters'],seed=0))
    thor = larva.thoracic
    original = thor.network
    assert thor.index['relay:A27h:A1']==150 and thor.index['premotor:A27h:T1']==153
    assert original.neuron_count==154 and original.config.dt_s==.001
    edges = [syn for group in original.outgoing for syn in group]
    t1 = original.outgoing[153]
    counts = Counter(t1)
    assert len(t1)==58 and len(counts)==50 and all(s.post<50 for s in counts)
    affected = sorted(s.post for s,n in counts.items() if n==2)
    assert len(affected)==8
    single = SparseLIFNetwork(154,[s for s in edges if s.pre!=153]+list(counts),original.config)
    with np.load(d.STEP.with_suffix('')/'seed0.npz') as z:
        ticks = set(z['spikes_A1'].tolist())
    y = np.zeros((2,120000,154),np.uint8)
    for t in range(120000):
        external = {150:1e-8} if t in ticks else {}
        for i,net in enumerate((original,single)):
            for idx in net.step(external):
                y[i,t,idx]=1
    spared = sorted(set(range(154))-set(affected))
    np.testing.assert_array_equal(y[0][:,spared],y[1][:,spared])
    np.testing.assert_array_equal(np.flatnonzero(y[0,:,150]),sorted(ticks))
    np.savez_compressed(DEST/'t1_duplicate_lif.npz',events=y,affected=affected,arms=['original','single'])
    print('affected',affected,'A1 count',len(ticks))
    for arm in y:
        p = np.flatnonzero(arm[:,153])
        print('premotor',p.tolist())
        print('all T1',int(arm[:,:50].sum()),'per affected',arm[:,affected].sum(0))
        for idx in [*affected,0]:
            f = np.flatnonzero(arm[:,idx])
            print(idx, Counter((f-p[np.searchsorted(p,f,side='right')-1]).tolist()))


if __name__=='__main__':
    main()
