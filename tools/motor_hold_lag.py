"""First A3 hold interval and ipsilateral tension extrema in saved uniform traces."""
from motor_overlap import DEST, mapping, ix, np, json


def score(seed):
    folder=ix.base.ROOT/f'data/local/research98/seed{seed}'
    ids,_,owners=mapping(folder)
    select=np.isin(owners,ids)
    assert np.array_equal(select[:23],select[23:]) and select.sum()==12
    cast=(folder/'cast').read_text().splitlines()
    direct=np.array([float(line.split()[0]) for line in cast[10:12]])
    for side in range(2):
        assert set(ids[side*6:side*6+6])<=set(map(int,cast[10+side].split()[2:]))
    with np.load(DEST/f'{seed}.npz') as z:
        x=z['probe']
        a3=np.flatnonzero(z['events'][:,2])
    currents=x[:,:12].reshape(-1,2,6)
    assert (currents==currents[:,:,:1]).all()
    summed=currents[:,:,0]
    # Only the direct impulse and the hold trace enter frame.axial here.
    # The archived direct-only value is exactly the double in the cast fixture.
    active=((summed>0)&(summed!=direct))
    start,end=np.flatnonzero(np.diff(np.r_[False,active.any(axis=1),False]))[:2].tolist()
    side=int(np.argmax(active[start]))
    assert active[start:end,side].all() and not active[start:end,1-side].any()
    assert summed[start,side]==float(cast[5].split()[1])
    j=int(np.searchsorted(a3,start)-1)
    prev,nxt=map(int,a3[j:j+2])
    result=dict(seed=seed,side=side,start=start,end=end,prev=prev,next=nxt,index=j+1,
                direct=int((summed[start:end]>=direct).any(axis=1).sum()))
    for name,mask in [('all',np.ones(46,bool)),('hold',select),('others',~select)]:
        forces=(x[:,24:]*mask).reshape(-1,2,23).sum(axis=2)
        asym=forces[:,side]-forces[:,1-side]
        rec={}
        for key,lo,hi in [('on',start,end),('wave',prev,prev+2000),('before_next',start,nxt)]:
            t=int(lo+np.argmax(abs(asym[lo:hi])))
            rec[key]=dict(t=t,delta=t-start,force_nN=float(asym[t]))
        result[name]=rec
    print(seed,side,j+1,prev,start,end,nxt,start-prev,end-nxt,result['direct'],
          [(r,result[r]['on']['delta'],round(result[r]['on']['force_nN']),result[r]['wave']['delta'])
           for r in ('all','hold','others')])
    return result


if __name__=='__main__':
    rows=[score(s) for s in range(6)]
    (DEST/'hold_lag.json').write_text(json.dumps(rows,indent=2))
