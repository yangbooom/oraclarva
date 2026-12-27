"""A3-A6 length and orientation in fixed-input delayed-copy ablations."""
from hold_regions import OUT, DEST, unique, sha256, np
from hold_history_bend import sample, head_sweeps, wrap


def compare(key):
    tag='-'.join(map(str,key))
    with np.load(OUT/f'{tag}_00.npz') as orig,np.load(DEST/f'{tag}_a3_a6.npz') as cut:
        x,y=orig['trace'],cut['trace']
        assert sha256(x[:,53:].copy()).hexdigest()==cut['history'].item()
    np.testing.assert_array_equal(x[:,45:],y[:,45:])
    a1=int(np.flatnonzero(x[:,39])[0])
    sweep=int(head_sweeps(sample(x))[1][0])-a1
    assert 0<sweep<=2500
    np.testing.assert_array_equal(x[:a1+1],y[:a1+1])
    z=np.stack([x,y])[:,a1:a1+2501]
    nodes=z[:,:,:39].reshape(2,2501,13,3)*1e6
    v=nodes[:,:,5:10]-nodes[:,:,6:11]
    length=np.linalg.norm(v,axis=-1)[:,:,1:]
    theta=np.degrees(np.arctan2(v[...,1],v[...,0]))
    bend=wrap(np.diff(theta,axis=-1))
    return (a1,sweep,length[0]-length[1],wrap(theta[0]-theta[1])[:,1:],
            wrap(bend[0]-bend[1]),np.flatnonzero((z[0,:,39:45]!=z[1,:,39:45]).any(1))[:1])


def report(values,threshold,at):
    mag=abs(values)
    for j in range(4):
        x=mag[:,:,j]
        ids=[np.flatnonzero(r>threshold) for r in x]
        hits=[int(v[0]) for v in ids if v.size]
        maxima=x.max(1)
        print('A',j+3,'hits',hits,'max',np.round([min(maxima),np.median(maxima),max(maxima)],5),
              'max times',x.argmax(1),'at sweep',values[np.arange(len(at)),at,j].round(4))
    for t in (500,1000,1250,1500,1750,2000,2250,2500):
        print(t,np.median(mag[:,t],axis=0).round(5))


if __name__=='__main__':
    keys=unique()
    assert len(keys)==7
    rows=[compare(k) for k in keys]
    a1,times,l,r,b,ev=zip(*rows)
    print('A1',a1,'sweep',times,'axial change',ev)
    for key,values in [('length',l),('angle',r),('bend',b)]:
        print(key)
        report(np.array(values),1.,times)
    np.savez_compressed(DEST/'local_shape.npz',labels=['-'.join(map(str,k)) for k in keys],
                        a1_ms=a1,sweep_offset_ms=times,length_um=l,angle_deg=r,bend_deg=b)
