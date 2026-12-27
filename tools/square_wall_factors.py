"""Factorial replay of the odor and matched blank histories within each graph."""
from itertools import permutations
from score_square_wall import sensor, np
from score_square_body import contrast


def allocate(panel):
    if panel.shape[0]!=8 or not np.isfinite(panel).all():
        raise ValueError('expected all eight combinations')
    parts=np.zeros((3,*panel.shape[1:]))
    for order in permutations(range(3)):
        old=0
        for k in order:
            new=old | (1<<k)
            parts[k]+=(panel[new]-panel[old])/6
            old=new
    np.testing.assert_allclose(parts.sum(0),panel[7]-panel[0],atol=1e-12)
    return parts


def history(w,blank,observed,background):
    y=np.empty((8,2))
    for mask in range(8):
        x=blank[:,:4].copy()
        if mask&1:
            x[:,::2]=w[:,[0,2]]
        if mask&2:
            x[:,1::2]=w[:,[1,3]]
        spikes=sensor(x,(w if mask&4 else blank)[:,4])
        if mask in (0,7):
            np.testing.assert_array_equal(spikes,observed if mask else background)
        ticks=np.flatnonzero(spikes[1000:10428])+1000
        y[mask]=len(ticks),(10428-ticks).sum()/1000
    return allocate(y),y


def main():
    from square_body import OUT
    shape=(2,6,2,2,2,3)
    parts=np.zeros((*shape,3,2))
    raw=np.zeros((*shape,8,2))
    for key in np.ndindex(*shape[:-1]):
        g,s,i,m,b=key
        def read(h):
            name=f'{g}-{s}-{i}-{2*m+b}-{h}.npz'
            with np.load(OUT/'wall'/name) as z,np.load(OUT/'axial'/name) as a:
                return z['wall'],a['events'][:,9]
        blank,bg=read(2)
        for h in range(2):
            w,e=read(h)
            np.testing.assert_array_equal(w[:1000],blank[:1000])
            parts[key+(h,)],raw[key+(h,)]=history(w,blank,e,bg)
        raw[key+(2,)]=raw[key+(0,0)]
    c=contrast(parts.reshape(*shape,6)).reshape(2,6,2,2,3,2)
    total=contrast(raw[...,7,:])
    np.testing.assert_allclose(c.sum(-2),total,atol=1e-12)
    for a in (c[0],c[0]-c[1]):
        print('abs contributions',abs(a).sum((0,1,2)).round(3))
        print('total means',a.sum(-2).mean(0).round(3))
    np.savez_compressed(OUT/'wall_factors.npz',parts=parts,raw=raw,contrast=c)


if __name__=='__main__':
    main()
