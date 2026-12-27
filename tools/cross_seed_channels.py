"""Swap only recorded descending counts, with each local noise stream held fixed."""
from cross_seed_exposure import OUT,ix,np,subprocess,tempfile,Path


def panel(fixed,moving):
    if fixed.shape!=moving.shape or fixed.shape[-1]!=3:
        raise ValueError('need paired left, right, PDM')
    out=np.stack((fixed,fixed,moving,moving))
    out[1,...,:2]=moving[...,:2]
    out[2,...,:2]=fixed[...,:2]
    return out


def report(x):
    if x.shape!=(6,4,2,4,6,2):
        raise ValueError('incomplete replay')
    for a in range(2):
        y=x[:,:,a]
        for z in ((y[...,:1]>=0),y):
            err=(z!=z[:,:,3:4]).any(axis=-1).sum(axis=(1,3))
            print(a,err[:,:3].T.tolist())
        v=y[...,0]>=0
        new=~v[:,:,0]&v[:,:,3]
        print('new',new.sum(1).tolist(),'steer,pdm,both,neither',
            [int((new&(v[:,:,1]==s)&(v[:,:,2]==p)).sum()) for s,p in ((1,0),(0,1),(1,1),(0,0))])
    print('reward-minus-omit counts',((x[:,:,0,...,0]>=0).astype(int)-(x[:,:,1,...,0]>=0)).sum((1,3)).tolist())


def main():
    root=ix.base.ROOT
    for n in range(6):
        lines=(root/f'data/local/research98/seed{n}/cast').read_text().splitlines()
        left,right=[set(map(int,line.split()[2:])) for line in lines[6:8]]
        assert 295 in left and 294 in right and not left&right
    inputs=[]
    for s in range(6):
        with np.load(OUT/f'{s}-4.npz') as z:
            fixed=z['events'][:,:,[0,1,4]]
        for d in range(4):
            with np.load(OUT/f'{s}-{d}.npz') as z:
                moving=z['events'][:,:,[0,1,4]]
            for a in range(2):
                inputs.append(panel(fixed[:,a],moving[:,a]))
    raw=np.asarray(inputs,dtype=np.int64).tobytes()
    with tempfile.TemporaryDirectory() as t:
        exe=Path(t)/'channels'
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off',
            *(root/f'native/{k}.cpp' for k in ('lif_core','mobile_cast','cross_seed_channels')),
            '-o',exe],check=True)
        result=[]
        for n in range(6):
            data=subprocess.check_output([exe,root/f'data/local/research98/seed{n}/cast'],input=raw)
            result.append(np.fromstring(data.decode(),dtype=int,sep=' ').reshape(6,4,2,4,4))
    all_events=np.stack(result,axis=-2)
    x=all_events[...,:2]
    ref=np.load(OUT/'noise.npy')
    np.testing.assert_array_equal(x[:,:,:,3],ref[:,:4])
    np.testing.assert_array_equal(x[:,:,:,0],np.repeat(ref[:,4:5],4,axis=1))
    np.save(OUT/'channels.npy',x)
    report(x)
    np.save(OUT/'motor.npy',all_events)
    for a in range(2):
        p,b=all_events[:,:,a,2],all_events[:,:,a,3]
        np.testing.assert_array_equal(p[...,:2],b[...,:2])
        ok=(p[...,0]>=0)&(p[...,0]<19000)
        for mask in (ok,ok&(p[...,3]!=b[...,3]),ok&(p[...,2]!=b[...,2]),ok&(b[...,3]==0)):
            print(a,mask.sum((1,2)))


if __name__=='__main__':
    main()
