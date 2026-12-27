"""Hold descending counts fixed and cross local detector noise."""
from cross_seed_exposure import OUT,ix,np,json,subprocess,tempfile,Path


def main():
    root=ix.base.ROOT
    files=[root/f'data/local/research98/seed{s}/cast' for s in range(6)]
    for suffix in ('','.steer','.hold'):
        records=[Path(str(f)+suffix).read_text().split() for f in files]
        if not suffix:
            records=[r[:3]+r[7:] for r in records]
        assert all(r==records[0] for r in records)
    with tempfile.TemporaryDirectory() as t:
        exe=Path(t)/'noise'
        subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off',
                        *(root/f'native/{k}.cpp' for k in ('lif_core','mobile_cast','first_cast_noise')),
                        '-o',exe],check=True)
        times=np.zeros((6,6,2,6,2),dtype=int)
        for s in range(6):
            for d in range(6):
                with np.load(OUT/f'{s}-{d}.npz') as z:
                    x=z['events']
                for a in range(2):
                    raw=subprocess.check_output([exe,str(s),*files],input=x[:,a,:7].tobytes())
                    times[s,d,a]=np.fromstring(raw.decode(),dtype=int,sep=' ').reshape(6,2)
    np.testing.assert_array_equal(times[:,4],times[:,5])
    np.save(OUT/'noise.npy',times)
    active=times[:,:,:,:,0]>=0
    for s in (4,5):
        v=active[s,:4,0]
        print(s,'own',v[:,s],'static',active[s,4,0],'new',(v & ~active[s,4,0]).sum(axis=1),
              'lost',(~v & active[s,4,0]).sum(axis=1))


if __name__=='__main__':
    main()
