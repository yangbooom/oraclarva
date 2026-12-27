"""Validate fixed-history axial replay and record inputs to A5."""
from square_body import OUT, ix, np, Path, tempfile, subprocess, ThreadPoolExecutor


def main(root):
    exe=ix.base.build(root,driver='square_wall')
    data=np.load(OUT/'delivered.npy',mmap_mode='r')
    dest=OUT/'wall'
    dest.mkdir(exist_ok=True)
    def run(key):
        g,s,i,m,b,h=key
        name=f'{g}-{s}-{i}-{2*m+b}-{h}.npz'
        with np.load(OUT/name) as z:
            x=z['trace']
        a=np.column_stack((x,data[key][:,:5],np.zeros((len(x),2))))
        base=ix.base.ROOT/f'data/local/research98/seed{s}'
        raw=subprocess.check_output([exe,base],input=a.tobytes())
        a=np.frombuffer(raw,np.float64).reshape(11000,9)
        with np.load(OUT/'axial'/name) as z:
            np.testing.assert_array_equal(a[:,0],z['events'][:,9])
        assert (a[:,7]==1).all()
        np.savez_compressed(dest/name,wall=a[:,1:])
        return 1
    with ThreadPoolExecutor(6) as pool:
        rows=list(pool.map(run,np.ndindex(*data.shape[:-2])))
    print(len(rows),np.sum(rows,axis=0))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
