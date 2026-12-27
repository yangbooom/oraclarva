"""Validate fixed-history axial replay and record inputs to A5."""
from square_body import OUT, ix, np, Path, tempfile, subprocess, ThreadPoolExecutor


def main(root):
    exe=ix.base.build(root,driver='square_axial')
    data=np.load(OUT/'delivered.npy',mmap_mode='r')
    dest=OUT/'axial'
    dest.mkdir(exist_ok=True)
    def run(key):
        g,s,i,m,b,h=key
        name=f'{g}-{s}-{i}-{2*m+b}-{h}.npz'
        with np.load(OUT/name) as z:
            x=z['trace']
        a=np.column_stack((x,data[key][:,:5],np.zeros((len(x),2))))
        base=ix.base.ROOT/f'data/local/research98/seed{s}'
        raw=subprocess.check_output([exe,base],input=a.tobytes())
        e=np.frombuffer(raw,np.uint8).reshape(11000,44)
        np.testing.assert_array_equal(x[:,39:45],e[:,13:19])
        np.savez_compressed(dest/name,events=e)
        return e[:,[2,3,25]].sum(0)
    with ThreadPoolExecutor(6) as pool:
        rows=list(pool.map(run,np.ndindex(*data.shape[:-2])))
    print(len(rows),np.sum(rows,axis=0))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
