"""Transfer only the matched dVNC streams into a shared pre-cut motor state."""
from choice_forward import OUT,DEST,ix,np,tempfile,Path,subprocess,ThreadPoolExecutor,read


def main(root):
    exe=ix.base.build(root,driver='choice_forward_motor')
    rows=np.load(DEST/'axial_prefix.npy')
    def run(row):
        arm,s,i,b,a,j,_,t=row[:8]
        key=s,i,b,a,j
        with np.load(OUT/('-'.join(map(str,row[:6]))+'.npz')) as z:
            cut=int(z['cut'])
            streams=z['events'][...,3].reshape(8,-1).T
        old,_=read(key,'original')
        with np.load(DEST/'neural'/('-'.join(map(str,key))+'.npz')) as z:
            ref=z['events'][0,:t+1,:5]
        x=np.zeros((t+1,59))
        x[:,:46]=old[:t+1]
        x[:,46:51]=ref
        x[cut:,51:]=streams
        base=ix.base.ROOT/f'data/local/research98/seed{s}'
        raw=subprocess.check_output([exe,base,str(cut),str(t+1),str(4*b+2*a)],input=x.tobytes())
        v=np.fromstring(raw.decode(),sep=' ')
        assert len(v)==3 and np.isfinite(v).all()
        if row[9]: assert v[2]==t
        return v
    with ThreadPoolExecutor(6) as pool:
        data=np.stack(list(pool.map(run,rows)))
    np.savez_compressed(OUT/'motor.npz',rows=rows,data=data)
    for arm in range(2):
        mask=rows[:,0]==arm
        per=np.stack([data[mask&(rows[:,1]==s),:2].mean(0) for s in range(5)])
        print(arm,per,(per[:,1]>per[:,0]).sum(),(data[mask,1]>data[mask,0]).sum())


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
