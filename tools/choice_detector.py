"""Cross the two descending pathways and check both detector endpoints."""
from choice_neural import DEST,ix,np,Path,subprocess,tempfile,ARMS


def classify(x):
    if x.shape[-2:]!=(4,20000):
        raise ValueError('expected original, LR, PDM, both')
    same=(x==x[...,3:4,:]).all(-1)
    return np.where(same[...,0],0,1+same[...,1].astype(int)+2*same[...,2])


def main(root):
    exe=root/'cross'
    native=ix.base.ROOT/'native'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off',*(native/f'{k}.cpp' for k in
        ('lif_core','mobile_cast','choice_detector')),'-o',exe],check=True)
    data=[]
    for s in range(6):
        base=ix.base.ROOT/f'data/local/research98/seed{s}'
        batch=[]
        for key in np.ndindex(2,2,2,2):
            with np.load(DEST/'neural'/('-'.join(map(str,(s,*key)))+'.npz')) as z:
                batch.append(z['events'][:,:,:7])
        a=np.stack(batch)
        arms=[]
        for i in (1,2):
            x=np.stack([np.concatenate((a[:,l,:,:2],a[:,p,:,4:5]),axis=-1)
                        for l,p in [(0,0),(i,0),(0,i),(i,i)]],axis=1)
            raw=subprocess.check_output([exe,base/'cast'],input=x.tobytes())
            y=np.frombuffer(raw,np.uint8).reshape(16,4,20000,2)
            np.testing.assert_array_equal(y[:,[0,3],:,0],a[:,[0,i],:,5]+2*a[:,[0,i],:,6])
            arms.append(y)
        data.append(arms)
    v=np.array(data).transpose(1,0,2,3,4,5)
    for i,arm in enumerate(ARMS[1:]):
        for j in (0,1):
            print(arm,j,np.bincount(classify(v[i,...,j]).ravel(),minlength=5))
    np.savez_compressed(DEST/'detector.npz',events=v)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
