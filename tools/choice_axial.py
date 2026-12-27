"""Factorial for the first motor output difference on identical poses."""
from choice_neural import ARMS,read,DEST,ix,np,tempfile,Path,subprocess
from choice_motor_time import first
from concurrent.futures import ThreadPoolExecutor


def main(root):
    exe=ix.base.build(root,driver='choice_axial')
    with np.load(DEST/'detector.npz') as z:
        v=z['events']
    motor=first(v[:,:,:,0,:,1]!=v[:,:,:,3,:,1]).reshape(2,6,2,2,2,2)
    with np.load(DEST/'recast.npz') as z:
        detector,y=np.moveaxis(z['moments'][...,:2],-1,0)
    keys=np.argwhere((y<detector)&(y<motor))
    def run(row):
        i,*key=row
        old,_=read(key,ARMS[0])
        cut,_=read(key,ARMS[i+1])
        end=int(first((old[:,:39]!=cut[:,:39]).any(1)))+1
        with np.load(DEST/'neural'/('-'.join(map(str,key))+'.npz')) as z:
            a,b=z['events'][[0,i+1],:end,:5]
        start=int(first((a!=b).any(1)))
        assert start<end<=20000
        data=np.column_stack((old[:end],a,b))
        base=ix.base.ROOT/f'data/local/research98/seed{key[0]}'
        raw=subprocess.check_output([exe,base,str(start),str(end)],input=data.tobytes())
        result=list(map(int,raw.split()))
        assert len(result)==8 and start<=result[0]<end
        return [*row,end-1,*result]
    with ThreadPoolExecutor(6) as pool:
        result=np.array(list(pool.map(run,keys)))
    np.save(DEST/'axial_prefix.npy',result)
    for i in range(2):
        r=result[result[:,0]==i]
        print(i,len(r),r[:,8:].sum(0),np.unique(r[:,6]-r[:,7],return_counts=True))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
