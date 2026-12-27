"""Separate odor-dependent divergence from reinforcement-dependent heading."""
from choice_transfer import MOTION,A,SOURCE,ORDERS,np,assess


def ticks(x,y):
    def first(mask):
        hit=np.flatnonzero(mask)
        return int(hit[0]) if len(hit) else -1
    diff=(x[:,:39]-y[:,:39]).reshape(-1,13,3)
    lat=diff[:,:,1]*1e6
    return first((diff!=0).any((1,2))),first(abs(lat[:,0])>=1),first(abs(lat.mean(1))>=1)


if __name__=='__main__':
    with np.load(MOTION/'choice.npz') as z:
        panel=z['panel']
    out=np.empty((2,6,2,2,2,3),int)
    for m,s,i,b,j in np.ndindex(2,6,2,2,2):
        pair=[]
        for a in range(2):
            path=MOTION/f'{s}-{i}-{b}-{a}-{j}.npz' if m else (A,SOURCE)[a]/f"{s}-{ORDERS[i]}-{'AB'[b]}+-{2*j-1}.npz"
            with np.load(path) as z:
                pair.append(z['trace'])
        out[m,s,i,b,j]=ticks(*pair)
    for y,t in zip(panel,out):
        head=y[...,0]
        first=np.where(head<0,20000,head).min(3)
        reached=first<20000
        for col in np.moveaxis(t,-1,0):
            valid=col>=0
            print(valid.sum(),np.median(col[valid]),(valid&reached&(col<=first)).sum(),reached.sum())
        v=np.array(assess(y[...,6])['seed'])
        common=(v[:,0]-v[:,1])/2
        specific=v.mean(1)
        print(common.mean(),specific.mean(),(abs(specific)>abs(common)).sum(),specific.round(1))
    np.savez_compressed(MOTION/'divergence.npz',ticks=out)
