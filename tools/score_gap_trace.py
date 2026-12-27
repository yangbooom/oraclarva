"""Pre-odor-offset fraction of realized depression, conditional on the realized trajectory."""
from gap_trace import OUT,ORDERS,BOUNDS,np


def read(root=OUT):
    data=np.empty((6,2,3,3,6,9))
    for s,j,e in np.ndindex(6,2,3):
        with np.load(root/f'{s}-{ORDERS[j]}-{e}.npz') as z:
            np.testing.assert_array_equal(z['bounds'],BOUNDS)
            data[s,j,e]=z['stats']
    assert np.isfinite(data).all() and data.min()>=0
    assert (data[...,8]<=data[...,7]+1e-9).all()
    return data


def fractions(data):
    d=data[:,:,:2,:,2:,7:9].sum((2,3,4))
    return np.divide(d[...,1],d[...,0],out=np.full_like(d[...,0],np.nan),where=d[...,0]>0)


if __name__=='__main__':
    x=read()
    f=fractions(x)
    print('fraction',f.round(4),'joint',np.sum((f>=.5).all(1)))
    for j in range(2):
        y=x[:,j,:2].mean((0,1))
        print(ORDERS[j],'loss',y[:,:,7].sum(0),'old',y[:,:,8].sum(0),
              'active ms',y[:,:,3].sum(0)/10,'traces',y[:,2,:2].mean(0))
    print('omitted loss',x[:,:,2,:,:,7].sum())
