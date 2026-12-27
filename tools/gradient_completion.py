"""Stored balanced recall. Separate gradient-averaged propulsion from signed choice."""
from balanced_motion import OUT,np,json,assess
from square_completion import classify
from score_square_body import measure,contrast
from square_body import OUT as SQUARE


def read():
    x=np.empty((2,6,2,2,2,2,2,7))
    for key in np.ndindex(x.shape[:6]):
        with np.load(OUT/('-'.join(map(str,key))+'.npz')) as z:
            trace=z['trace']
            assert z['gy']==5000*(2*key[-1]-1)
        for w,(a,b) in enumerate(((0,20000),(1000,11000))):
            r=trace[a:b]
            p=trace[:b,:39].reshape(-1,13,3)[:,:,:2]*1e6
            start=max(0,a-1)
            axis=p[start,6]-p[start,12]
            axis/=np.linalg.norm(axis)
            delta=p[-1]-p[start]
            counts=classify(r)[:4]
            y=p[-1,:,1].mean()-(p[start,:,1].mean() if a else 0)
            dist=delta[6:].mean(0)@axis
            if w:
                np.testing.assert_allclose(dist,measure(trace[:b])[0],atol=1e-8)
            x[key+(w,)]=[*counts,y,dist,r[:,44].sum()]
    np.testing.assert_allclose(x[...,0,4],np.load(OUT/'center.npy'),rtol=0,atol=1e-8)
    return x


def report(a,b):
    return (int((a*b>0).sum()),int((a!=0).sum()))


def main():
    data=read()
    ref=json.loads((OUT/'score.json').read_text())
    sq=contrast(np.load(SQUARE/'metrics.npy'))[0].transpose(1,0,2,3)
    print('square',report(sq[...,3],sq[...,0]))
    for w in range(2):
        x=data[...,w,:]
        print('window',w,'totals',x[...,:4].sum((1,2,3,4,5)))
        mirror=np.array([[1,-1],[-1,1]])[:,None,:,None]
        paired=x[:,:,:,0]-x[:,:,:,1]
        mean=paired.mean((2,4))*mirror
        signed=(paired[...,1,:]-paired[...,0,:]).mean(2)*mirror
        if not w:
            for m in (0,1):
                np.testing.assert_allclose(signed[m,...,4],ref['arms'][m]['seed'],atol=1e-8)
        y=signed[...,4]
        print('means start,complete,miss,censor,progress,A6',np.round(mean.mean(1)[...,[0,1,2,3,5,6]],3))
        print('signed means',signed.mean(1).round(3))
        for k in (0,1,6):
            v=mean[...,k]
            print('metric',k,'averaged vs rear,center; signed vs center',report(v,mean[...,5]),report(v,y),report(signed[...,k],y),
                  'same as square count',report(v,sq[...,3]),'both nonzero',np.count_nonzero(v*sq[...,3]))
        print('signed zero cases',np.count_nonzero(signed[...,1]==0),np.max(abs(y[signed[...,1]==0])), 'positive completions', (signed[...,1]>0).sum(), 'positive Y',(y>0).sum())
        print('zero complete max Y',np.max(abs(y[mean[...,1]==0])),'joint',[(v>0).all((0,2)).sum() for v in (mean[...,0],mean[...,1],mean[...,5],y)])
        print('same count per mirrored test',[(np.count_nonzero(paired[...,k]==0),np.count_nonzero((paired[...,k]==0)&(abs(paired[...,4])>1))) for k in (0,1)])
if __name__=='__main__':
    main()
