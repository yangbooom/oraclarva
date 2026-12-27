"""Read only saved substep contact velocities, with no slip threshold."""
import numpy as np
from contact_slip import SOURCE, DEST, OUT, NAME


def report(name, archive):
    with np.load(OUT/(name+'.npz')) as data, np.load(archive/NAME) as z:
        trace = z['trace']
        slip = data['slip'].reshape(-1,13,5)
    xy = trace[:,:39].reshape(-1,13,3)[:,:,:2].mean(axis=1)*1e3
    print(name, 'center mm',xy[-1]-xy[0], 'center path mm',np.linalg.norm(np.diff(xy,axis=0),axis=1).sum())
    for label, sub in [('all',slip),('head 0-3',slip[:,:4]),('trunk 4-9',slip[:,4:10]),('tail 10-12',slip[:,10:])]:
        w, vx, vy, f, l = sub.transpose(2,0,1)
        speed = np.hypot(vx,vy)
        def mean(a):
            return np.sum(w*a)/w.sum()
        print(label, 'mean N nN, loaded proportion, speed, f+, f-, abs transverse, vx, vy, mean loaded path mm',
              np.round([w.sum()/len(w),(w>0).mean(),mean(speed),mean(np.maximum(f,0)),
                        mean(np.maximum(-f,0)),mean(abs(l)),mean(vx),mean(vy),
                        np.sum(speed*(w>0))*.0001/w.shape[1]],6))
    w = slip[:,:,0]
    vy = slip[:,:,2]
    print('world Y positive/negative contributions um/s', [1000*np.sum(w*np.maximum(0., sign*vy))/w.sum() for sign in (1,-1)])
    print('normal impulse fraction in local rearward contacts',w[slip[:,:,3]<0].sum()/w.sum())


if __name__ == '__main__':
    for name, archive in [('step',SOURCE),('boundary',DEST)]:
        report(name,archive)
