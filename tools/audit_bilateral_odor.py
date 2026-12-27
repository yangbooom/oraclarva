"""Estimate spatial versus history-dependent differences from archived concentrations."""
from pathlib import Path
import numpy as np
from audit_movement_exposure import concentrations,adaptation_drive

ROOT=Path(__file__).resolve().parents[1]/'data/local'
RUN=ROOT/'l1em_public_connectome/runs/control/mujoco_v1'


def main():
    for o in 'AB':
        rows=[]
        for s in range(6):
            width=float((ROOT/f'research98/seed{s}/body.params').read_text().split()[21])/1000
            for k in (-1,1):
                path=RUN/f'indexed_memory98/intact/learning_off/seed{s}/A+{o}_{k}.npz'
                with np.load(path) as z:
                    x=z['trace']
                c=concentrations(x,k,width)
                for slot in (1,2):
                    for g in ('A+','B+'):
                        with np.load(RUN/f'naive_ms98/{s}-{slot}-{g}-{o}-{k}.npz') as z:
                            np.testing.assert_array_equal(c,z['concentration'])
                d=adaptation_drive(c)
                y=np.r_[0.,x[:-1,1]]
                direction=x[:-1,3:5]-x[:-1,:2]
                cosine=np.r_[1.,direction[:,0]/np.linalg.norm(direction,axis=1)]
                raw=.5+k*5000*(y[:,None]+width*cosine[:,None]*np.array([-1,1]))
                np.testing.assert_allclose(c,np.clip(raw,0,1),atol=1e-12,rtol=0)
                np.testing.assert_allclose(np.diff(raw,axis=1)[:,0],k*10000*width*cosine,atol=1e-12,rtol=0)
                if d[0].any():
                    raise ValueError('unexpected initial response')
                spatial=c[:,1]-c[:,0]
                diff=d[:,1]-d[:,0]
                dynamic=np.abs(diff)>1e-10
                nonzero=np.abs(spatial)>1e-10
                interior=((c>0)&(c<1)).all(1)
                rows.append(np.array([nonzero,dynamic,nonzero&dynamic,(spatial*diff<0)&nonzero&dynamic,
                                      ~nonzero&dynamic,interior,interior&dynamic,
                                      (np.abs(y)<.0775/5000)&(np.abs(cosine-1)<1e-10)]).sum(1))
        out=np.sum(rows,0)
        print(o,out,'fraction opposite where both nonzero',out[3]/out[2])


if __name__=='__main__':
    main()
