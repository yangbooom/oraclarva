from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from retention_propulsion import contrast


def test_signed_sugar_deltas():
    from score_retention_motion import score
    x=np.random.default_rng(92).normal(size=(6,2,2,2,2,2,2))
    expected=score(x,np.zeros((6,2,4)))['seed']
    signed=(x[:,:,:,:,0]-x[:,:,:,:,1])*np.array([-1,1])[:,None]
    np.testing.assert_allclose(contrast(signed),expected,atol=1e-12)


def test_rigid_rotation_and_translation():
    from retention_propulsion import lateral
    x=np.zeros((2,13,3))
    x[0,:,0]=np.arange(12,-1,-1)*1e-6
    x[1,:,1]=x[0,:,0]+2e-6
    np.testing.assert_allclose(lateral(x.reshape(2,39),1),[2,6,0],atol=1e-12)
    x[1,0,1]+=13e-6
    np.testing.assert_allclose(lateral(x.reshape(2,39),-1),[-2,-6,-1],atol=1e-12)
