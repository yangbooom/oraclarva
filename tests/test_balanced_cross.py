from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_balanced_cross import effects


def test_balanced_main_and_interaction():
    u=np.array([-1,1]*3)
    x=u[:,None]+2*u+3*u[:,None]*u+100
    np.testing.assert_allclose(effects(x),[1,4,9])
    np.testing.assert_array_equal(effects(np.zeros((6,6))),0)
    with pytest.raises(ValueError):
        effects(x[:5])


def test_dan_swap_preserves_all_targets_and_host():
    from acquisition_dan import hybrid
    from scipy.sparse import csr_matrix
    from oraclarva.brain_sim import BrainNetwork
    host = BrainNetwork(['a','b'], np.array([1,-1]), csr_matrix([[1,2],[-3,0]]))
    donor = BrainNetwork(host.skids, -host.signs, -host.weights)
    mask = np.array([True,False])
    swapped = hybrid(host,donor,mask)
    np.testing.assert_array_equal(swapped.signs, [-1,-1])
    np.testing.assert_array_equal(swapped.weights.toarray(), [[-1,-2],[-3,0]])
    np.testing.assert_array_equal(host.weights.toarray(), [[1,2],[-3,0]])
    donor.weights.data[0] *= 2
    with pytest.raises(AssertionError):
        hybrid(host,donor,mask)


def test_dan_residual_scale_and_diagonal():
    from score_acquisition_dan import residual
    base = np.random.default_rng(0).normal(size=(6,6,2,2,4,3))
    idx = np.arange(6)
    null = np.broadcast_to(base[idx,idx], base.shape)
    np.testing.assert_allclose(residual(base, null, [1]), [1,1])
    np.testing.assert_array_equal(residual(base, base, [1]), [0,0])
    with pytest.raises(AssertionError):
        residual(base, base+1, [1])
