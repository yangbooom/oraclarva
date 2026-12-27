from pathlib import Path
import sys

import numpy as np
import pytest
from scipy.sparse import csr_matrix

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from indexed_signal import base, restore
from oraclarva.brain_sim import BrainNetwork


def test_graph_reconstruction_checks_seed_and_signed_weights(tmp_path):
    net = BrainNetwork(['a','b'],np.array([1,-1]),csr_matrix([[0.,4.],[-3.,0.]]))
    path = tmp_path/'brain'
    base.export_graph(path,net,120.,6.,3)
    recovered=restore(path,net,3)
    np.testing.assert_array_equal(recovered.weights.toarray(),net.weights.toarray())
    with pytest.raises(ValueError):
        restore(path,net,4)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError):
        restore(path,net,3)


def test_exposure_is_same_for_both_trajectory_formats():
    from audit_movement_exposure import concentrations
    trace=np.zeros((20000,46))
    trace[:,3]=1e-4
    trace[0,1]=trace[0,4]=1e-4
    c=concentrations(trace,1,84.5e-6)
    np.testing.assert_allclose(c[0],[.0775,.9225])
    np.testing.assert_allclose(c[1],[.5775,1.])
    np.testing.assert_array_equal(c,concentrations(np.pad(trace,((0,0),(0,7))),1,84.5e-6))
    with pytest.raises(ValueError):
        concentrations(trace[:,:45],1,84.5e-6)
