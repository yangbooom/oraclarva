from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_threshold_paths import split,restore_shared


def test_separate_common_and_specific():
    d=np.zeros((6,2,2))
    d[:,0]=[7,2]
    d[:,1]=[3,-2]
    x=split(d)
    np.testing.assert_allclose(x['common_abs'],[30,0])
    np.testing.assert_allclose(x['specific_abs'],[12,12])


def test_restore_common_only():
    initial=np.array([[10.,-8.,0.]])
    w=np.array([[[5.,-4.,0.]],[[3.,-6.,0.]]])
    np.testing.assert_array_equal(restore_shared(initial,w),[[[10,-6,0]],[[8,-8,0]]])
    with pytest.raises(ValueError):
        restore_shared(initial,-w)


def test_blank_subtraction_preserves_odor_interaction():
    from score_threshold_paths import summarize
    x=np.zeros((6,2,2,2,2,4,8))
    x[:,:,0,0,:,:2,0]=7
    x[:,:,0,1,:,:2,0]=3
    x[:,:,0,:,:,2,0]=5
    r=summarize(x)
    assert r['net']['common_abs'][0]==0
    assert r['net']['specific_abs'][0]==r['frozen']['specific_abs'][0]==12


def test_signed_afferents_before_absolute_aggregation():
    from score_threshold_afferents import project
    counts=np.zeros((2,6,2,2,2,2,3,84))
    weights=np.ones((6,84))
    weights[:,1]=-1
    relay=np.arange(84)<16
    counts[:,:,:,0,0,:,:2,0]=4
    counts[:,:,:,0,0,:,:2,1]=3
    counts[:,:,:,0,1,:,:2,16]=1
    counts[:,:,:,1,:,:,2,18]=2
    x=project(counts,weights,relay)
    np.testing.assert_array_equal(x['relay'][0,0],[1,0])
    np.testing.assert_array_equal(x['all'][1,1],[3,3])


def test_cut_br_affects_only_two_efferents():
    from threshold_paths import cut_br
    from oraclarva.brain_sim import BrainNetwork
    from scipy.sparse import csr_matrix
    ids=list(map(str,range(604)))
    ids[603]='5745929'
    c=csr_matrix(([16,14,4,2],([603,603,603,0],[1,2,3,1])),shape=(604,604))
    n=BrainNetwork(ids,np.ones(604),c*2.,c)
    cut=cut_br(n,np.array([1,2]))
    assert n.weights.nnz==4 and cut.weights.nnz==2
    assert cut.weights[603,3]==8 and cut.weights[0,1]==4
    assert cut.contacts is n.contacts
