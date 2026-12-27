import sys
from pathlib import Path
import numpy as np
import pytest
from scipy.sparse import csr_matrix
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from relay_cross import crossed,ablate,IDS


def test_counterfactual_preserves_source_and_other_outputs():
    a,b=IDS
    w=csr_matrix(([1.,2.,-3.,4.],([a,a,b,17],[1,2,2,2])),shape=(3000,3000))
    alt=crossed(w,[a])
    assert alt[a,1]==-1 and alt[a,2]==-2 and (w!=alt).nnz==2
    assert (w!=crossed(alt,[a])).nnz==0
    cut,n=ablate(w,[2])
    assert n==2 and cut[a,1]==1 and cut[17,2]==4 and cut.nnz==2
    assert w[a,2]==2 and w[b,2]==-3
    with pytest.raises(ValueError):
        crossed(w,[a,a])
    w[a,1]=-1
    with pytest.raises(ValueError):
        crossed(w,[a])


def test_training_order_mirror_contrast():
    from check_relay_movement import contrast
    y={(s,l,g,k): 100*s+10*l+(l if g=='B+' else -l)*k
       for s in range(6) for l in (1,2) for g in ('A+','B+') for k in (-1,1)}
    y[0,2,'B+',1]+=7
    expected=np.full((6,2),6)
    expected[0,0]+=7
    np.testing.assert_array_equal(contrast(y),expected)


def test_feedback_decomposition_is_reciprocal():
    from relay_feedback import decompose
    m=np.array([[[1,2],[5,2]],[[3,7],[9,7]]])
    x=decompose(m)
    np.testing.assert_array_equal(x,[[8,5],[5,0],[3,5],[2,0]])
    np.testing.assert_array_equal(decompose(m[::-1,::-1])[:3],-x[:3])
