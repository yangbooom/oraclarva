import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from t1_branches import score,pack
from score_matched_a import contrasts


def test_branch_inputs():
    x=np.zeros((2,20000,5))
    x[1,9]=np.arange(1,6)
    assert pack(x,0,1,0)[9].tolist()==[0,0,0,0,5,0]
    assert pack(x,1,0,1)[9].tolist()==[1,2,3,4,0,5]
    x[1,0,0]=.5
    with pytest.raises(ValueError):
        pack(x,0,0,0)


def test_branch_minimum():
    y=np.zeros((2,2,2))
    y[:,1]=10
    assert score(y)['cast']['supported']
    y[0,1,0]=5
    assert not score(y)['cast']['supported']


def test_reward_specificity_joint_and_balanced():
    a={k:np.zeros((6,2)) for k in ('A+','B+','omit')}
    b={k:v.copy() for k,v in a.items()}
    a['A+'][1:,0]=4
    b['B+'][:-1,1]=6
    r=contrasts(a,b)
    assert r['joint']==4 and not r['supported']
    assert r['A']['positive']==r['B']['positive']==5
    assert r['sum']['seed']==[3,5,5,5,5,2]
    a['A+'][0,0]=4
    assert contrasts(a,b)['supported']
    a['omit'][1,1]=np.nan
    with pytest.raises(ValueError):
        contrasts(a,b)


def test_canonical_changes_only_order_within_each_side():
    from verify_matched_channels import canonical
    def payload(left,right):
        return b'OLORN001'+bytes(36)+np.array([3,*left,3,*right],dtype='<u4').tobytes()+b'rest'
    assert canonical(payload([8,1,2],[6,5,4]))==payload([1,2,8],[4,5,6])
    with pytest.raises(ValueError):
        canonical(payload([1,1,2],[4,5,6]))
