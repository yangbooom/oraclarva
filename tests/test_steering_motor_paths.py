import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from steering_motor_paths import routes
from steering_motor_recall import contrast


def test_routes_keep_weakest_edge_and_exclude_brain():
    c={k:dict(winding_2023=k in 'ab',fast_sign=1,sign_tier='MEASURED_PUBLISHED') for k in 'abcd'}
    edges=[dict(pre=i,post=j,contacts_by_confidence=[n]) for i,j,n in
           [('a','b',6),('b','d',5),('a','c',1),('a','c',2),('c','d',4),('a','d',2)]]
    r=routes(c,edges,{'a':'left'},{'d':'right'})
    assert [(x['via'],x['minimum']) for x in r]==[('c',3),(None,2)]
    assert all(x['known'] and not x['same'] for x in r)


def test_recall_is_blank_corrected_signed_hz():
    y={}
    for s in ('1','2'):
        for a in ('A+','B+'):
            x=np.zeros((4000,1),dtype=np.uint8)
            y[s,a,'blank','A']=x
            y[s,a,'triangle','B']=x.copy()
    y['1','B+','blank','A'][1000]=1
    y['2','A+','triangle','B'][2999]=1
    y['2','B+','triangle','B'][3000]=1
    assert contrast(y,'triangle').item()==-.5
    y['1','A+','triangle','B'][999]=1
    with pytest.raises(AssertionError):
        contrast(y,'triangle')
