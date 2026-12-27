from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from balanced_valence import ARMS,ORDERS,schedule,score


def test_same_random_slots():
    st=dict(odor_a=[11],odor_b=[12],sugar=range(4),punish=range(4,10))
    for order in ORDERS:
        for arm in ARMS:
            z=schedule(st,order,arm)
            for odor,(rates,window) in zip(order,z['extra_inputs'][:2]):
                assert list(rates)==list(range(10))
                n=4 if arm=='sugar'+odor else 6 if arm=='punish'+odor else 0
                assert sum(rates.values())==150*n


def test_reciprocal_sign_and_blank():
    y=np.zeros((6,2,5,3,5))
    y[:,:,1,0]=1
    y[:,:,2,1]=2
    y[:,:,3,0]=-3
    y[:,:,4,1]=-4
    y+=np.arange(5)[None,None,:,None,None]*10
    np.testing.assert_array_equal(score(y)[0,:,:,0],[[1,2],[3,4]])
