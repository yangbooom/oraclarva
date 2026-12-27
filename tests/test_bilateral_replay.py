import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from replay_bilateral import check_names
from score_bilateral_replay import score


def test_anatomical_pairs_reject_wrong_order():
    names=[f'a_{seg}_{side}_{m}' for seg in 'A1 A2 A3 A4 A5 A6 T1 T2 T3 A7'.split()
           for side in ('left','right') for m in range(23)]
    check_names(names)
    names[-1],names[-2]=names[-2],names[-1]
    with pytest.raises(ValueError):
        check_names(names)


def test_first_event_and_motor_counts_are_distinct_from_activation():
    x=np.zeros((40000,54))
    y=np.zeros((40000,24))
    x[100,45]=1
    y[101,14]=.001
    y[105,4:6]=3
    r=score(x,y)
    assert r['first']['control']==101 and r['first']['motor']==105
    assert r['first']['a1'] is None
    assert r['ms']['motor']==1 and r['motor_ms'][:2]==[1,1]
