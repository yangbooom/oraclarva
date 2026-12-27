import sys
from pathlib import Path
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_matched_retention import summarize,PHASES,NAMES


def panel():
    return np.zeros((6,2,2,len(PHASES),2,len(NAMES)))


def test_pairing_order_and_sugar_specificity():
    x=panel()
    x[:,:,0,:,:,0]=10
    x[:,:,1,:,:,0]=10
    for phase,value in [('trained',3),('retained',2),('rest',2),('AB',1),('BA',0),
                        ('AB_retrained',2),('BA_retrained',4),('AB_no_sugar',2),('BA_no_sugar',4)]:
        for j in range(2):
            x[:,0,j,PHASES.index(phase),j,0]+=value*2
    report=summarize(x)
    for v in report.values():
        assert v['both']['tests']['trained']['mean']==3
        assert v['both']['tests']['gain']['mean']==2.5
        assert not v['both']['sugar']['passed']
        assert v['AB']['scores'][0]['omission']==1
        assert v['BA']['scores'][0]['omission']==0


def test_reject_missing_seed_and_nonidentical_naive():
    x=panel()
    with pytest.raises(ValueError):
        summarize(x[:-1])
    x[0,0,1,0,0,0]=1
    with pytest.raises(AssertionError):
        summarize(x)
