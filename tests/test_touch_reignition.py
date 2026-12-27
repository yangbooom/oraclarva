import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from touch_reignition import lesion
from score_reignition import backward


def test_single_synapse_only():
    edge = 'synapse 11 2 1.8e-09 excitatory 2000\n'
    other = 'synapse 11 20 1.8e-09 excitatory 2000\n'
    assert lesion(edge+other)==other
    for bad in (other,edge+edge,edge.replace('2000','200')):
        with pytest.raises(ValueError):
            lesion(bad)


def test_reverse_waves_reject_repeats_and_out_of_order():
    e = np.zeros((12040,344),np.uint8)
    for start in [11990,12000,12010,12020,12030]:
        for i in range(6):
            e[start+i,25+i] = 1
    e[12017,30] = 1
    e[[12022,12023]] = e[[12023,12022]]
    assert backward(e)==[list(range(12000,12006)),list(range(12030,12036))]


def test_interleaved_waves_are_only_descriptive():
    from reignition_timing import ranks
    e = np.zeros((18000,344),np.uint8)
    for start in (12006,14022):
        for i in range(6):
            e[start+592*i,25+i]=1
    assert backward(e)==[]
    chains=ranks(e)
    assert len(chains)==2
    assert np.all(np.diff(chains,axis=1)==592)
    e[12006,25]=0
    assert ranks(e) is None


def test_motion_uses_original_stimulus_axis():
    from reignition_motion import partition
    x = np.zeros((37000,46))
    x[:,0] = 1e-3
    y = x.copy()
    y[14000:,1:39:3] += 100e-6
    y[15000:,:39:3] += 30e-6
    parts = partition(x,y,[12003,14000],[14966,16980])
    np.testing.assert_allclose(parts['delta'],[0,0,-30,0,0],atol=1e-9)
