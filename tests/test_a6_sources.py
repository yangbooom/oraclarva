from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from a6_sources import decompose
from recovery_lesion import remove_edge


def test_alignment_of_delayed_and_zero_delay_synapses():
    spikes=np.zeros((604,6),np.uint8)
    spikes[1,:5]=1
    counts=np.zeros(len(spikes))
    counts[1]=1
    external=np.zeros_like(counts)
    external[1]=1e-9
    v=decompose(counts,spikes,external)
    np.testing.assert_allclose(v[1],[.75*np.exp(-.2),0,0,0,0,0,5])
    np.testing.assert_allclose(v[2,1],9*np.exp(-.2))
    np.testing.assert_allclose(v[2,3:6],-20*np.exp(-.1))
    assert not v[:601,2].any()
    assert v[601,2]==pytest.approx(9*np.exp(-.2))


def test_reset_suppresses_two_steps_but_current_decays():
    spikes=np.zeros((8,6),np.uint8)
    spikes[1,5]=1
    counts=np.zeros(8)
    counts[2]=1
    v=decompose(counts,spikes,np.zeros(8))
    assert not v[2:4].any()
    assert v[4,0]==pytest.approx(.75*np.exp(-.6))


def test_only_one_recovery_edge_is_removed():
    edge='synapse 10 18 1.8e-09 excitatory 600\n'
    keep='synapse 0 18 1.8e-09 excitatory 0\n'
    assert remove_edge(keep+edge+'end')==keep+'end'
    for invalid in (keep,edge*2,edge.replace('600','601')):
        with pytest.raises(ValueError):
            remove_edge(invalid)
