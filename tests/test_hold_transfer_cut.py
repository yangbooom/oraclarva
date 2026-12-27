import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from hold_transfer_cut import cut,events


def test_remove_exact_copy_edges_only():
    edges=''.join(f'synapse {i} {i-16} 2e-08 excitatory 100\n' for i in range(29,45))
    keep='synapse 13 13 3e-09 excitatory 10\n'
    assert cut(keep+edges)==keep
    with pytest.raises(ValueError):
        cut(edges+edges)
    with pytest.raises(ValueError):
        cut(edges.replace('100','99',1))


def test_fixed_reference_side_and_wave_clock():
    xy=np.zeros((1500,13,2))
    xy[:,:,0]=np.arange(13)[::-1]
    xy[301:,0,1]=3
    xy[800:,9,1]=3
    other=xy.copy()
    other[:,:,1]*=-1
    waves=[np.array([3100+i*500]) for i in range(5)]
    null=[np.array([]) for _ in range(5)]
    row,=events(xy,[3000],waves,other,null)
    assert row['wave'] and not row['cut_wave']
    assert row['delta']==pytest.approx(90.)


def test_cycle_order_and_complete_sweep_gaps():
    from count_post_sweep import cycles,classify
    spikes=[np.arange(0,501,100)]+[np.arange(j,500,100) for j in (10,20,30,40,50)]
    blocks=list(cycles(spikes))
    assert len(blocks)==5
    assert classify(blocks,[(100,200)])==dict(control=2,overlap=1,first=1,second=1)
    spikes[3]=np.insert(spikes[3],1,35)
    assert list(cycles(spikes))==blocks[1:]
