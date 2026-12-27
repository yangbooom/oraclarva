import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from score_forward_cross import report,split


def test_partial_wave_and_window():
    x=np.zeros((20000,46))
    x[[12999,16000],44]=1
    assert report(x) is None
    x[13000,44]=1
    x[13001,43]=1
    x[12999,42]=1
    assert report(x)==[13000,13001]


def test_interaction_sign():
    v={('B+','B+'):8,('B+','omit'):6,('omit','B+'):7,('omit','omit'):2}
    assert split(v)==dict(total=6,reverse_loss=2,forward_gain=5,interaction=-3)
