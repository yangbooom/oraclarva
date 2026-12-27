import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from replay_a1_sensor import pair


def test_a2_window_and_history_do_not_use_later_spikes():
    events=np.zeros((12000,4))
    events[[1000,6008,11016],0]=1
    events[[1572,6580,11588],1]=1
    events[[1272,5680,8000,11100],2]=1
    rows=pair(events)
    assert [r['hit'] for r in rows]==[True,True,False]
    assert [r['last_gap'] for r in rows]==[None,5008,5008]
