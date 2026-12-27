"""Regression check against archived training trajectories, not a held-out test."""
from pathlib import Path
import sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from restart_replay import run,DEST
from restart_probe import OUT


@pytest.mark.skipif(not (OUT.exists() and DEST.exists()),reason='local matched data unavailable')
def test_four_histories(tmp_path):
    rows=run(tmp_path)
    assert len(rows)==16
    for o,g,p,f,events in rows:
        assert (2176 in events)==(f==1)
        assert (4409 in events)==(p==0)
        late=any(13000<=t<16000 for t in events)
        assert late==(g=='B+' or f==0 or (o=='BA' and p==0))
