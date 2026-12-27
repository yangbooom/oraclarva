import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from native_retention_panel import summarize,STAGES,product


def test_all_stages_and_training_conditions_required():
    rows=[dict(seed=s,order=o,group=g,evolved=True,stages={k:dict(exact=True) for k in STAGES})
          for s,o,g in product(range(6),('AB','BA'),('A+','B+'))]
    assert sum(summarize(rows).values())==288
    rows[2]['stages']['retained']['exact']=False
    assert summarize(rows)['retained']==23
    with pytest.raises(ValueError):
        summarize(rows[:-1]+[rows[0]])
    rows[3]['evolved']=False
    with pytest.raises(ValueError):
        summarize(rows)
