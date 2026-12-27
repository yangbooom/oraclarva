import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from matched_retention import schedule

STATE=dict(odor_a=[2,1],odor_b=[5,4],sugar=[7,8])


@pytest.mark.parametrize('order',['AB','BA'])
def test_omission_and_rest_keep_draw_slots(order):
    for reward in ('A+','B+',None):
        r=schedule(STATE,order,reward)
        blank=schedule(STATE,order,rest=True)
        assert list(r['poisson_inputs'])==list(blank['poisson_inputs'])==sorted(STATE['odor_'+order[0].lower()])
        assert all(v==0 for v in blank['poisson_inputs'].values())
        for j,((rates,window),(rest,other)) in enumerate(zip(r['extra_inputs'],blank['extra_inputs'],strict=True)):
            assert list(rates)==list(rest) and window==other
            assert set(rest.values())=={0.}
            expected=150. if j==2 or reward==order[j]+'+' else 0.
            assert set(rates.values())=={expected}
        assert r['extra_inputs'][2][1]==(7000.,9000.)


def test_reject_reward_during_rest():
    with pytest.raises(ValueError):
        schedule(STATE,'AB','A+',rest=True)
