from copy import deepcopy
import pytest
from tools.summarize_mobile_phases import breakdown, PHASES


def test_phase_totals_and_invalid_boundaries():
    def sample(n):
        return dict(stage_s=[n*.01]*4+[n*.9],body=dict(substeps=n*10000,
            step1_us=n*100000, step2_us=n*700000, passive_us=n*20000, normals_us=n*10000,
            step2_phases_us={k:n*100000 for k in PHASES}))
    source = dict(specialized=True,actuation=True,cumulative_profile=[sample(18),sample(38)],
                  decoupled_60hz_host=dict(wall_ns=38000000000))
    result = breakdown(source)
    assert sum(result["wall_percent"].values())==pytest.approx(100)
    assert result["probe_s"]["actuation"]==pytest.approx(2.)
    for change in ({"substeps":123},{"step2_us":10},{"step1_us":float("nan")}):
        bad = deepcopy(source)
        bad["cumulative_profile"][1]["body"].update(change)
        with pytest.raises(ValueError):
            breakdown(bad)
