import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from check_native_touch import measure, touch_inputs


def test_displacements_and_complete_recovery_wave():
    trace = np.zeros((40000, 46))
    trace[:, :39:3] = -np.arange(13) * .0001
    trace[12000:, 0:39:3] -= .0001
    trace[22000:, 0:39:3] += .0003
    trace[[22500, 27500], 43] = 1
    for k in range(4):
        trace[23000+k*500, 42-k] = 1
    result = measure(trace)
    assert result["backup_um"] == pytest.approx(-100)
    assert result["resume_um"] == pytest.approx(300)
    assert result["cycles"] == [(22.5, 27.5)]
    with pytest.raises(ValueError):
        measure(trace[:-1])


def test_timing_separates_nerve_cord_pulse_from_brain_input():
    cfg = touch_inputs({"touch_at":12., "touch_s":.5, "touch_hz":150.},
                       {"touch_duration_s":.002, "touch_current_a":4e-9})
    assert cfg == (12000, 12500, 150., 12002, 4e-9)


def test_fixed_axis_and_anatomical_projection_are_distinct():
    from check_native_touch import recovery_projection
    trace = np.zeros((40000, 46))
    trace[:, :39:3] = -np.arange(13) * .0001
    trace[21999:, :39:3] *= -1
    trace[22000:, :39:3] -= .00015
    assert recovery_projection(trace) == pytest.approx(150)
    assert measure(trace)["resume_um"] == pytest.approx(-150)


def test_touch_draw_control_keeps_strict_thresholds():
    from score_touch_sham import score
    rows = [dict(seed=s,pair=[-21,20],sham=[-20,21],deleted=[-21,21]) for s in range(6)]
    result = score(rows)
    assert result['support'] and result['changed']==list(range(6))
    assert result['backup']==[6,0,6] and result['recovery']==[0,0,6]
    rows[0]['pair'] = [100,30]
    assert not score(rows)['support']
    with pytest.raises(ValueError):
        score(rows[:-1])
