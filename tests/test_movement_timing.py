from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from movement_timing import compare


def test_first_change_by_channel_and_euclidean_distance():
    a = np.zeros((20000, 53))
    b = a.copy()
    b[0, 50] = 1
    b[5, 38] = 1e-14
    b[8, 36:38] = .8e-6
    b[11, 44] = 1
    a[13, 51] = b[13, 52] = 1
    a[13, 45] = b[13, 45] = 1
    assert compare(a, b) == dict(xyz=5, micron=8, wave=11, cast=13, left=None,
                                 right=None, mdn=None, forward=None, pdm=0)


def test_unchanged_and_truncated():
    a = np.zeros((20000, 53))
    assert all(v is None for v in compare(a, a).values())
    with pytest.raises(ValueError):
        compare(a[:-1], a)


def test_precedence_excludes_ties_and_absent_motion():
    from movement_timing import summarize
    a = np.zeros((20000, 53))
    rows = [dict(seed=s, sign=k, **compare(a, a)) for s in range(6) for k in (-1, 1)]
    rows[0].update(xyz=7, cast=7)
    rows[1].update(xyz=3)
    rows[2].update(xyz=2, cast=3)
    rows[3].update(xyz=1)
    assert summarize(rows)['xyz'] == dict(observed=4, median_ms=2.5, before_cast=3, both_signs=1)
    with pytest.raises(ValueError):
        summarize(rows[:-1] + [rows[0]])


def test_all_backgrounds_required_for_single_input_attribution():
    from motor_prefix import classify
    for i, label in enumerate(('steer', 'mdn', 'forward', 'pdm')):
        masks = [1 if m & (1 << i) else 2 for m in range(16)]
        assert classify(masks) == label
        masks[6] = 3
        assert classify(masks) == 'mixed'
    with pytest.raises(ValueError):
        classify([0]*16)


def test_separate_pdm_branches_and_interaction():
    from hjk_prefix import driver
    for j,label in enumerate(('steer','mdn','forward','pdm_cast','pdm_sez')):
        masks=[1 if m&(1<<j) else 2 for m in range(32)]
        assert driver(masks)==label
        masks[2]=3
        assert driver(masks)=='mixed'
    assert driver([1 if m&24 else 2 for m in range(32)])=='mixed'
    with pytest.raises(ValueError):
        driver([0]*32)


def test_mirror_timing_keeps_no_turn_and_ties_separate():
    from hjk_mirror_prefix import timing,first
    assert first([False,True,True])==1
    assert first([False,False]) is None
    assert timing(None,5)==timing(-1,5)=='absent'
    assert timing(0,0)=='same'
    assert timing(0,1)=='before'
    assert timing(2,1)=='after'
    assert timing(0,None)==timing(None,None)=='no_turn'


def test_onset_saturation_and_probe_length():
    from score_odor_onset import compare
    x=np.zeros((3000,53))
    x[:,3]=.0001
    width=.0000845
    with pytest.raises(ValueError):
        compare([x,x],width)
    for slope,expected in [(5000,706),(150/48000/width,0)]:
        row=compare([x,x],width,short=True,slope=slope)
        assert row['xyz'] is None and row['outcome']=='missing'
        assert [t['initial_saturation_ms'] for t in row['trials']]==[expected]*2
        np.testing.assert_allclose(row['trials'][0]['initial_drive'],np.array([1,-1])*width*slope*.999)


def test_after_sweep_uses_signed_motion_and_excludes_trigger_tick():
    from after_first_sweep import window
    x=np.zeros((1001,46))
    x[:,3]=.0001
    x[0,45]=1
    x[-1,19]=-2e-6
    x[-1,1]=-3e-6
    row=window(x,0,-1)
    assert row['n6_um']==2 and row['head_um']==3 and row['casts']==0
    assert row['center_um']==pytest.approx(5/13)
    with pytest.raises(ValueError):
        window(x,1,-1)
