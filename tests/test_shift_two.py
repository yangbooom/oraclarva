from pathlib import Path
import sys
import shutil
import subprocess
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from shift_two import fixture,native_sources,nav,baseline,ix
from score_shift_two import check_graph
from test_mobile_cast import fixed_input,python_fixture,native_frames


def test_two_segment_export(tmp_path):
    digest=check_graph(fixture(tmp_path))
    assert digest=='1fff812b00515619e2c2e6a133d02a6e68255d44082b4587bffdc12f94784c4a'


def test_two_segment_parity(tmp_path):
    native=native_sources(tmp_path)
    exe=tmp_path/'probe'
    subprocess.run(['c++','-std=c++17','-O3','-ffp-contract=off',
                    native/'lif_core.cpp',native/'mobile_cast.cpp',native/'mobile_cast_probe.cpp',
                    '-o',exe],check=True)
    hold=fixture(tmp_path)
    for seed in (0,5):
        src=ix.base.ROOT/f'data/local/research98/seed{seed}'
        for name in ('cast','cast.steer'):
            shutil.copyfile(src/name,tmp_path/name)
        shutil.copyfile(hold,tmp_path/'cast.hold')
        model,_=nav.make_larva(dict(baseline()['parameters'],seed=seed,turn_hold_shift=2))
        rows=fixed_input()
        expected=python_fixture(model,rows)
        assert model.turn_hold.shift_events>0
        np.testing.assert_array_equal(native_frames(exe,tmp_path/'cast',rows),expected)
