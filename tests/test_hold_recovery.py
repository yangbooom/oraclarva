import sys
from pathlib import Path
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from a2_startup import remove_sensor_link
from hold_recovery import prepare


def test_removes_only_expected_sensor_edge():
    keep='synapse 5 14 1.8e-09 excitatory 570\nsynapse 3 13 4e-09 inhibitory 0\n'
    link='synapse 5 13 1.8e-09 excitatory 570\n'
    assert remove_sensor_link(keep+link)==keep
    for invalid in [keep,keep+link*2,keep+link.replace('570','571'),keep+link+link.replace('5 13','6 13')]:
        with pytest.raises(ValueError):
            remove_sensor_link(invalid)


def test_a1_only_in_host_copy(tmp_path):
    prepare(tmp_path)
    cast=(tmp_path/'mobile_cast.cpp').read_text()
    assert 'if (i==6 || i==7)' in cast
    assert 'if (i < 2) frame.a1_currents[j] = drive_[i];' in cast
    assert 'if (!cut_a1 || i>=2) frame.axial[j] = drive_[i];' in cast
