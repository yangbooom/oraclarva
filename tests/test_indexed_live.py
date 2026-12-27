from pathlib import Path
import sys
import numpy as np
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from check_indexed_live import verify


def test_live_checks_intermediate_poses_and_cumulative_events():
    trace=np.zeros((20000,46))
    trace[1,0]=.001
    trace[5,45]=1
    x=np.zeros((20000,69))
    x[:,1]=np.arange(1,20001)
    x[1,30]=1000
    x[5:,16]=1
    assert len(verify(x,trace))==64
    x[6,16]=0
    with pytest.raises(AssertionError):
        verify(x,trace)
    x[6,16]=1
    x[1,30]=0
    with pytest.raises(AssertionError):
        verify(x,trace)


def test_display_cast_union_per_tick_and_legacy_digest():
    trace = np.zeros((20000, 46))
    trace[[0, 10, 19999], 45] = 1
    x = np.zeros((20000, 71))
    x[:, 1] = np.arange(1, 20001)
    x[:, 16] = trace[:, 45].cumsum()
    x[:, 69] = 1
    x[10:, 70] = 1
    x[-1, 69:71] += 1
    assert verify(x, trace) == verify(x[:, :69], trace)
    for tick, side, value in [(0, 69, 0), (9, 70, 1), (10, 70, .5), (19999, 69, 3)]:
        bad = x.copy()
        bad[tick, side] = value
        with pytest.raises(ValueError, match="bilateral"):
            verify(bad, trace)


def test_live_off_reference_paths():
    from check_indexed_live import reference_path
    assert reference_path("off", "B", "-1").as_posix().endswith("learning_off/seed0/A+B_-1.npz")
    assert reference_path("B+", "A", "1").as_posix().endswith("paired/seed0/B+A_1.npz")
    with pytest.raises(ValueError):
        reference_path("unknown", "B", "-1")


def test_reject_side_swap_even_if_union_matches():
    x=np.zeros((20000,71))
    x[:,1]=np.arange(1,20001)
    trace=np.zeros((20000,46))
    trace[5,45]=1
    x[5:,16]=x[5:,69]=1
    sides=np.zeros((20000,2))
    sides[5,0]=1
    verify(x,trace,sides=sides)
    with pytest.raises(ValueError,match='direction'):
        verify(x,trace,sides=sides[:,::-1])
    with pytest.raises(ValueError,match='direction'):
        verify(x[:,:69],trace,sides=sides)


def test_displayed_odor_cpp_vs_python_without_stepping(tmp_path):
    import subprocess
    from check_indexed_live import verify_display_odor, reference_path, ROOT, jdk_home

    probe = tmp_path/"odor.cpp"
    probe.write_text(r'''
#include "research_record.hpp"
#include <cmath>
#include <iostream>
struct SavedPose {
  double x0, y0, x1, y1;
  std::array<double,3> HeadSurfaceMeters(bool left) const {
    const auto yaw = std::atan2(y1-y0,x1-x0);
    return {0., (y0*1000. + std::cos(yaw)*(left ? -.0845 : .0845))/1000., 0.};
  }
};
int main() {
  ResearchRecord record;
  const SavedPose straight{0.,0.,.001,0.};
  record.state[1]=17999;
  record.RecordOdor(straight,5000.,true);
  if (record.state[17]!=.5 || record.state[18]!=.5) return 1;
  record.state[1]=18000;
  record.RecordOdor(straight,5000.,true);
  if (!(record.state[17]<.5 && record.state[18]>.5)) return 2;
  double row[5];
  while (std::cin.read(reinterpret_cast<char*>(row), sizeof(row))) {
    record.RecordOdor(SavedPose{row[0],row[1],row[2],row[3]},row[4]*5000.,false);
    std::cout.write(reinterpret_cast<const char*>(&record.state[17]),2*sizeof(double));
  }
}
''')
    jdk = jdk_home()
    exe = tmp_path/"odor"
    subprocess.run(["c++", "-std=c++17", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                    "-I", ROOT/"android/app/src/main/cpp", "-I", jdk/"include",
                    "-I", jdk/"include"/sys.platform, probe, "-o", exe], check=True)

    def compare(trace, sign):
        rows = np.column_stack((trace[:, [0,1,3,4]], np.full(len(trace), sign)))
        raw = subprocess.check_output([exe], input=rows.tobytes())
        values = np.frombuffer(raw, "<f8").reshape(-1, 2)
        verify_display_odor(values, trace, sign)
        return values

    sample = np.zeros((4, 46))
    sample[:, 3] = .001
    sample[:, 1] = sample[:, 4] = [0., .0004, -.0004, .00001]
    values = compare(sample, 1)
    np.testing.assert_array_equal(values[1:3], [[1, 1], [0, 0]])
    for bad in (values[:, ::-1], np.roll(values, 1, axis=0)):
        with pytest.raises(AssertionError):
            verify_display_odor(bad, sample, 1)
    for group in ("off", "A+", "B+"):
        for odor in ("A", "B"):
            for sign in (-1, 1):
                path = reference_path(group, odor, str(sign))
                if path.is_file():
                    with np.load(path) as archive:
                        compare(archive["trace"], sign)


def test_live_capture_requires_single_case_and_new_file(tmp_path):
    from check_indexed_live import run
    path = tmp_path/"pose.npz"
    with pytest.raises(ValueError, match="capture"):
        run(tmp_path, capture=path)
    path.write_bytes(b"previous")
    with pytest.raises(ValueError, match="capture"):
        run(tmp_path, case="A+/B/1", capture=path)
    assert path.read_bytes() == b"previous"
