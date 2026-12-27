from pathlib import Path
import subprocess


def reference(seed, tick, neuron):
    mask = (1<<64)-1
    seed |= (tick >> 20) << 30
    x = ((seed << 32) | ((tick & 0xfffff) << 12) | neuron) + 0x9e3779b97f4a7c15
    x &= mask
    x = ((x ^ (x>>30))*0xbf58476d1ce4e5b9) & mask
    x = ((x ^ (x>>27))*0x94d049bb133111eb) & mask
    return ((x ^ (x>>31)) >> 11) / (1<<53)


def test_draws_match_python_and_are_schedule_independent(tmp_path):
    root = Path(__file__).resolve().parents[1]
    source = tmp_path/'test.cpp'
    exe = tmp_path/'test'
    source.write_text(r"""
#include "probe_draw.hpp"
#include <iomanip>
#include <iostream>
int main() {
  std::uint32_t s, i;
  std::int64_t t;
  while (std::cin>>s>>t>>i) {
    try {
      const double u = oraclarva::ProbeDraw(s,t,i);
      std::cout << std::setprecision(17) << u << '\n';
    } catch(const std::out_of_range&) { std::cout << "-1\n"; }
  }
}
""")
    subprocess.run(['c++','-std=c++17','-I',root/'native',source,'-o',exe],check=True)
    cases = [(0,0,0),(5,199999,3065),(0x80000005,199999,3065),
             (0xbfffffff,2**21-1,4095),(0,2**20,0),(5,1199999,3065),(5,199999,3065)]
    invalid = [(0,-1,0),(1,1<<21,0),(1<<30,0,0),(1,0,4096)]
    raw = ''.join(f'{s} {t} {i}\n' for s,t,i in cases+invalid)
    got = list(map(float,subprocess.check_output([exe],input=raw,text=True).split()))
    assert got == [reference(*c) for c in cases] + [-1.]*len(invalid)
    assert len(set(got[:4]))==4


def test_numba_counter_matches_unsigned_reference():
    from oraclarva.brain_kernel import indexed_draw
    for seed in (0, 5, 0x80000005, 0xbfffffff):
        for t in (0, 1, 199999, 2**20-1, 2**20, 1199999, 2**21-1):
            for i in (0, 3065, 4095):
                assert indexed_draw(seed,t,i) == reference(seed,t,i)
