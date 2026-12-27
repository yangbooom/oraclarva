from pathlib import Path
import subprocess
import numpy as np


def test_mean_after_rectification_and_probability_cap(tmp_path):
    source=tmp_path/'test.cpp'
    source.write_text(r'''
#include "mean_orn_probe.hpp"
#include <iostream>
#include <iomanip>
int main() {
  std::array<std::array<double,3>,2> x{};
  while(std::cin>>x[0][1]>>x[1][1]>>x[0][2]>>x[1][2]){
    auto m=oraclarva::MeanOrnInputs(x,48000.);
    std::cout<<std::setprecision(17)<<m.rate_hz<<" "<<m.retention<<"\n";
  }
}
''')
    exe=tmp_path/'test'
    subprocess.run(['c++','-std=c++17','-I',Path(__file__).resolve().parents[1]/'native',
                    source,'-o',exe],check=True)
    rng=np.random.default_rng(0)
    inputs=np.c_[rng.uniform(-1,1,(100,2)),rng.random((100,2))]
    inputs[:3]=[[1,-1,1,0],[0,0,1,1],[.1,.1,.5,.5]]
    raw=''.join(' '.join(map(str,row))+'\n' for row in inputs)
    got=np.fromstring(subprocess.check_output([exe],input=raw.encode()),sep=' ').reshape(-1,2)
    np.testing.assert_allclose(got[:,0]/10000,np.clip(inputs[:,:2]*4.8,0,1).mean(1),rtol=1e-14)
    np.testing.assert_array_equal(got[:,1],inputs[:,2:].mean(1))
