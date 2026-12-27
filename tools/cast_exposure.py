"""Replay the two brains on each trajectory, crossing steering and cast PDM."""
from forward_cross import (DEST,SOURCE,Path,np,prepare,ix,graph_for,ORDERS,
                           tempfile,subprocess,ThreadPoolExecutor)
from audit_movement_exposure import concentrations
from matched_replay import GROUPS

DRIVER='''#include "mobile_brain.hpp"
#include "mobile_cast.hpp"
#include <iostream>
using namespace oraclarva;
int main(int,char** argv){
  std::string folder=argv[1];
  MobileOdorLoop a(argv[2],folder+"/brain.orn"),b(argv[3],folder+"/brain.orn");
  MobileCast aa(folder+"/cast"),ab(folder+"/cast"),ba(folder+"/cast"),bb(folder+"/cast");
  for(int t=0;t<20000;++t){
    double c[2];
    if(!std::cin.read((char*)c,sizeof(c)))return 2;
    auto u=a.Advance(c[0],c[1]),v=b.Advance(c[0],c[1]);
    auto emit=[&](MobileCast& cast,auto& s,auto& p){
      auto f=cast.Begin({s[0],s[1],p[4]});
      for(int j=0;j<2;++j) std::cout.put(f.cast[j]);
      cast.End({});
    };
    emit(aa,u,u);emit(ab,u,v);emit(ba,v,u);emit(bb,v,v);
  }
}'''


def main(root):
    native=ix.base.ROOT/'native'
    assert len(list(prepare(root,0)))==8
    driver=root/'cast_probe.cpp'
    driver.write_text(DRIVER)
    exe=root/'probe'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
                    '-DORACLARVA_PROBE_THIN','-I',native,driver,
                    *(native/f'{k}.cpp' for k in ('lif_core','mobile_brain','mobile_plasticity','mobile_cast')),
                    '-o',exe],check=True)
    width=float((root/'body.params').read_text().split()[21])/1000
    def run(job):
        o,g=job
        path=DEST/f'{o}-omit-B+--1.npz' if g=='cross' else SOURCE/f'0-{o}-{g}--1.npz'
        with np.load(path) as z:
            x=z['trace']
        c=concentrations(x[:,:46],-1,width)
        raw=subprocess.check_output([exe,root,*[graph_for(0,o,a) for a in GROUPS]],input=c.tobytes())
        y=np.frombuffer(raw,np.uint8).reshape(20000,4,2)
        col=0 if g=='B+' else 3
        np.testing.assert_array_equal(y[:,col].any(1),x[:,45])
        if g=='cross':
            np.testing.assert_array_equal(y[:,col],x[:,103:105])
        print(o,g,[np.argwhere(y[:,j]).tolist() for j in range(4)],flush=True)
    with ThreadPoolExecutor(6) as pool:
        list(pool.map(run,[(o,g) for o in ORDERS for g in (*GROUPS,'cross')]))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
