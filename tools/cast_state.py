"""Cross transducer, recurrent brain and detector histories on a common odor plateau."""
from cast_exposure import (DEST,SOURCE,Path,np,prepare,ix,graph_for,ORDERS,
                           tempfile,subprocess,ThreadPoolExecutor,concentrations,GROUPS)
from shift_recovery import edit,shutil
START=6456
OUT=DEST.parent/'cast_state98'


def main(root):
    OUT.mkdir(exist_ok=True)
    native=ix.base.ROOT/'native'
    assert len(list(prepare(root,0)))==8
    for p in native.iterdir():
        if p.suffix in ('.hpp','.h','.cpp'):
            shutil.copyfile(p,root/p.name)
    edit(root/'mobile_brain.hpp','  const auto& sensory() const', '''  int Compare(const double* prior,int t) const {
    int diff=0;
    for(int j=0;j<2;++j){
      if(sensory_[j][2]!=1. || sensory_[j][1]<0 || prior[j]<0) throw std::runtime_error("unexpected drive");
      for(auto i:groups_[j]) for(int k=0;k<10;++k){
        double u=ProbeDraw(brain_.seed_,10*t+k,i);
        diff+=(u<gain_*prior[j]*0.1/1000.)!=(u<gain_*sensory_[j][1]*0.1/1000.);
      }
    }
    return diff;
  }
  void TakeSensory(const MobileOdorLoop& other){
    sensory_=other.sensory_;
    brain_.retention_=other.brain_.retention_;
  }
  const auto& sensory() const''')
    exe=root/'probe'
    subprocess.run(['c++','-O3','-std=c++17','-ffp-contract=off','-DORACLARVA_PROBE_COUNTER',
                    '-DORACLARVA_PROBE_THIN','-include',root/'probe_draw.hpp',*(root/f'{k}.cpp' for k in
                    ('lif_core','mobile_brain','mobile_plasticity','mobile_cast','cast_state_probe')),
                    '-o',exe],check=True)
    width=float((root/'body.params').read_text().split()[21])/1000
    def run(job):
        o,g=job
        cs=[]
        for path in (SOURCE/f'0-{o}-omit--1.npz',DEST/f'{o}-omit-B+--1.npz'):
            with np.load(path) as z:
                cs.append(concentrations(z['trace'][:,:46],-1,width))
        c=np.column_stack(cs)
        assert (c[START-1]!=1).any()
        assert (c[START:16473]==1).all()
        raw=subprocess.check_output([exe,root,graph_for(0,o,g)],input=c.tobytes())
        x=np.frombuffer(raw,np.float64).reshape(4,20000-START,10)
        assert np.isfinite(x).all()
        assert not x[0,:,3].any()
        expected=16469 if g=='omit' else (16472 if o=='AB' else 16470)
        np.testing.assert_array_equal(np.flatnonzero(x[3,:,4])+START,[expected])
        assert x[3,expected-START,4]==2
        np.savez_compressed(OUT/f'{o}-{g}.npz',trace=x)
        print(o,g,[list(map(int,np.flatnonzero(y[:16473-START,j])+START)) for y in x for j in (3,4)],flush=True)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run,[(o,g) for o in ORDERS for g in GROUPS]))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
