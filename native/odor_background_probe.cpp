#include "mobile_brain.hpp"
#include <iostream>
#include <fstream>

int main(int argc, char** argv) {
  if (argc!=3) return 2;
  const std::string d = argv[1];
  oraclarva::MobileOdorLoop base(d+"/brain.olb",d+"/brain.orn");
  auto mild=base, strong=base;
  std::ofstream ref(argv[2],std::ios::binary);
  int md=0, sd=0, mc=0, sc=0;
  for (int t=0;t<1000;++t) {
    base.Advance(.5,.5);
    for (const auto* data : {&base.brain().background_next(),&base.brain().counts()})
      ref.write(reinterpret_cast<const char*>(data->data()),data->size()*sizeof(data->front()));
    mild.Advance(t==0 ? .5 : t==1 ? .4999 : mild.sensory()[0][0],.5);
    strong.Advance(t==0 ? .5 : t<=100 ? 0. : strong.sensory()[0][0],.5);
    if (mild.sensory()[0][1]>0 || strong.sensory()[0][1]>0) return 3;
    md += mild.brain().background_next()!=base.brain().background_next();
    sd += strong.brain().background_next()!=base.brain().background_next();
    mc += mild.brain().counts()!=base.brain().counts();
    sc += strong.brain().counts()!=base.brain().counts();
  }
  ref.close();
  if (!ref) return 4;
  std::cout << md << ' ' << sd << ' ' << mc << ' ' << sc << '\n';
}
