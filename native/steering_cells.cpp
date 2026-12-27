// Reproduce the uniform odor run with individual, one-tick-delayed outputs.
#include "mobile_brain.hpp"
#include <iostream>
#include <set>
int main(int argc, char** argv) {
  if (argc!=2 && argc!=3) return 2;
  const std::string d(argv[1]);
  oraclarva::MobileOdorLoop brain(d+"/brain.olb",d+"/brain.orn");
  int n=92;
  if (argc==3) n=std::stoi(argv[2]);
  if (n<92 || n>3066) return 2;
  std::vector<int> ids(n);
  std::set<int> seen;
  for (int& i:ids)
    if (!(std::cin>>i) || i<0 || i>=3066 || !seen.insert(i).second) return 3;
  std::vector<std::int64_t> pending(n);
  for (int t=0;t<40000;++t) {
    const auto counts=brain.Advance(.5,.5);
    std::cout.write(reinterpret_cast<const char*>(counts.data()),sizeof(counts));
    std::cout.write(reinterpret_cast<const char*>(pending.data()),pending.size()*sizeof(std::int64_t));
    for (int j=0;j<n;++j) pending[j]=brain.brain().counts().at(ids[j]);
  }
  return std::cout.good()?0:1;
}
