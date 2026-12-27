// One-way input replay. No inferred background, motor commands or body updates.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
  int n,m,steps,total;
  if (!(std::cin>>n>>m>>steps>>total) || n<1 || n>5013 || steps<1 || steps>400000 ||
      total<0 || m<0) return 2;
  struct Edge { int post; double weight; };
  std::vector<std::vector<Edge>> out(3066+n);
  for (int j=0;j<m;++j) {
    int a,b;
    double w;
    if (!(std::cin>>a>>b>>w) || b<0 || b>=n || !std::isfinite(w)) return 3;
    out.at(a).push_back({b,w});
  }
  if (std::cin.get()!='\n') return 4;
  std::vector<std::uint32_t> input(total);
  if (!std::cin.read(reinterpret_cast<char*>(input.data()),total*sizeof(std::uint32_t))) return 5;
  std::vector<double> v(n,-52.),g(n),peak(n,-52.),ring(18*n);
  std::vector<int> ref(n),fired;
  const double decay=std::exp(-.02);
  int k=0;
  for (int t=0;t<steps;++t) {
    auto slot=ring.data()+(t%18)*n;
    fired.clear();
    for (int i=0;i<n;++i) {
      g[i]+=slot[i];
      slot[i]=0;
      if (ref[i]>0) { --ref[i]; continue; }
      v[i]+=.005*(-52.-v[i]+g[i]);
      g[i]*=decay;
      peak[i]=std::max(peak[i],v[i]);
      if (v[i]>=-45.) {
        fired.push_back(i);
        v[i]=-52.;
        g[i]=0.;
        ref[i]=22;
        std::cout<<t<<' '<<i<<'\n';
      }
    }
    auto deliver=[&](int i){ for (auto e:out[i]) slot[e.post]+=e.weight; };
    while (k<total && int(input[k]/3066)==t) deliver(input[k++]%3066);
    for (int i:fired) deliver(i+3066);
  }
  if (k!=total) return 6;
  std::cout.precision(17);
  for (double x:peak) std::cout<<x+52.<<' ';
  std::cout<<'\n';
}
