// Host-only fixture reader. No neural, body or learning steps.
#include "mobile_axial.hpp"
#include <iostream>

int main(int argc,char** argv) {
  if (argc!=4) return 2;
  try {
    const auto graph = oraclarva::LoadParityFixture(argv[1]);
    oraclarva::MobileAxial loader(graph,argv[2]);
    oraclarva::MobileFeedback feedback(argv[3]);
    if (graph.neuron_count!=344 || loader.mdn_id()!=2 ||
        loader.forward_ids()!=std::array<std::size_t,6>{13,14,15,16,17,18})
      throw std::runtime_error("wrong Step 98 axial graph");
    int posterior=0, timing=0, a5=0, a6=0;
    for (const auto& edge:graph.synapses) {
      if (edge.post==3) throw std::runtime_error("unexpected old relay input");
      if (edge.pre==2 && !edge.inhibitory && !edge.delay_steps && edge.current_a==1.8e-9) {
        posterior+=edge.post==43;
        timing+=edge.post==25;
      }
      if (edge.pre==43 && edge.inhibitory && !edge.delay_steps && edge.current_a==4e-9) {
        a5+=edge.post==17;
        a6+=edge.post==18;
      }
    }
    if (posterior!=1 || timing!=1 || a5!=1 || a6!=1)
      throw std::runtime_error("wrong posterior inputs");
    std::cout << graph.synapses.size() << '\n';
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
