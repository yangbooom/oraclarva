#pragma once

#include "research_loop.hpp"
#include <istream>
#include <stdexcept>

namespace oraclarva {

// Fixed Step 98 head-touch trial. These are sensory inputs only.
class MobileTouch {
 public:
  explicit MobileTouch(std::istream& fields) {
    int start, brain_stop, cord_stop, cord_id;
    double hz, current;
    if (!(fields>>start>>brain_stop>>hz>>cord_stop>>current>>cord_id) ||
        start!=12000 || brain_stop!=12500 || hz!=150. || cord_stop!=12002 ||
        current!=4e-9 || cord_id!=1)
      throw std::invalid_argument("invalid step 98 head-touch protocol");
    std::array<bool,3066> seen{};
    for (int i=0; i<34; ++i) {
      std::uint32_t id;
      if (!(fields>>id) || id>=seen.size() || seen[id])
        throw std::invalid_argument("invalid touch population");
      seen[id]=true;
      brain_.brain.push_back({id,hz});
    }
    std::string trailing;
    if (fields>>trailing) throw std::invalid_argument("extra touch inputs");
    both_=brain_;
    both_.cord[cord_id]=current;
  }

  const ResearchLoop::SensoryInput& At(int ms) const {
    if (ms<0 || ms>=40000) throw std::out_of_range("touch trial ended");
    if (ms<12000 || ms>=12500) return quiet_;
    return ms<12002 ? both_ : brain_;
  }

 private:
  ResearchLoop::SensoryInput quiet_, brain_, both_;
};

}  // namespace oraclarva
