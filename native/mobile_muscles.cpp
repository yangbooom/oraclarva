#include "mobile_muscles.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace oraclarva {
namespace {
SparseLIFNetwork LoadThorax(const std::string& path) {
  const auto graph = LoadParityFixture(path);
  if (graph.neuron_count != 154) throw std::runtime_error("unexpected thoracic network");
  return SparseLIFNetwork(graph.neuron_count, graph.synapses, graph.config);
}
}  // namespace

MobileMuscles::MobileMuscles(const std::string& directory)
    : thorax_(LoadThorax(directory + "/thoracic.lif")) {
  std::ifstream in(directory + "/muscles.map");
  std::string magic;
  int axial, thoracic, controls;
  if (!(in >> magic >> axial >> thoracic >> controls >> delay_ >> dt_ >> gain_) ||
      magic != "OLMUSCLE1" || axial != 344 || thoracic != 154 || controls != 460 ||
      delay_ != 368 || dt_ != .001 || !(gain_ > 0))
    throw std::runtime_error("invalid step 98 muscle map");
  if (!(in >> relax_decay_ >> side_decay_ >> relax_gain_ >> a1_ >> relay_) ||
      a1_ < 0 || a1_ >= axial || relay_ != 150)
    throw std::runtime_error("invalid thoracic relay");
  for (auto& segment : release_)
    for (auto& r : segment)
      if (!(in >> r.neuron >> r.impulse) || r.neuron < 0 || r.neuron >= axial)
        throw std::runtime_error("invalid relaxation projection");
  int copies;
  if (!(in >> copies) || copies != 50) throw std::runtime_error("invalid homology count");
  for (int j = 0; j < copies; ++j) {
    std::size_t id, t2, t3;
    if (!(in >> id >> t2 >> t3) || id >= 344 || t2 >= 150 || t3 >= 150)
      throw std::runtime_error("invalid homology index");
    copies_[id] = {t2,t3};
  }
  motors_.fill(-1);
  stamps_.fill(-1);
  int posterior_count = 0, a6_count = 0;
  for (int pool = 0; pool < 2; ++pool) {
    int count;
    if (!(in >> count >> event_[pool] >> target_[pool]) || count != (pool ? 174 : 348))
      throw std::runtime_error("invalid muscle pool");
    for (int j = 0; j < count; ++j) {
      Fiber f{};
      if (!(in >> f.motor >> f.segment >> f.side >> f.actuator >> f.a7 >>
            f.rise >> f.decay >> f.excitation_decay) ||
          f.motor < 0 || f.motor >= (pool ? 150 : 344) || f.segment < 0 ||
          f.segment >= (pool ? 3 : 6) || f.side < 0 || f.side > 1 ||
          f.actuator < -1 || f.actuator >= controls || f.a7 < -1 || f.a7 >= controls)
        throw std::runtime_error("invalid muscle mapping");
      for (int index : {f.actuator,f.a7}) {
        if (index < 0) continue;
        if (motors_[index] >= 0) throw std::runtime_error("duplicate muscle output");
        motors_[index] = f.motor + (pool ? 344 : 0);
      }
      if (!pool && f.segment == 5) ++a6_count;
      if (f.a7 >= 0) {
        if (f.segment != 5) throw std::runtime_error("invalid A7 source");
        ++posterior_count;
      }
      fibers_.push_back(f);
    }
  }
  if (a6_count != 58 || posterior_count != 46 || std::find(motors_.begin(),motors_.end(),-1) != motors_.end())
    throw std::runtime_error("incomplete muscle outputs");
  for (auto& group : feedback_) {
    int size;
    if (!(in >> size) || size < 1 || size > 348) throw std::runtime_error("bad feedback size");
    group.resize(size);
    for (auto& id : group)
      if (!(in >> id) || id >= 348) throw std::runtime_error("bad feedback id");
  }
  history_.resize(delay_ * 58);
}

void MobileMuscles::Step(const std::vector<std::size_t>& axial_spikes, const Sides& impulses,
                         const Currents& a1_currents, const Currents& thoracic_extra) {
  std::array<bool, 344> axial{};
  for (auto id : axial_spikes) axial.at(id) = true;
  Currents external;
  for (const auto& [id,current] : a1_currents) {
    const auto it = copies_.find(id);
    if (it != copies_.end())
      for (auto target : it->second) external[target] = current;
  }
  for (const auto& [id,current] : thoracic_extra) external[id] += current;
  if (axial[a1_]) external[relay_] = 1e-8;
  thoracic_spikes_ = thorax_.Step(external);
  std::array<bool,154> thoracic{};
  for (auto id : thoracic_spikes_) thoracic[id] = true;
  premotor_ = {thoracic[153],thoracic[152],thoracic[151]};
  Sides side_factor{};
  std::array<double, 6> factor{};
  for (int i=0; i<6; ++i) {
    relaxation_[i] *= relax_decay_;
    for (auto r : release_[i])
      if (axial[r.neuron]) relaxation_[i] = std::max(relaxation_[i],r.impulse);
    factor[i] = std::exp(-dt_ * relax_gain_ * relaxation_[i]);
    for (int side=0; side<2; ++side) {
      auto& drive = crossed_[i][side];
      drive = std::max(drive*side_decay_,impulses[i][side]);
      side_factor[i][side] = std::exp(-dt_*drive);
    }
  }
  std::size_t slot = (tick_ % delay_) * 58;
  for (std::size_t j=0; j<fibers_.size(); ++j) {
    auto& f = fibers_[j];
    const bool th = j >= abdominal_.size();
    if (f.pending) {
      f.last = tick_-1;
      f.excitation = std::max(f.excitation, event_[th]);
    }
    f.pending = th ? thoracic[f.motor] : axial[f.motor];
    const auto target = target_[th] * std::min(1.,f.excitation);
    const auto fraction = target > f.activation ? f.rise : f.decay;
    f.activation = std::clamp(f.activation + (target-f.activation)*fraction,0.,1.);
    f.excitation *= f.excitation_decay;
    if (!th) f.activation *= factor[f.segment];
    // T1 is wave-only. T2 and T3 inherit A1 cross-relaxation.
    const auto side = th ? (f.segment == 0 ? 1. : side_factor[0][f.side])
                         : side_factor[f.segment][f.side];
    f.activation *= side;
    f.excitation *= side;
    Sample output{f.activation,f.last};
    if (!th && f.segment == 5) {
      if (f.a7 >= 0) {
        controls_[f.a7] = output.value;
        stamps_[f.a7] = output.time;
      }
      std::swap(history_.at(slot++),output);
    }
    if (!th) abdominal_[j] = output.value;
    if (f.actuator >= 0) {
      controls_[f.actuator] = output.value;
      stamps_[f.actuator] = output.time;
    }
  }
  ++tick_;
}

std::array<double, 6> MobileMuscles::tension() const {
  std::array<double, 6> result{};
  for (std::size_t i=0; i<feedback_.size(); ++i) {
    // CPython 3.12+ sum(float) uses compensated summation.
    double sum = 0, correction = 0;
    for (auto j : feedback_[i]) {
      const double x = gain_ * abdominal_[j] / gain_;
      const double next = sum + x;
      correction += std::abs(sum) >= std::abs(x) ? (sum-next)+x : (x-next)+sum;
      sum = next;
    }
    const double mean = (sum + correction) / feedback_[i].size();
    result[i/2] = i%2 ? std::min(result[i/2], mean) : mean;
  }
  return result;
}

}  // namespace oraclarva
