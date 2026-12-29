#include "mobile_cast.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>

namespace oraclarva {
namespace {
void Require(bool ok) {
  if (!ok) throw std::runtime_error("invalid Step 98 cast fixture");
}

void ReadTargets(std::istream& in, std::size_t bound, std::vector<std::size_t>& targets) {
  std::size_t count;
  Require((in >> count) && count > 0 && count <= bound);
  targets.resize(count);
  std::vector<bool> used(bound);
  for (auto& i : targets) {
    Require((in >> i) && i < bound && !used[i]);
    used[i] = true;
  }
}
}  // namespace

MobileCast::MobileCast(const std::string& path)
    : MobileCast(path, LoadParityFixture(path + ".steer"), LoadParityFixture(path + ".hold")) {}

MobileCast::MobileCast(const std::string& path, const ParityFixture& steer, const ParityFixture& hold)
    : steering_(steer.neuron_count, steer.synapses, steer.config),
      hold_(hold.neuron_count, hold.synapses, hold.config), config_(steer.config) {
  Require(steer.neuron_count == 10 && hold.neuron_count == 45 &&
          config_.dt_s == .001 && hold.config.dt_s == config_.dt_s);
  std::ifstream in(path);
  std::string tag;
  Require((in >> tag >> axial_size_ >> thoracic_size_) &&
          (tag == "OLCAST01" || tag == "OLCAST02") &&
          axial_size_ == 344 && thoracic_size_ == 154);
  for (auto* value : {&state_, &increment_}) {
    std::uint64_t upper, lower;
    Require(static_cast<bool>(in >> upper >> lower));
    *value = (static_cast<unsigned __int128>(upper) << 64) | lower;
  }
  Require(increment_ & 1);
  auto number = [&]() {
    double v;
    Require((in >> v) && std::isfinite(v) && v >= 0.);
    return v;
  };
  auto decay = [&]() {
    const double tau = number();
    Require(tau > 0.);
    return std::exp(-config_.dt_s / tau);
  };
  direct_ = number();
  crossed_ = number();
  relax_ = number();
  relax_decay_ = decay();
  gate_tau_ = number();
  Require(gate_tau_ > 0.);
  gate_decay_ = std::exp(-config_.dt_s / gate_tau_);
  gate_current_ = number();
  adapt_decay_ = decay();
  adapt_current_ = number();
  steering_input_ = number();
  const double rate = number() * config_.dt_s;
  Require(rate > 0 && rate < 10);
  poisson_limit_ = std::exp(-rate);
  background_ = number();
  if (tag == "OLCAST02") {
    tonic_tau_ = number();
    Require(tonic_tau_ > 0.);
    tonic_decay_ = std::exp(-config_.dt_s / tonic_tau_);
    tonic_fraction_ = number();
    const double tonic_init_gate = number();
    tonic_ = (tonic_init_gate * tonic_tau_) / gate_tau_;
  } else {
    tonic_tau_ = 0.;
    tonic_decay_ = 0.;
    tonic_fraction_ = 0.;
    tonic_ = 0.;
  }
  relay_ = number();
  hold_weight_ = number();
  hold_decay_ = std::exp(-config_.dt_s / hold.config.tau_exc_s);
  for (std::size_t i = 0; i < 6; ++i) {
    drive_[i] = number();
    ReadTargets(in, axial_size_, direct_targets_[i]);
  }
  for (std::size_t i = 0; i < 18; ++i) {
    int flag;
    Require((in >> flag) && (flag == 0 || flag == 1));
    window_[i] = flag != 0;
    ReadTargets(in, i < 6 ? thoracic_size_ : axial_size_, hold_targets_[i]);
  }
  Require((in >> std::ws).eof());
}

int MobileCast::Poisson() {
  // NumPy PCG64 state is exported after seeding. At 0.2 events/ms its
  // Poisson sampler multiplies successive uniform draws up to exp(-lambda).
  constexpr auto multiplier =
      (static_cast<unsigned __int128>(0x2360ed051fc65da4ULL) << 64) | 0x4385df649fccf645ULL;
  double product = 1.;
  int count = 0;
  for (;;) {
    state_ = state_ * multiplier + increment_;
    const auto bits = static_cast<std::uint64_t>(state_ ^ (state_ >> 64));
    const auto rotation = static_cast<unsigned>(state_ >> 122);
    const auto draw = (bits >> rotation) | (bits << ((64 - rotation) & 63));
    product *= (draw >> 11) * 0x1p-53;
    if (product <= poisson_limit_) return count;
    ++count;
  }
}

MobileCast::Frame MobileCast::Begin(const Counts& counts) {
  if (awaiting_waves_) throw std::logic_error("missing cast End");
  for (auto n : counts)
    if (n < 0) throw std::invalid_argument("negative descending count");
  awaiting_waves_ = true;
  Frame frame;
  for (std::size_t i = 0; i < due_.size(); ++i) {
    if (!due_[i]) continue;
    for (auto j : direct_targets_[i]) {
      frame.axial[j] = drive_[i];
      if (i < 2) frame.a1_currents[j] = drive_[i];
    }
  }
  for (std::size_t i = 0; i < trace_.size(); ++i) {
    if (origin_[i] != premotor || trace_[i] <= 1e-13) continue;
    auto& motor = i < 6 ? frame.thoracic : frame.axial;
    for (auto j : hold_targets_[i]) motor[j] += trace_[i];
  }
  gate_ = gate_ * gate_decay_ + counts[2];
  if (tonic_tau_ > 0.) {
    tonic_ = tonic_ * tonic_decay_ + counts[2];
  }
  const double effective_gate = tonic_tau_ > 0.
      ? (gate_ - (tonic_fraction_ * tonic_ * gate_tau_ / tonic_tau_))
      : gate_;
  auto& external = steering_external_;
  for (std::size_t side = 0; side < 2; ++side) {
    steering_.AddExcitatoryImpulse(side, counts[side] * direct_);
    steering_.AddInhibitoryImpulse(1-side, counts[side] * crossed_);
    steering_.AddExcitatoryImpulse(8+side, counts[side] * steering_input_);
    steering_.AddExcitatoryImpulse(8+side, Poisson() * background_);
    steering_.AddInhibitoryImpulse(8+side, Poisson() * background_ *
                                  config_.tau_exc_s / config_.tau_inh_s);
    adaptation_[side] *= adapt_decay_;
    external[8+side] = gate_current_ * effective_gate - adapt_current_ * adaptation_[side];
  }
  const auto spikes = steering_.Step(external);
  const auto fired = [&](std::size_t i) {
    return std::find(spikes.begin(), spikes.end(), i) != spikes.end();
  };
  for (std::size_t side = 0; side < 2; ++side) {
    frame.cast[side] = cast_[side] = fired(8+side);
    if (cast_[side]) adaptation_[side] += 1.;
    // A premotor spike requires an earlier relay event. A simultaneous
    // relay replaces the recorded origin and cannot drive the same step.
    for (std::size_t seg = 0; seg < 3; ++seg) {
      const auto i = 2*seg + side;
      due_[i] = fired(2+i) && sensor_seen_[side] && !fired(side);
      if (cast_[side]) frame.impulse[seg][1-side] = relax_;
    }
    sensor_seen_[side] = sensor_seen_[side] || fired(side);
  }
  for (std::size_t seg = 0; seg < 6; ++seg)
    for (std::size_t side = 0; side < 2; ++side)
      relaxation_[seg][side] = std::max(relaxation_[seg][side] * relax_decay_, frame.impulse[seg][side]);
  frame.relaxation = relaxation_;
  return frame;
}

void MobileCast::End(const Waves& waves) {
  if (!awaiting_waves_) throw std::logic_error("missing cast Begin");
  awaiting_waves_ = false;
  Currents external;
  for (std::size_t x = 0; x < 2; ++x)
    if (cast_[x]) external[x] = relay_;
  for (std::size_t s = 0; s < waves.size(); ++s)
    if (waves[s]) external[2+s] = relay_;
  const auto spikes = hold_.Step(external);
  for (auto& t : trace_) t *= hold_decay_;
  for (auto id : spikes) {
    if (id < 2) {
      for (std::size_t i = id; i < trace_.size(); i += 2)
        if (window_[i]) origin_[i] = cast_only;
    } else if (id >= 11 && id < 29) {
      const auto i = id - 11;
      trace_[i] += hold_weight_;
      if (origin_[i] != absent) origin_[i] = premotor;
    } else if (id >= 29) {
      const auto src = id - 29;
      if (origin_[src] != absent) origin_[src+2] = origin_[src];
    }
  }
}
}  // namespace oraclarva
