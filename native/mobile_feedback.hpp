#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <stdexcept>
#include <vector>

namespace oraclarva {

// Step 98: A1-A6 wall strain, shortening rate and terminal recovery.
// Input is the pre-step MuJoCo pose and preceding muscle activation proxy.
class MobileFeedback {
 public:
#ifdef ORACLARVA_WALL_OBSERVER
  std::array<double,8> wall_log{};
#endif
  using Pose = std::array<double, 39>;
  using Segments = std::array<double, 6>;
  explicit MobileFeedback(const std::string& path) {
    std::ifstream in(path);
    for (auto& v : clearance_) in >> v;
    for (auto& v : rest_) in >> v;
    for (auto& v : ids_) in >> v;
    if (!(in >> strain0_ >> strain_gain_ >> rate0_ >> rate_gain_
             >> recovery0_ >> recovery_gain_ >> tension_gain_ >> maximum_
             >> adaptation_tau_ >> fraction_ >> recovery_fraction_) || !(adaptation_tau_ > 0))
      throw std::invalid_argument("invalid sensory settings");
    for (double v : rest_)
      if (!(v > 0)) throw std::invalid_argument("invalid rest length");
    previous_ = rest_;
  }

  void Sample(const Pose& x, const Segments& tension, double dt, double pair_gate,
              std::map<std::size_t,double>& external) {
    for (auto& v : adaptation_) v *= std::exp(-dt / adaptation_tau_);
    const double forward = std::max(0., 1. - pair_gate);
    for (int i = 0; i < 6; ++i) {
      const int node = 4 + i;
      const double length = Distance(PointAt(x,node), PointAt(x,node+1));
      const double rate = (length - previous_[i]) / dt / rest_[i];
      previous_[i] = length;
      const double gate = std::min(1., std::max(0., tension[i]) * tension_gain_);
      double both = 1.;
      for (int side = 0; side < 2; ++side) {
        const int k = 2*i + side;
        const double l = Distance(Wall(x,node,side), Wall(x,node+1,side));
        if (!started_) {
          if (!(l > 0)) throw std::invalid_argument("invalid wall length");
          side_rest_[k] = side_previous_[k] = l;
        }
        const double strain = std::max(0., -(l-side_rest_[k])/side_rest_[k]);
        const double speed = std::max(0., -(l-side_previous_[k])/dt/side_rest_[k]);
        side_previous_[k] = l;
#ifdef ORACLARVA_WALL_OBSERVER
        if (i==5) {
          wall_log[2*side]=std::max(0.,strain-strain0_)*strain_gain_;
          wall_log[2*side+1]=std::max(0.,speed-rate0_)*rate_gain_;
          wall_log[4]=gate;
          wall_log[5]=adaptation_[i];
          wall_log[6]=forward;
        }
#endif
        both = std::min(both, std::max(0., strain-strain0_) * strain_gain_ +
                              std::max(0., speed-rate0_) * rate_gain_);
      }
      Drive(i, both * gate * forward, external);
#ifdef ORACLARVA_WALL_OBSERVER
      if (i==5) wall_log[7]=external.count(ids_[i]) ? external.at(ids_[i]) : 0.;
#endif
      if (i == 0 || i == 5) {
        const double recovery = std::min(1., std::max(0., rate-recovery0_) * recovery_gain_);
        Drive(i == 0 ? 6 : 7, recovery * gate * (i == 0 ? forward : std::min(1., pair_gate)), external);
      }
    }
    started_ = true;
  }

  void Adapt(const std::vector<std::size_t>& spikes) {
    for (std::size_t i = 0; i < ids_.size(); ++i)
      if (std::find(spikes.begin(), spikes.end(), ids_[i]) != spikes.end())
        adaptation_[i] = std::max(adaptation_[i], maximum_ * (i < 6 ? fraction_ : recovery_fraction_));
  }

 private:
  using Point = std::array<double,3>;
  static Point PointAt(const Pose& x, int i) { return {x[3*i], x[3*i+1], x[3*i+2]}; }
  static double Distance(Point a, Point b) {
    const double x = a[0]-b[0], y = a[1]-b[1], z = a[2]-b[2];
    return std::sqrt(x*x + y*y + z*z);
  }
  Point Wall(const Pose& x, int i, int side) const {
    const auto a = PointAt(x,i-1), b = PointAt(x,i+1), q = PointAt(x,i);
    const double fx = a[0]-b[0], fy = a[1]-b[1];
    const double norm = std::max(1e-15, std::pow(fx*fx+fy*fy, .5));
    const double w = side == 0 ? clearance_[i] : -clearance_[i];
    return {q[0]+w*(-fy/norm), q[1]+w*(fx/norm), q[2]};
  }
  void Drive(int i, double value, std::map<std::size_t,double>& external) const {
    const double current = value * maximum_ - adaptation_[i];
    if (current > 0) external[ids_[i]] += current;
  }
  bool started_ = false;
  std::array<double,13> clearance_{};
  Segments rest_{}, previous_{};
  std::array<double,12> side_rest_{}, side_previous_{};
  std::array<std::size_t,8> ids_{};
  std::array<double,8> adaptation_{};
  double strain0_, strain_gain_, rate0_, rate_gain_, recovery0_, recovery_gain_, tension_gain_;
  double maximum_, adaptation_tau_, fraction_, recovery_fraction_;
};
}  // namespace oraclarva
