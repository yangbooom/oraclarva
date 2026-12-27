#pragma once

// Optional research module. Only this target needs the MuJoCo SDK.
#include <mujoco/mujoco.h>
#ifdef ORACLARVA_TEST_TWO_SITE
#include "research_two_site.hpp"
#ifdef ORACLARVA_TEST_IMPLICIT
#include "research_implicit.hpp"
#endif
#endif

#include <array>
#include <iosfwd>
#include <memory>
#include <string>
#include <unordered_map>

namespace oraclarva {

class MobileMujoco {
 public:
  static constexpr int kNodes = 13;
  using State = std::array<double, kNodes>;
  explicit MobileMujoco(const std::string& directory);
  void SetFiber(const std::string& id, double value);
  void SetControls(const std::array<double, 460>& values);
  void AdvanceMillisecond();
#ifdef ORACLARVA_TEST_TWO_SITE
  void EnableTwoSite() {
    if (data_->time!=0 || tendons_) throw std::logic_error("specialize only a new body");
    tendons_=std::make_unique<two_site::Workspace>();
  }
#ifdef ORACLARVA_TEST_FUSED_TENDON
  void EnableFused() { EnableTwoSite(); tendons_->fused=true; }
  void SetFusedTendon() { if (!tendons_) EnableTwoSite(); tendons_->fused=true; }
#endif
#ifdef ORACLARVA_PROFILE_MUJOCO
  const auto& TendonTimes() const { return tendons_->step_us; }
#endif
#ifdef ORACLARVA_TEST_IMPLICIT
  void EnableImplicit() {
    auto workspace=std::make_unique<implicit_test::Workspace>();
    EnableTwoSite();
    implicit_=std::move(workspace);
  }
#ifdef ORACLARVA_TEST_ACTUATION
#ifdef ORACLARVA_TEST_DENSE_DERIVATIVE
#ifdef ORACLARVA_TEST_ZERO_ROWS
  void EnableZeroRows() { EnableDenseDerivative(); implicit_->skip_zero_rows=true; }
  void SetZeroRows() { if (!implicit_) EnableDenseDerivative(); implicit_->skip_zero_rows=true; }
#endif
  bool DenseDerivativeActive() const {
    return FixedActuationActive() && implicit_->dense_derivative && !implicit_->audit_derivative;
  }
  void EnableDenseDerivative() { EnableFixedActuation(); implicit_->dense_derivative=true; }
#endif
  bool FixedActuationActive() const { return ImplicitActive() && implicit_->fixed_actuation; }
  void EnableFixedActuation() { EnableImplicit(); implicit_->fixed_actuation=true; }
#endif
  bool ImplicitActive() const { return tendons_ && implicit_ && implicit_->scratch; }
#endif
#endif
#ifdef ORACLARVA_PROFILE_MUJOCO
  // Enable once on the single-threaded profiling host before model creation.
  static void EnableTimers();
  void ReportTimers(std::ostream& out) const;
#endif
  std::array<double, 3> HeadSurfaceMeters(bool left) const;
  const double* NodeRotation(int node) const { return data_->xmat + 9*nodes_.at(node); }
  const double* PadSizeMm(int node) const { return model_->geom_size + 3*pads_.at(node); }
  std::array<double, kNodes> NodeActivation() const;
  const mjData& data() const { return *data_; }
  const State& maxwell() const { return maxwell_; }
  const State& normal() const { return normal_; }
  std::array<double, kNodes*3> PositionsMeters() const;

 private:
#ifdef ORACLARVA_PROFILE_MUJOCO
  std::array<double,4> elapsed_us_{};
  std::size_t substeps_ = 0, contacts_ = 0, constraints_ = 0;
#endif
  void Passive();
  void UpdateNormals();
  std::unique_ptr<mjModel, decltype(&mj_deleteModel)> model_{nullptr, mj_deleteModel};
  std::unique_ptr<mjData, decltype(&mj_deleteData)> data_{nullptr, mj_deleteData};
  // Declared after model_ and data_ so scratch dies first, also on JNI cancellation.
#ifdef ORACLARVA_TEST_TWO_SITE
  std::unique_ptr<two_site::Workspace> tendons_;
#ifdef ORACLARVA_TEST_IMPLICIT
  std::unique_ptr<implicit_test::Workspace> implicit_;
#endif
#endif
  std::unordered_map<std::string, int> fibers_;
  std::array<int,460> segment_{};
  int floor_, relaxation_, free_head_;
  double rest_head_width_;
  double k1_, k2_, decay_, compression_, adhesion_, capture_, gate_, alpha_;
  double start_, full_, swing_, backward_, forward_, lateral_, stick_, lateral_stick_;
  State rest_z_{}, rest_length_{}, maxwell_{}, normal_{};
  std::array<int, kNodes> nodes_{}, pads_{}, ax_{}, lat_{}, qpos_{}, dof_{};
};

}  // namespace oraclarva
