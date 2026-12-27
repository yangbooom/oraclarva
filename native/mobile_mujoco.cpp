#include "mobile_mujoco.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <stdexcept>

#ifdef ORACLARVA_PROFILE_MUJOCO
#include <chrono>
#include <ostream>
#endif

namespace oraclarva {

#ifdef ORACLARVA_PROFILE_MUJOCO
namespace {
double Micros() {
  using Clock = std::chrono::steady_clock;
  static const auto origin = Clock::now();
  return std::chrono::duration<double,std::micro>(Clock::now()-origin).count();
}
}  // namespace

void MobileMujoco::EnableTimers() {
  if (mjcb_time && mjcb_time != Micros) throw std::runtime_error("MuJoCo clock already in use");
  mjcb_time = Micros;
}

void MobileMujoco::ReportTimers(std::ostream& out) const {
  // MuJoCo timers overlap. All values are totals over the measured interval.
  out << R"({"substeps":)" << substeps_
      << R"(,"island_disabled":)" << ((model_->opt.disableflags & mjDSBL_ISLAND) ? "true" : "false")
      << R"(,"contacts":)" << contacts_ << R"(,"constraint_rows":)" << constraints_
      << R"(,"step1_us":)" << elapsed_us_[0] << R"(,"passive_us":)" << elapsed_us_[1]
      << R"(,"step2_us":)" << elapsed_us_[2] << R"(,"normals_us":)" << elapsed_us_[3]
      << R"(,"mujoco_us":{)";
  for (int i=0; i<mjNTIMER; ++i) {
    if (i) out << ',';
    out << '"' << mjTIMERSTRING[i] << R"(":)" << data_->timer[i].duration;
  }
  out << '}';
#ifdef ORACLARVA_TEST_IMPLICIT
  if (implicit_) {
    constexpr const char* names[]{"actuation","acceleration","constraint","derivative_setup","factor_solve","state_update"};
    out << R"(,"step2_phases_us":{)";
    for (std::size_t i=0;i<implicit_->phase_us.size();++i) {
      if (i) out << ',';
      out << '"' << names[i] << R"(":)" << implicit_->phase_us[i];
    }
    out << '}';
  }
#endif
  out << "}\n";
}
#endif

MobileMujoco::MobileMujoco(const std::string& directory) {
  static_assert(sizeof(mjtNum) == sizeof(double), "requires double-precision MuJoCo");
  std::ifstream in(directory + "/body.params");
  std::string magic;
  int version, count;
  if (!(in >> magic >> version >> count) || magic != "OLBODY01" || count != 460 ||
      version != mj_version() || version != mjVERSION_HEADER)
    throw std::runtime_error("wrong body schema, actuator count or MuJoCo version");
  in >> k1_ >> k2_ >> decay_ >> compression_ >> relaxation_ >> adhesion_ >> capture_
     >> gate_ >> alpha_ >> start_ >> full_ >> swing_ >> backward_ >> forward_
     >> lateral_ >> stick_ >> lateral_stick_ >> free_head_ >> rest_head_width_;
  for (int i = 1; i < kNodes; ++i) {
    if (!(in >> rest_length_[i]) || !(rest_length_[i] > 0))
      throw std::runtime_error("invalid body parameters");
  }
  char error[1024]{};
  model_.reset(mj_loadXML((directory + "/body.xml").c_str(), nullptr, error, sizeof(error)));
  if (!model_) throw std::runtime_error(error);
  auto* m = model_.get();
  if (m->nq != 39 || m->nv != 39 || m->na != count || m->nu != count + 3*kNodes || m->nbody != kNodes+1 ||
      std::abs(m->opt.timestep-0.0001) > 1e-15)
    throw std::runtime_error("incompatible body MJCF");
#ifdef ORACLARVA_SINGLE_TREE
  // Research-only candidate. A single articulated larva on a static plane
  // cannot split into independent solver islands. Keep solver settings intact.
  if (m->ntree != 1 || m->nflex != 0 || m->neq != 0)
    throw std::runtime_error("single-tree optimization requires the connected step 98 body");
  m->opt.disableflags |= mjDSBL_ISLAND;
#endif
  data_.reset(mj_makeData(m));
  if (!data_) throw std::runtime_error("cannot initialize body");
  auto id = [m](int type, const std::string& name) {
    const int result = mj_name2id(m, type, name.c_str());
    if (result < 0) throw std::runtime_error("missing model element: " + name);
    return result;
  };
  for (int i = 0; i < count; ++i) {
    std::string fiber, actuator;
    if (!(in >> fiber >> actuator) || id(mjOBJ_ACTUATOR, actuator) != i ||
        !fibers_.emplace(fiber, i).second)
      throw std::runtime_error("invalid fiber mapping");
    // Segment order is PSC, T1..T3, A1..A8.
    const int segment = (fiber[0] == 'T' ? 0 : 3) + (fiber.at(1) - '0');
    if (segment < 1 || segment >= kNodes-1)
      throw std::runtime_error("unknown fiber segment");
    segment_[i] = segment;
  }
  floor_ = id(mjOBJ_GEOM, "floor");
  for (int i = 0; i < kNodes; ++i) {
    const auto suffix = std::to_string(i);
    nodes_[i] = id(mjOBJ_BODY, "n" + suffix);
    pads_[i] = id(mjOBJ_GEOM, "pad" + suffix);
    ax_[i] = id(mjOBJ_ACTUATOR, "ground_ax" + suffix);
    lat_[i] = id(mjOBJ_ACTUATOR, "ground_lat" + suffix);
    data_->ctrl[id(mjOBJ_ACTUATOR, "adh" + suffix)] = 1;
    if (i) {
      const int joint = id(mjOBJ_JOINT, "ax" + suffix);
      qpos_[i] = m->jnt_qposadr[joint];
      dof_[i] = m->jnt_dofadr[joint];
    }
  }
  mj_forward(m, data_.get());
#ifdef ORACLARVA_PROFILE_MUJOCO
  for (auto& timer : data_->timer) timer = {};
#endif
  for (int i = 0; i < kNodes; ++i) rest_z_[i] = data_->xpos[3*nodes_[i]+2];
}

void MobileMujoco::SetFiber(const std::string& id, double value) {
  if (!(value >= 0 && value <= 1)) throw std::invalid_argument("invalid fiber activation");
  data_->ctrl[fibers_.at(id)] = value;
}

MobileMujoco::State MobileMujoco::NodeActivation() const {
  State sums{};
  std::array<int, kNodes> counts{};
  for (std::size_t i = 0; i < segment_.size(); ++i) {
    const int address = model_->actuator_actadr[i];
    if (address < 0) continue;
    for (int j : {segment_[i],segment_[i]+1}) {
      sums[j] += data_->act[address];
      ++counts[j];
    }
  }
  for (int i = 0; i < kNodes; ++i)
    if (counts[i]) sums[i] /= counts[i];
  return sums;
}

void MobileMujoco::SetControls(const std::array<double, 460>& values) {
  for (double value : values)
    if (!(value >= 0 && value <= 1)) throw std::invalid_argument("invalid fiber activation");
  std::copy(values.begin(), values.end(), data_->ctrl);
}

std::array<double, 3> MobileMujoco::HeadSurfaceMeters(bool left) const {
  const double offset = (left ? -1.0 : 1.0) * rest_head_width_;
  std::array<double, 3> point{};
  for (int k = 0; k < 3; ++k)
    point[k] = (data_->xpos[3*nodes_[0]+k] + data_->xmat[9*nodes_[0]+3*k+1]*offset) / 1e3;
  return point;
}

#ifdef ORACLARVA_TEST_VERTICAL_FORCE
const mjData* vertical_force_candidate = nullptr;
bool audit_vertical_force = false;
namespace {
void VerticalForce(const mjModel* m, const mjData* d, int body,
                   const double* position, double fz, double* target) {
  const auto* center = d->subtree_com + 3*m->body_rootid[body];
  const double x = position[0]-center[0], y = position[1]-center[1];
  // Only the vertical row of the translational point Jacobian contributes.
  for (int j=m->body_dofadr[body]+m->body_dofnum[body]-1; j>=0; j=m->dof_parentid[j]) {
    const auto* axis=d->cdof + 6*j;
    const double z=axis[5] + (axis[0]*y - axis[1]*x);
    target[j] += 0.0 + z*fz;  // Match the dot product starting at positive zero.
  }
}
}  // namespace
#endif

#ifdef ORACLARVA_TEST_NULL_TORQUE
// Serial, paired host diagnostic only. No change to default or Android builds.
const mjData* null_torque_candidate = nullptr;
#endif

void MobileMujoco::Passive() {
  auto* m = model_.get();
  auto* d = data_.get();
  const double force[3] = {0, 0, -adhesion_}, torque[3]{};
#ifdef ORACLARVA_TEST_NULL_TORQUE
  const double* applied_torque = (d == null_torque_candidate) ? nullptr : torque;
#else
  const double* applied_torque = torque;
#endif
  for (int i = 0; i < kNodes; ++i) {
    const auto* position = d->xpos + 3*nodes_[i];
    if (adhesion_ > 0 && position[2] - rest_z_[i] < capture_) {
#ifdef ORACLARVA_TEST_VERTICAL_FORCE
      if (d == vertical_force_candidate) {
        double reference[39];
        if (audit_vertical_force) {
          std::copy_n(d->qfrc_passive, 39, reference);
          mj_applyFT(m, d, force, torque, position, nodes_[i], reference);
        }
        VerticalForce(m, d, nodes_[i], position, force[2], d->qfrc_passive);
        if (audit_vertical_force && std::memcmp(reference,d->qfrc_passive,sizeof reference))
          throw std::runtime_error("vertical force mismatch at node "+std::to_string(i)+
                                   " time "+std::to_string(d->time));
        continue;
      }
#endif
      mj_applyFT(m, d, force, applied_torque, position, nodes_[i], d->qfrc_passive);
    }
  }
  for (int i = 1; i < kNodes; ++i) {
    const auto q = d->qpos[qpos_[i]];
    const auto k = q >= 0 ? k2_ : k2_ * compression_;
    const auto relax = (q >= 0 || relaxation_) ? decay_ : 1.0;
    maxwell_[i] = maxwell_[i] * relax + k * d->qvel[dof_[i]] * m->opt.timestep;
    d->qfrc_passive[dof_[i]] -= maxwell_[i];
    if (q < 0) d->qfrc_passive[dof_[i]] += (1.0-compression_) * k1_ * q;
  }
  // MuJoCo body units are mm, mg, s. Convert N -> nN and N s/m -> nN s/mm.
  for (int i = 0; i < kNodes; ++i) {
    const int segment = std::min(i+1, kNodes-1);
    const auto strain = -d->qpos[qpos_[segment]] / rest_length_[segment];
    const auto fraction = std::clamp((strain-start_) / std::max(1e-9, full_-start_), 0., 1.);
    double contact = gate_ > 0 ? std::min(1., normal_[i]/gate_) : 1.;
    contact *= 1. - (1.-swing_) * fraction;
    auto drag = [&](int index, double coefficient, double limit) {
      double b = contact * coefficient * 1e6;
      if (stick_ > 0)
        b = std::min(b, contact * limit * 1e9 /
                          std::max(std::abs(d->actuator_velocity[index]), 1e-12));
      m->actuator_biasprm[mjNBIAS*index + 2] = -b;
    };
    drag(ax_[i], d->actuator_velocity[ax_[i]] > 0 ? backward_ : forward_, stick_);
    drag(lat_[i], i >= free_head_ ? lateral_ : 0., stick_*lateral_stick_);
  }
}

void MobileMujoco::UpdateNormals() {
  State raw{};
  for (int c = 0; c < data_->ncon; ++c) {
    const auto& con = data_->contact[c];
    const int pad = con.geom[1] == floor_ ? con.geom[0] : con.geom[1];
    const auto index = std::find(pads_.begin(), pads_.end(), pad);
    if (index != pads_.end()) {
      double wrench[6]{};
      mj_contactForce(model_.get(), data_.get(), c, wrench);
      raw[index-pads_.begin()] += std::abs(wrench[0]);
    }
  }
  for (int i = 0; i < kNodes; ++i) normal_[i] += alpha_ * (raw[i] - normal_[i]);
}

void MobileMujoco::AdvanceMillisecond() {
  for (int step = 0; step < 10; ++step) {
#ifdef ORACLARVA_PROFILE_MUJOCO
    const auto t0 = Micros();
#endif
#ifdef ORACLARVA_TEST_TWO_SITE
    if (tendons_) tendons_->Step1(model_.get(),data_.get());
    else
#endif
    mj_step1(model_.get(), data_.get());
#ifdef ORACLARVA_PROFILE_MUJOCO
    const auto t1 = Micros();
#endif
    Passive();
#ifdef ORACLARVA_PROFILE_MUJOCO
    const auto t2 = Micros();
#endif
#ifdef ORACLARVA_TEST_IMPLICIT
    if(implicit_) implicit_->Step2(model_.get(),data_.get());
    else
#endif
    mj_step2(model_.get(), data_.get());
#ifdef ORACLARVA_PROFILE_MUJOCO
    const auto t3 = Micros();
#endif
    UpdateNormals();
#ifdef ORACLARVA_PROFILE_MUJOCO
    elapsed_us_[0] += t1-t0;
    elapsed_us_[1] += t2-t1;
    elapsed_us_[2] += t3-t2;
    elapsed_us_[3] += Micros()-t3;
    ++substeps_;
    contacts_ += data_->ncon;
    constraints_ += data_->nefc;
#endif
  }
}

std::array<double, MobileMujoco::kNodes*3> MobileMujoco::PositionsMeters() const {
  std::array<double, kNodes*3> result{};
  for (int i = 0; i < kNodes; ++i)
    for (int axis = 0; axis < 3; ++axis)
      result[3*i+axis] = data_->xpos[3*nodes_[i]+axis] / 1e3;
  return result;
}

}  // namespace oraclarva
