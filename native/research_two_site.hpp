#pragma once
#if defined(__ANDROID__) && (!defined(ORACLARVA_DEVICE_IMPLICIT_DEBUG) || defined(NDEBUG))
#error Two-site kernels require explicit debug specialization
#endif
// Per-body storage for host probes. Shared by shadow checks and the opt-in integration.
#include <mujoco/mujoco.h>
#include <array>
#include <cstring>
#include <cmath>
#include <stdexcept>
#ifdef ORACLARVA_PROFILE_MUJOCO
#include <chrono>
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif
namespace oraclarva::two_site {
constexpr int N=460;
struct Path { int a,b,root; };
struct Workspace {
  std::array<Path,N> paths{};
#ifdef ORACLARVA_TEST_KINEMATICS
  struct TendonGeom {
    int body_a, body_b, root_b;
    double pos_a[3], pos_b[3];
  };
  std::array<TendonGeom, N> tendon_geom_{};
  std::array<int, 13> ground_sites_{};
  std::array<int, 14> grp_start_{}, grp_end_{};
  std::array<int, N> soa_id_{};
  alignas(16) std::array<double, N> soa_pax_{}, soa_pay_{}, soa_paz_{};
  alignas(16) std::array<double, N> soa_pbx_{}, soa_pby_{}, soa_pbz_{};
#endif
#if defined(ORACLARVA_TEST_KINEMATICS) || defined(ORACLARVA_TEST_TRANSMISSION) || defined(ORACLARVA_TEST_VELOCITY)
  std::array<int, 14> body_dof_end_{};
  std::array<int, 13> adh_body_{};
#endif
  struct Scratch {
    int adr[N], count[N], obj[2*N];
    double pos[6*N], length[N], unit[3*N], jac[3*N];
  };
  Scratch out{};
  inline bool Prepare(const mjModel* m) {
    if (m->ntendon!=N || m->nwrap!=2*N || m->nJten!=3*N || m->nv!=39) return false;
    for(int i=0;i<N;++i) {
      const int k=2*i;
      if (m->tendon_adr[i]!=k || m->tendon_num[i]!=2 || m->wrap_type[k]!=mjWRAP_SITE ||
          m->wrap_type[k+1]!=mjWRAP_SITE || m->ten_J_rowadr[i]!=3*i || m->ten_J_rownnz[i]!=3)
        return false;
      const int a=m->wrap_objid[k], b=m->wrap_objid[k+1], child=m->site_bodyid[b];
      if (m->body_parentid[child]!=m->site_bodyid[a] || m->body_dofnum[child]!=3) return false;
      for(int c=0;c<3;++c)
        if(m->ten_J_colind[3*i+c]!=m->body_dofadr[child]+c) return false;
      paths[i]={3*a,3*b,3*m->body_rootid[child]};
#ifdef ORACLARVA_TEST_KINEMATICS
      tendon_geom_[i] = {
          m->site_bodyid[a], child, m->body_rootid[child],
          {m->site_pos[3*a], m->site_pos[3*a+1], m->site_pos[3*a+2]},
          {m->site_pos[3*b], m->site_pos[3*b+1], m->site_pos[3*b+2]}};
#endif
    }
#if defined(ORACLARVA_TEST_KINEMATICS) || defined(ORACLARVA_TEST_TRANSMISSION) || defined(ORACLARVA_TEST_VELOCITY)
    if (m->nbody != 14 || m->njnt != 39 || m->ngeom != 14 || m->nu != 499) return false;
#ifdef ORACLARVA_TEST_KINEMATICS
    int pos = 0;
    for (int b = 0; b < 14; ++b) {
      grp_start_[b] = pos;
      for (int i = 0; i < N; ++i) {
        if (tendon_geom_[i].body_b == b) {
          soa_id_[pos] = i;
          soa_pax_[pos] = tendon_geom_[i].pos_a[0];
          soa_pay_[pos] = tendon_geom_[i].pos_a[1];
          soa_paz_[pos] = tendon_geom_[i].pos_a[2];
          soa_pbx_[pos] = tendon_geom_[i].pos_b[0];
          soa_pby_[pos] = tendon_geom_[i].pos_b[1];
          soa_pbz_[pos] = tendon_geom_[i].pos_b[2];
          ++pos;
        }
      }
      grp_end_[b] = pos;
    }
    if (pos != N) return false;
#endif
    for (int b = 0; b < 14; ++b) {
      if (m->body_sameframe[b] != 1 || m->geom_sameframe[b] != 1) return false;
      if (b > 0 && (m->body_parentid[b] != b - 1 || m->body_rootid[b] != 1)) return false;
      body_dof_end_[b] = (b == 0) ? 0 : (m->body_dofadr[b] + m->body_dofnum[b]);
    }
    for (int k = 0; k < 13; ++k) {
      const int ax = 460 + 2*k, lat = ax + 1, adh = 486 + k;
      if (m->actuator_trntype[ax] != mjTRN_SITE || m->actuator_trntype[lat] != mjTRN_SITE ||
          m->actuator_trnid[2*ax] != m->actuator_trnid[2*lat] ||
          m->actuator_trntype[adh] != mjTRN_BODY)
        return false;
      const int s = m->actuator_trnid[2*ax];
      if (m->site_bodyid[s] != k + 1 || m->site_pos[3*s] != 0.0 || m->site_pos[3*s+1] != 0.0)
        return false;
#ifdef ORACLARVA_TEST_KINEMATICS
      ground_sites_[k] = s;
#endif
      adh_body_[k] = m->actuator_trnid[2*adh];
      if (adh_body_[k] != k + 1) return false;
    }
#endif
    return true;
  }

  __attribute__((noinline)) inline void Geometry(const mjData* d) {
    for(int i=0;i<N;++i) {
      const auto p=paths[i];
      out.adr[i]=2*i;
      out.count[i]=2;
      out.obj[2*i]=out.obj[2*i+1]=-1;
      for(int k=0;k<3;++k) {
        const double a=d->site_xpos[p.a+k], b=d->site_xpos[p.b+k];
        out.pos[6*i+k]=a;
        out.pos[6*i+3+k]=b;
        out.unit[3*i+k]=b-a;
      }
#if defined(ORACLARVA_TEST_SHORT_TENDON) && !defined(__ANDROID__)
      // Host experiment. Keep the library path near zero and near unit length.
      double* u=out.unit+3*i;
      const double length=std::sqrt(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]);
      if(length>mjMINVAL && length<0.99) {
        const double scale=1./length;
        for(int j=0;j<3;++j) u[j]*=scale;
        out.length[i]=length;
        continue;
      }
#endif
      out.length[i]=mju_normalize3(out.unit+3*i);
    }
  }

  __attribute__((noinline)) inline void Jacobian(const mjModel* m,const mjData* d) {
    for(int i=0;i<N;++i) {
      const auto* u=out.unit+3*i;
      const auto* b=out.pos+6*i+3;
      const auto* root=d->subtree_com+paths[i].root;
      const double x=b[0]-root[0], y=b[1]-root[1], z=b[2]-root[2];
      for(int k=3*i;k<3*i+3;++k) {
        const auto* w=d->cdof+6*m->ten_J_colind[k];
        const double vx=w[3]+(w[1]*z-w[2]*y);
        const double vy=w[4]+(w[2]*x-w[0]*z);
        const double vz=w[5]+(w[0]*y-w[1]*x);
        out.jac[k]=u[0]*vx+u[1]*vy+u[2]*vz;
      }
    }
  }

#ifdef ORACLARVA_TEST_TWO_SITE

#ifdef ORACLARVA_TEST_FUSED_TENDON
  bool fused=false;
#ifdef ORACLARVA_TEST_DIRECT_TENDON
  inline void DirectTendons(const mjModel* m, mjData* d) {
    for(int i=0;i<N;++i) {
      const auto p=paths[i];
      d->ten_wrapadr[i]=2*i;
      d->ten_wrapnum[i]=2;
      d->wrap_obj[2*i]=d->wrap_obj[2*i+1]=-1;
      for(int k=0;k<3;++k) {
        const double a=d->site_xpos[p.a+k], b=d->site_xpos[p.b+k];
        d->wrap_xpos[6*i+k]=a;
        d->wrap_xpos[6*i+3+k]=b;
        out.unit[3*i+k]=b-a;
      }
      d->ten_length[i]=mju_normalize3(out.unit+3*i);
    }
    for(int i=0;i<N;++i) {
      const auto* u=out.unit+3*i;
      const auto* b=d->wrap_xpos+6*i+3;
      const auto* root=d->subtree_com+paths[i].root;
      const double x=b[0]-root[0], y=b[1]-root[1], z=b[2]-root[2];
      for(int k=3*i;k<3*i+3;++k) {
        const auto* w=d->cdof+6*m->ten_J_colind[k];
        const double vx=w[3]+(w[1]*z-w[2]*y);
        const double vy=w[4]+(w[2]*x-w[0]*z);
        const double vz=w[5]+(w[0]*y-w[1]*x);
        d->ten_J[k]=u[0]*vx+u[1]*vy+u[2]*vz;
      }
    }
  }
#endif
  inline void FusedTendons(const mjModel* m, mjData* d) {
    for(int i=0;i<N;++i) {
      const auto p=paths[i];
      auto* b=d->wrap_xpos+6*i+3;
      const auto* root=d->subtree_com+p.root;
      d->ten_wrapadr[i]=2*i;
      d->ten_wrapnum[i]=2;
      d->wrap_obj[2*i]=d->wrap_obj[2*i+1]=-1;
      double u[3];
      for(int k=0;k<3;++k) {
        b[k-3]=d->site_xpos[p.a+k];
        b[k]=d->site_xpos[p.b+k];
        u[k]=b[k]-b[k-3];
      }
      const double length=std::sqrt(u[0]*u[0]+u[1]*u[1]+u[2]*u[2]);
      // Keep the library's special handling for degenerate or near-unit vectors.
      // The selected Step 98 paths are short, in millimetres.
      if(length>mjMINVAL && length<0.99) {
        const double scale=1./length;
        for(double& v : u) v*=scale;
        d->ten_length[i]=length;
      } else {
        d->ten_length[i]=mju_normalize3(u);
      }
      const double x=b[0]-root[0], y=b[1]-root[1], z=b[2]-root[2];
      for(int k=3*i;k<3*i+3;++k) {
        const auto* w=d->cdof+6*m->ten_J_colind[k];
        const double vx=w[3]+(w[1]*z-w[2]*y);
        const double vy=w[4]+(w[2]*x-w[0]*z);
        const double vz=w[5]+(w[0]*y-w[1]*x);
        d->ten_J[k]=u[0]*vx+u[1]*vy+u[2]*vz;
      }
    }
  }
#endif
#ifdef ORACLARVA_TEST_KINEMATICS
  static inline void MulMatVec3(double res[3], const double mat[9], const double vec[3]) {
    res[0] = (mat[0]*vec[0] + mat[1]*vec[1]) + mat[2]*vec[2];
    res[1] = (mat[3]*vec[0] + mat[4]*vec[1]) + mat[5]*vec[2];
    res[2] = (mat[6]*vec[0] + mat[7]*vec[1]) + mat[8]*vec[2];
  }
  static inline double Normalize3(double v[3]) {
    const double n = std::sqrt((v[0]*v[0] + v[1]*v[1]) + v[2]*v[2]);
    if (n >= mjMINVAL) {
      const double inv = 1.0 / n;
      v[0] *= inv; v[1] *= inv; v[2] *= inv;
    } else {
      v[0] = 1.0; v[1] = 0.0; v[2] = 0.0;
    }
    return n;
  }
  inline void KinematicsComPos(const mjModel* m, mjData* d) const {
    mju_zero3(d->xpos);
    d->xquat[0] = 1.0; mju_zero3(d->xquat + 1);
    mju_quat2Mat(d->xmat, d->xquat);
    mju_zero3(d->xipos);
    d->xiquat[0] = 1.0; mju_zero3(d->xiquat + 1);
    mju_quat2Mat(d->ximat, d->xiquat);
    mju_zero3(d->geom_xpos);
    mju_quat2Mat(d->geom_xmat, d->xquat);

    const double* qp = d->qpos;
    const double* bp1 = m->body_pos + 3;
    d->xpos[3] = bp1[0] + qp[0];
    d->xpos[4] = bp1[1] + qp[1];
    d->xpos[5] = bp1[2] + qp[2];
    for (int j = 0; j < 5; ++j) {
      d->xanchor[3*j] = d->xpos[3];
      d->xanchor[3*j+1] = d->xpos[4];
      d->xanchor[3*j+2] = d->xpos[5];
    }
    d->xaxis[0] = 1; d->xaxis[1] = 0; d->xaxis[2] = 0;
    d->xaxis[3] = 0; d->xaxis[4] = 1; d->xaxis[5] = 0;
    d->xaxis[6] = 0; d->xaxis[7] = 0; d->xaxis[8] = 1;
    d->xaxis[9] = 0; d->xaxis[10] = 0; d->xaxis[11] = 1;
    const double axX[3] = {1, 0, 0}, axY[3] = {0, 1, 0}, axZ[3] = {0, 0, 1};
    double qj[4], qmid1[4] = {1, 0, 0, 0};
    mju_axisAngle2Quat(qj, axZ, qp[3]);
    mju_mulQuat(qmid1, qmid1, qj);
    mju_rotVecQuat(d->xaxis + 12, axY, qmid1);
    mju_axisAngle2Quat(qj, axY, qp[4]);
    mju_mulQuat(d->xquat + 4, qmid1, qj);
    mju_normalize4(d->xquat + 4);
    mju_quat2Mat(d->xmat + 9, d->xquat + 4);

    for (int b = 2; b <= 12; ++b) {
      const double* Rp = d->xmat + 9*(b - 1);
      const double* pp = d->xpos + 3*(b - 1);
      const double* bp = m->body_pos + 3*b;
      const int j0 = 3*b - 1;
      double* xb = d->xpos + 3*b;
      double vec[3], qmid[4];
      MulMatVec3(vec, Rp, bp);
      xb[0] = pp[0] + vec[0]; xb[1] = pp[1] + vec[1]; xb[2] = pp[2] + vec[2];
      mju_rotVecQuat(d->xaxis + 3*j0, axX, d->xquat + 4*(b - 1));
      const double* axj = d->xaxis + 3*j0;
      const double qpj = qp[j0];
      xb[0] += axj[0]*qpj; xb[1] += axj[1]*qpj; xb[2] += axj[2]*qpj;
      for (int k = 0; k < 3; ++k) {
        d->xanchor[3*(j0+k)]   = xb[0];
        d->xanchor[3*(j0+k)+1] = xb[1];
        d->xanchor[3*(j0+k)+2] = xb[2];
      }
      mju_rotVecQuat(d->xaxis + 3*(j0+1), axZ, d->xquat + 4*(b - 1));
      mju_axisAngle2Quat(qj, axZ, qp[j0+1]);
      mju_mulQuat(qmid, d->xquat + 4*(b - 1), qj);
      mju_rotVecQuat(d->xaxis + 3*(j0+2), axY, qmid);
      mju_axisAngle2Quat(qj, axY, qp[j0+2]);
      mju_mulQuat(d->xquat + 4*b, qmid, qj);
      mju_normalize4(d->xquat + 4*b);
      mju_quat2Mat(d->xmat + 9*b, d->xquat + 4*b);
    }
    {
      const double* Rp = d->xmat + 9*12;
      const double* pp = d->xpos + 3*12;
      const double* bp = m->body_pos + 3*13;
      double* xb = d->xpos + 3*13;
      double vec[3];
      MulMatVec3(vec, Rp, bp);
      xb[0] = pp[0] + vec[0]; xb[1] = pp[1] + vec[1]; xb[2] = pp[2] + vec[2];
      mju_rotVecQuat(d->xaxis + 3*38, axX, d->xquat + 4*12);
      const double* ax38 = d->xaxis + 3*38;
      const double qp38 = qp[38];
      xb[0] += ax38[0]*qp38; xb[1] += ax38[1]*qp38; xb[2] += ax38[2]*qp38;
      d->xanchor[3*38] = xb[0]; d->xanchor[3*38+1] = xb[1]; d->xanchor[3*38+2] = xb[2];
      std::copy_n(d->xquat + 4*12, 4, d->xquat + 4*13);
      std::copy_n(d->xmat + 9*12, 9, d->xmat + 9*13);
    }

    std::copy_n(d->xpos + 3, 39, d->xipos + 3);
    std::copy_n(d->xquat + 4, 52, d->xiquat + 4);
    std::copy_n(d->xmat + 9, 117, d->ximat + 9);
    std::copy_n(d->xpos + 3, 39, d->geom_xpos + 3);
    std::copy_n(d->xmat + 9, 117, d->geom_xmat + 9);
    for (int k = 0; k < 13; ++k) {
      const int s = ground_sites_[k];
      const int b = k + 1;
      double vec[3];
      MulMatVec3(vec, d->xmat + 9*b, m->site_pos + 3*s);
      d->site_xpos[3*s]   = d->xpos[3*b]   + vec[0];
      d->site_xpos[3*s+1] = d->xpos[3*b+1] + vec[1];
      d->site_xpos[3*s+2] = d->xpos[3*b+2] + vec[2];
#ifndef ORACLARVA_TEST_TRANSMISSION
      std::copy_n(d->xmat + 9*b, 9, d->site_xmat + 9*s);
#endif
    }

    for (int b = 1; b <= 13; ++b) {
      const double bm = m->body_mass[b];
      d->subtree_com[3*b]   = d->xipos[3*b]   * bm;
      d->subtree_com[3*b+1] = d->xipos[3*b+1] * bm;
      d->subtree_com[3*b+2] = d->xipos[3*b+2] * bm;
    }
    d->subtree_com[0] = d->subtree_com[1] = d->subtree_com[2] = 0.0;
    for (int b = 13; b >= 1; --b) {
      const int p = b - 1;
      d->subtree_com[3*p]   += d->subtree_com[3*b];
      d->subtree_com[3*p+1] += d->subtree_com[3*b+1];
      d->subtree_com[3*p+2] += d->subtree_com[3*b+2];
      const double inv = 1.0 / m->body_subtreemass[b];
      d->subtree_com[3*b]   *= inv;
      d->subtree_com[3*b+1] *= inv;
      d->subtree_com[3*b+2] *= inv;
    }
    if (m->body_subtreemass[0] > 0) {
      const double inv0 = 1.0 / m->body_subtreemass[0];
      d->subtree_com[0] *= inv0; d->subtree_com[1] *= inv0; d->subtree_com[2] *= inv0;
    }
    const double* com = d->subtree_com + 3;
    for (int j = 0; j < 39; ++j) {
      double* c = d->cdof + 6*j;
      const double* ax = d->xaxis + 3*j;
      if (m->jnt_type[j] == mjJNT_SLIDE) {
        c[0] = c[1] = c[2] = 0.0;
        c[3] = ax[0]; c[4] = ax[1]; c[5] = ax[2];
      } else {
        c[0] = ax[0]; c[1] = ax[1]; c[2] = ax[2];
        const double* xa = d->xanchor + 3*j;
        const double rx = com[0] - xa[0], ry = com[1] - xa[1], rz = com[2] - xa[2];
        c[3] = ax[1]*rz - ax[2]*ry;
        c[4] = ax[2]*rx - ax[0]*rz;
        c[5] = ax[0]*ry - ax[1]*rx;
      }
    }
    for (int b = 1; b <= 13; ++b) {
      double* cin = d->cinert + 10*b;
      const double* R = d->ximat + 9*b;
      const double* I = m->body_inertia + 3*b;
      const double mass = m->body_mass[b];
      const double dx = d->xipos[3*b]   - com[0];
      const double dy = d->xipos[3*b+1] - com[1];
      const double dz = d->xipos[3*b+2] - com[2];
      double tmp[9];
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) tmp[3*r+c] = R[3*r+c] * I[c];
      auto dotR = [&](int r1, int r2) {
        return (tmp[3*r1]*R[3*r2] + tmp[3*r1+1]*R[3*r2+1]) + tmp[3*r1+2]*R[3*r2+2];
      };
      cin[0] = dotR(0,0) + mass*(dy*dy + dz*dz);
      cin[1] = dotR(1,1) + mass*(dx*dx + dz*dz);
      cin[2] = dotR(2,2) + mass*(dx*dx + dy*dy);
      cin[3] = dotR(1,0) - mass*dx*dy;
      cin[4] = dotR(2,0) - mass*dx*dz;
      cin[5] = dotR(2,1) - mass*dy*dz;
      cin[6] = mass * dx;
      cin[7] = mass * dy;
      cin[8] = mass * dz;
      cin[9] = mass;
    }
  }
  inline void DirectTendonsFromFrames(const mjModel* m, mjData* d) const {
    const double* com = d->subtree_com + 3;
    const double cx = com[0], cy = com[1], cz = com[2];
    if (d->time == 0.0) {
      for (int i = 0; i < N; ++i) {
        d->ten_wrapadr[i] = 2*i;
        d->ten_wrapnum[i] = 2;
        d->wrap_obj[2*i] = d->wrap_obj[2*i+1] = -1;
      }
    }
    for (int b = 2; b < 14; ++b) {
      const int g0 = grp_start_[b], g1 = grp_end_[b];
      if (g0 >= g1) continue;
      const int body_a = b - 1;
      const double* xa = d->xpos + 3*body_a;
      const double* Ra = d->xmat + 9*body_a;
      const double* xb = d->xpos + 3*b;
      const double* Rb = d->xmat + 9*b;
      const int c0 = m->body_dofadr[b];
      const double* w0 = d->cdof + 6*c0;
      const double* w1 = w0 + 6;
      const double* w2 = w0 + 12;
      int p = g0;
#if defined(__aarch64__) || defined(_M_ARM64)
      const float64x2_t xax = vdupq_n_f64(xa[0]), xay = vdupq_n_f64(xa[1]), xaz = vdupq_n_f64(xa[2]);
      const float64x2_t xbx = vdupq_n_f64(xb[0]), xby = vdupq_n_f64(xb[1]), xbz = vdupq_n_f64(xb[2]);
      const float64x2_t vcx = vdupq_n_f64(cx), vcy = vdupq_n_f64(cy), vcz = vdupq_n_f64(cz);
      const float64x2_t ra0 = vdupq_n_f64(Ra[0]), ra1 = vdupq_n_f64(Ra[1]), ra2 = vdupq_n_f64(Ra[2]);
      const float64x2_t ra3 = vdupq_n_f64(Ra[3]), ra4 = vdupq_n_f64(Ra[4]), ra5 = vdupq_n_f64(Ra[5]);
      const float64x2_t ra6 = vdupq_n_f64(Ra[6]), ra7 = vdupq_n_f64(Ra[7]), ra8 = vdupq_n_f64(Ra[8]);
      const float64x2_t rb0 = vdupq_n_f64(Rb[0]), rb1 = vdupq_n_f64(Rb[1]), rb2 = vdupq_n_f64(Rb[2]);
      const float64x2_t rb3 = vdupq_n_f64(Rb[3]), rb4 = vdupq_n_f64(Rb[4]), rb5 = vdupq_n_f64(Rb[5]);
      const float64x2_t rb6 = vdupq_n_f64(Rb[6]), rb7 = vdupq_n_f64(Rb[7]), rb8 = vdupq_n_f64(Rb[8]);
      const float64x2_t w0_3 = vdupq_n_f64(w0[3]), w0_4 = vdupq_n_f64(w0[4]), w0_5 = vdupq_n_f64(w0[5]);
      const float64x2_t w1_0 = vdupq_n_f64(w1[0]), w1_1 = vdupq_n_f64(w1[1]), w1_2 = vdupq_n_f64(w1[2]);
      const float64x2_t w1_3 = vdupq_n_f64(w1[3]), w1_4 = vdupq_n_f64(w1[4]), w1_5 = vdupq_n_f64(w1[5]);
      const float64x2_t w2_0 = vdupq_n_f64(w2[0]), w2_1 = vdupq_n_f64(w2[1]), w2_2 = vdupq_n_f64(w2[2]);
      const float64x2_t w2_3 = vdupq_n_f64(w2[3]), w2_4 = vdupq_n_f64(w2[4]), w2_5 = vdupq_n_f64(w2[5]);
      const float64x2_t vone = vdupq_n_f64(1.0);
      const float64x2_t vminval = vdupq_n_f64(mjMINVAL);
      for (; p + 1 < g1; p += 2) {
        const float64x2_t pax = vld1q_f64(&soa_pax_[p]), pay = vld1q_f64(&soa_pay_[p]), paz = vld1q_f64(&soa_paz_[p]);
        const float64x2_t pbx = vld1q_f64(&soa_pbx_[p]), pby = vld1q_f64(&soa_pby_[p]), pbz = vld1q_f64(&soa_pbz_[p]);
        const float64x2_t ax = vaddq_f64(xax, vaddq_f64(vaddq_f64(vmulq_f64(ra0, pax), vmulq_f64(ra1, pay)), vmulq_f64(ra2, paz)));
        const float64x2_t ay = vaddq_f64(xay, vaddq_f64(vaddq_f64(vmulq_f64(ra3, pax), vmulq_f64(ra4, pay)), vmulq_f64(ra5, paz)));
        const float64x2_t az = vaddq_f64(xaz, vaddq_f64(vaddq_f64(vmulq_f64(ra6, pax), vmulq_f64(ra7, pay)), vmulq_f64(ra8, paz)));
        const float64x2_t bx = vaddq_f64(xbx, vaddq_f64(vaddq_f64(vmulq_f64(rb0, pbx), vmulq_f64(rb1, pby)), vmulq_f64(rb2, pbz)));
        const float64x2_t by = vaddq_f64(xby, vaddq_f64(vaddq_f64(vmulq_f64(rb3, pbx), vmulq_f64(rb4, pby)), vmulq_f64(rb5, pbz)));
        const float64x2_t bz = vaddq_f64(xbz, vaddq_f64(vaddq_f64(vmulq_f64(rb6, pbx), vmulq_f64(rb7, pby)), vmulq_f64(rb8, pbz)));
        float64x2_t ux = vsubq_f64(bx, ax), uy = vsubq_f64(by, ay), uz = vsubq_f64(bz, az);
        const float64x2_t len = vsqrtq_f64(vaddq_f64(vaddq_f64(vmulq_f64(ux, ux), vmulq_f64(uy, uy)), vmulq_f64(uz, uz)));
        const uint64x2_t ok = vcgeq_f64(len, vminval);
        const float64x2_t inv = vdivq_f64(vone, len);
        ux = vbslq_f64(ok, vmulq_f64(ux, inv), vone);
        uy = vbslq_f64(ok, vmulq_f64(uy, inv), vdupq_n_f64(0.0));
        uz = vbslq_f64(ok, vmulq_f64(uz, inv), vdupq_n_f64(0.0));
        const float64x2_t rx = vsubq_f64(bx, vcx), ry = vsubq_f64(by, vcy), rz = vsubq_f64(bz, vcz);
        // c = 0 (slide: w0[0..2] == 0)
        const float64x2_t j0 = vaddq_f64(vaddq_f64(vmulq_f64(ux, w0_3), vmulq_f64(uy, w0_4)), vmulq_f64(uz, w0_5));
        // c = 1
        const float64x2_t v1x = vaddq_f64(w1_3, vsubq_f64(vmulq_f64(w1_1, rz), vmulq_f64(w1_2, ry)));
        const float64x2_t v1y = vaddq_f64(w1_4, vsubq_f64(vmulq_f64(w1_2, rx), vmulq_f64(w1_0, rz)));
        const float64x2_t v1z = vaddq_f64(w1_5, vsubq_f64(vmulq_f64(w1_0, ry), vmulq_f64(w1_1, rx)));
        const float64x2_t j1 = vaddq_f64(vaddq_f64(vmulq_f64(ux, v1x), vmulq_f64(uy, v1y)), vmulq_f64(uz, v1z));
        // c = 2
        const float64x2_t v2x = vaddq_f64(w2_3, vsubq_f64(vmulq_f64(w2_1, rz), vmulq_f64(w2_2, ry)));
        const float64x2_t v2y = vaddq_f64(w2_4, vsubq_f64(vmulq_f64(w2_2, rx), vmulq_f64(w2_0, rz)));
        const float64x2_t v2z = vaddq_f64(w2_5, vsubq_f64(vmulq_f64(w2_0, ry), vmulq_f64(w2_1, rx)));
        const float64x2_t j2 = vaddq_f64(vaddq_f64(vmulq_f64(ux, v2x), vmulq_f64(uy, v2y)), vmulq_f64(uz, v2z));
        const int id0 = soa_id_[p], id1 = soa_id_[p+1];
        if (id1 == id0 + 1) {
          vst1q_f64(d->ten_length + id0, len);
        } else {
          d->ten_length[id0] = vgetq_lane_f64(len, 0);
          d->ten_length[id1] = vgetq_lane_f64(len, 1);
        }
        d->ten_J[3*id0]   = vgetq_lane_f64(j0, 0); d->ten_J[3*id0+1] = vgetq_lane_f64(j1, 0); d->ten_J[3*id0+2] = vgetq_lane_f64(j2, 0);
        d->ten_J[3*id1]   = vgetq_lane_f64(j0, 1); d->ten_J[3*id1+1] = vgetq_lane_f64(j1, 1); d->ten_J[3*id1+2] = vgetq_lane_f64(j2, 1);
      }
#endif
      for (; p < g1; ++p) {
        const int id = soa_id_[p];
        const double pax = soa_pax_[p], pay = soa_pay_[p], paz = soa_paz_[p];
        const double pbx = soa_pbx_[p], pby = soa_pby_[p], pbz = soa_pbz_[p];
        const double ax = xa[0] + ((Ra[0]*pax + Ra[1]*pay) + Ra[2]*paz);
        const double ay = xa[1] + ((Ra[3]*pax + Ra[4]*pay) + Ra[5]*paz);
        const double az = xa[2] + ((Ra[6]*pax + Ra[7]*pay) + Ra[8]*paz);
        const double bx = xb[0] + ((Rb[0]*pbx + Rb[1]*pby) + Rb[2]*pbz);
        const double by = xb[1] + ((Rb[3]*pbx + Rb[4]*pby) + Rb[5]*pbz);
        const double bz = xb[2] + ((Rb[6]*pbx + Rb[7]*pby) + Rb[8]*pbz);
        double u[3] = {bx - ax, by - ay, bz - az};
        d->ten_length[id] = Normalize3(u);
        const double rx = bx - cx, ry = by - cy, rz = bz - cz;
        d->ten_J[3*id] = u[0]*w0[3] + u[1]*w0[4] + u[2]*w0[5];
        for (int c = 1; c < 3; ++c) {
          const double* w = d->cdof + 6*(c0 + c);
          const double vx = w[3] + (w[1]*rz - w[2]*ry);
          const double vy = w[4] + (w[2]*rx - w[0]*rz);
          const double vz = w[5] + (w[0]*ry - w[1]*rx);
          d->ten_J[3*id + c] = u[0]*vx + u[1]*vy + u[2]*vz;
        }
      }
    }
  }
#endif
#ifdef ORACLARVA_TEST_TRANSMISSION
  inline void Transmission(const mjModel* m, mjData* d) const {
    for (int i = 0; i < N; ++i) {
      d->actuator_length[i] = d->ten_length[i];
      d->moment_rownnz[i] = 3;
      d->moment_rowadr[i] = 3*i;
      d->moment_colind[3*i]   = m->ten_J_colind[3*i];
      d->moment_colind[3*i+1] = m->ten_J_colind[3*i+1];
      d->moment_colind[3*i+2] = m->ten_J_colind[3*i+2];
      d->actuator_moment[3*i]   = d->ten_J[3*i];
      d->actuator_moment[3*i+1] = d->ten_J[3*i+1];
      d->actuator_moment[3*i+2] = d->ten_J[3*i+2];
    }
    int ptr = 3*N;
    const double* com = d->subtree_com + 3;
    for (int k = 0; k < 13; ++k) {
      const int ax = N + 2*k, lat = ax + 1;
      const int s = m->actuator_trnid[2*ax];
      const int b = k + 1;
      const int end = body_dof_end_[b];
      d->actuator_length[ax] = 0.0;
      d->actuator_length[lat] = 0.0;
      const double* sp = d->site_xpos + 3*s;
      const double* Rb = d->xmat + 9*b;
      const double px = sp[0] - com[0], py = sp[1] - com[1], pz = sp[2] - com[2];
      const double rx0 = Rb[0], rx1 = Rb[3], rx2 = Rb[6];
      const double ry0 = Rb[1], ry1 = Rb[4], ry2 = Rb[7];
      const int adr_ax = ptr;
      int nnz_ax = 0;
      for (int j = 0; j < end; ++j) {
        const double* w = d->cdof + 6*j;
        const double vx = w[3] + (w[1]*pz - w[2]*py);
        const double vy = w[4] + (w[2]*px - w[0]*pz);
        const double vz = w[5] + (w[0]*py - w[1]*px);
        const double val = rx0*vx + rx1*vy + rx2*vz;
        if (val != 0.0) {
          d->moment_colind[ptr] = j;
          d->actuator_moment[ptr] = val;
          ++ptr; ++nnz_ax;
        }
      }
      d->moment_rowadr[ax] = adr_ax;
      d->moment_rownnz[ax] = nnz_ax;
      const int adr_lat = ptr;
      int nnz_lat = 0;
      for (int j = 0; j < end; ++j) {
        const double* w = d->cdof + 6*j;
        const double vx = w[3] + (w[1]*pz - w[2]*py);
        const double vy = w[4] + (w[2]*px - w[0]*pz);
        const double vz = w[5] + (w[0]*py - w[1]*px);
        const double val = ry0*vx + ry1*vy + ry2*vz;
        if (val != 0.0) {
          d->moment_colind[ptr] = j;
          d->actuator_moment[ptr] = val;
          ++ptr; ++nnz_lat;
        }
      }
      d->moment_rowadr[lat] = adr_lat;
      d->moment_rownnz[lat] = nnz_lat;
    }
    for (int k = 0; k < 13; ++k) {
      const int act = 486 + k;
      const int b = k + 1;
      d->actuator_length[act] = 0.0;
      double row[39]{};
      int con_count = 0;
      int max_dof = 0;
      for (int c = 0; c < d->ncon; ++c) {
        const auto& con = d->contact[c];
        if (con.efc_address < 0 && con.exclude != 1) continue;
        const int b0 = m->geom_bodyid[con.geom[0]], b1 = m->geom_bodyid[con.geom[1]];
        if (b0 != b && b1 != b) continue;
        const int end = std::max(b0 > 0 ? body_dof_end_[b0] : 0, b1 > 0 ? body_dof_end_[b1] : 0);
        if (end > max_dof) max_dof = end;
        if (con.efc_address >= 0) {
          const int r = con.efc_address;
          const int nrow = (con.dim == 1) ? 1 : 2 * (con.dim - 1);
          const double w = ((b0 == b) ? 1.0 : -1.0) / nrow;
          for (int i = 0; i < nrow; ++i) {
            const double* Ji = d->efc_J + (r + i) * 39;
            for (int j = 0; j < end; ++j) row[j] += w * Ji[j];
          }
        } else {
          // con.exclude == 1: contact at margin boundary without efc row; fall back to contact frame Jacobian.
          const double sign = (b0 == b) ? 1.0 : -1.0;
          const double dx = sign * con.frame[0], dy = sign * con.frame[1], dz = sign * con.frame[2];
          const double px = con.pos[0] - com[0], py = con.pos[1] - com[1], pz = con.pos[2] - com[2];
          for (int j = 0; j < end; ++j) {
            const double* w = d->cdof + 6*j;
            const double vx = w[3] + (w[1]*pz - w[2]*py);
            const double vy = w[4] + (w[2]*px - w[0]*pz);
            const double vz = w[5] + (w[0]*py - w[1]*px);
            row[j] += dx*vx + dy*vy + dz*vz;
          }
        }
        ++con_count;
      }
      const int adr = ptr;
      int nnz = 0;
      if (con_count > 0) {
        if (con_count > 1) {
          const double invc = 1.0 / con_count;
          for (int j = 0; j < max_dof; ++j) row[j] *= invc;
        }
        for (int j = 0; j < max_dof; ++j) {
          const double val = row[j];
          if (val != 0.0) {
            d->moment_colind[ptr] = j;
            d->actuator_moment[ptr] = val;
            ++ptr; ++nnz;
          }
        }
      }
      d->moment_rowadr[act] = adr;
      d->moment_rownnz[act] = nnz;
    }
  }
#endif
#ifdef ORACLARVA_TEST_VELOCITY
  inline void Velocity(const mjModel* m, mjData* d) const {
    mj_comVel(m, d);
    const double* qv = d->qvel;
    for (int i = 0; i < N; ++i) {
      const int c0 = m->ten_J_colind[3*i];
      const double* J = d->ten_J + 3*i;
      const double v = J[0]*qv[c0] + J[1]*qv[c0+1] + J[2]*qv[c0+2];
      d->ten_velocity[i] = v;
      d->actuator_velocity[i] = v;
    }
    for (int act = N; act < 499; ++act) {
      const int adr = d->moment_rowadr[act], nnz = d->moment_rownnz[act];
      const double* val = d->actuator_moment + adr;
      const int* col = d->moment_colind + adr;
      double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      int j = 0;
      for (; j + 4 <= nnz; j += 4) {
        s0 += val[j] * qv[col[j]];
        s1 += val[j+1] * qv[col[j+1]];
        s2 += val[j+2] * qv[col[j+2]];
        s3 += val[j+3] * qv[col[j+3]];
      }
      double s = (s0 + s2) + (s1 + s3);
      for (; j < nnz; ++j) s += val[j] * qv[col[j]];
      d->actuator_velocity[act] = s;
    }
    for (int j = 0; j < 39; ++j) {
      const double sp = m->jnt_stiffness[j] ? (-m->jnt_stiffness[j] * (d->qpos[j] - m->qpos_spring[j])) : 0.0;
      const double dp = m->dof_damping[j] ? (-m->dof_damping[j] * qv[j]) : 0.0;
      d->qfrc_spring[j] = sp;
      d->qfrc_damper[j] = dp;
      d->qfrc_passive[j] = sp + dp;
    }
    mj_rne(m, d, 0, d->qfrc_bias);
    mj_referenceConstraint(m, d);
  }
#endif
#ifdef ORACLARVA_TEST_MAKEM
  static inline void MakeM39(const mjModel* m, mjData* d) {
    double* __restrict crb = d->crb;
    std::copy_n(d->cinert + 10, 130, crb + 10);
    for (int b = 13; b >= 2; --b) {
      double* __restrict p = crb + 10 * (b - 1);
      const double* __restrict c = crb + 10 * b;
#if defined(__aarch64__) || defined(_M_ARM64)
      for (int k = 0; k < 10; k += 2) {
        vst1q_f64(p + k, vaddq_f64(vld1q_f64(p + k), vld1q_f64(c + k)));
      }
#else
      for (int k = 0; k < 10; ++k) p[k] += c[k];
#endif
    }
    const double* __restrict cdof = d->cdof;
    double* __restrict M = d->M;
    for (int i = 0; i < 39; ++i) {
      const int b = m->dof_bodyid[i];
      const double* __restrict I = crb + 10 * b;
      const double* __restrict w = cdof + 6 * i;
      const double f0 = I[0]*w[0] + I[3]*w[1] + I[4]*w[2] - I[8]*w[4] + I[7]*w[5];
      const double f1 = I[3]*w[0] + I[1]*w[1] + I[5]*w[2] + I[8]*w[3] - I[6]*w[5];
      const double f2 = I[4]*w[0] + I[5]*w[1] + I[2]*w[2] - I[7]*w[3] + I[6]*w[4];
      const double f3 = I[8]*w[1] - I[7]*w[2] + I[9]*w[3];
      const double f4 = I[6]*w[2] - I[8]*w[0] + I[9]*w[4];
      const double f5 = I[7]*w[0] - I[6]*w[1] + I[9]*w[5];
      double* __restrict Mi = M + i * (i + 1) / 2;
      for (int j = 0; j <= i; ++j) {
        const double* __restrict wj = cdof + 6 * j;
        const double s0 = f0 * wj[0], s1 = f1 * wj[1], s2 = f2 * wj[2], s3 = f3 * wj[3];
        Mi[j] = (((s0 + s2) + (s1 + s3)) + (f4 * wj[4] + f5 * wj[5]));
      }
      Mi[i] += m->dof_armature[i];
    }
  }
#endif
#ifdef ORACLARVA_PROFILE_MUJOCO
  std::array<double,8> step_us{};
#endif
  inline void Step1(const mjModel* m, mjData* d) {
    if(d->time==0 && (mj_version()!=4001000 || mjcb_control || m->nsensor || m->nplugin ||
        m->nflex || m->opt.enableflags ||
#ifdef ORACLARVA_SINGLE_TREE
        (m->opt.disableflags & ~mjDSBL_ISLAND) ||
#else
        m->opt.disableflags ||
#endif
        m->nJmom!=2481 ||
        m->opt.integrator!=mjINT_IMPLICITFAST || !Prepare(m)))
      throw std::runtime_error("Unsupported two-site research model");
#ifdef ORACLARVA_PROFILE_MUJOCO
    auto then=std::chrono::steady_clock::now();
    auto mark=[&](int i) {
      const auto now=std::chrono::steady_clock::now();
      step_us[i]+=std::chrono::duration<double,std::micro>(now-then).count();
      then=now;
    };
#else
    auto mark=[](int){};
#endif
#ifdef ORACLARVA_TEST_KINEMATICS
    KinematicsComPos(m, d);
    mark(0);
    DirectTendonsFromFrames(m, d);
#else
    mj_checkPos(m,d);
    mj_checkVel(m,d);
    mj_kinematics(m,d);
    mj_comPos(m,d);
    mj_camlight(m,d);
    mj_flex(m,d);
    mark(0);
#ifdef ORACLARVA_TEST_FUSED_TENDON
    if(fused) {
#ifdef ORACLARVA_TEST_DIRECT_TENDON
      DirectTendons(m,d);
#else
      FusedTendons(m,d);
#endif
    } else
#endif
    {
      Geometry(d);
      mark(1);
      Jacobian(m,d);
      mark(2);
      std::memcpy(d->ten_length,out.length,sizeof out.length);
      std::memcpy(d->ten_J,out.jac,sizeof out.jac);
      std::memcpy(d->ten_wrapadr,out.adr,sizeof out.adr);
      std::memcpy(d->ten_wrapnum,out.count,sizeof out.count);
      std::memcpy(d->wrap_obj,out.obj,sizeof out.obj);
      std::memcpy(d->wrap_xpos,out.pos,sizeof out.pos);
    }
#endif
    mark(3);
#ifdef ORACLARVA_TEST_MAKEM
    MakeM39(m, d);
#else
    mj_makeM(m,d);
#endif
    mj_factorM(m,d);
    mark(4);
    mj_collision(m,d);
    mj_makeConstraint(m,d);
#ifndef ORACLARVA_SINGLE_TREE
    mj_island(m,d);
#endif
    mj_projectConstraint(m,d);
    mark(5);
#ifdef ORACLARVA_TEST_TRANSMISSION
    Transmission(m, d);
#else
    mj_transmission(m,d);
#endif
    mark(6);
#ifdef ORACLARVA_TEST_VELOCITY
    Velocity(m, d);
#else
    mj_sensorPos(m,d);
    mj_fwdVelocity(m,d);
    mj_sensorVel(m,d);
#endif
    mark(7);
  }
#endif
};
}  // namespace oraclarva::two_site
