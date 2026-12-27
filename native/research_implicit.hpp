#pragma once
#if defined(__ANDROID__) && (!defined(ORACLARVA_DEVICE_IMPLICIT_DEBUG) || defined(NDEBUG))
#error Implicit kernels require explicit debug specialization
#endif
// Seed 0 Step 98 host experiment only. Original MuJoCo constraint solver and LDL solve.
#include <mujoco/mujoco.h>
#include <algorithm>
#ifdef ORACLARVA_PROFILE_MUJOCO
#include <chrono>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <array>
#include <cmath>
#include <memory>
#include <stdexcept>
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace oraclarva::implicit_test {
constexpr int nv=39, na=460;
struct Workspace {
  std::unique_ptr<mjData,decltype(&mj_deleteData)> scratch{nullptr,mj_deleteData};

#if defined(ORACLARVA_TEST_SOLVER) || defined(ORACLARVA_TEST_FACTORM)
  static inline void FactorM39(double* __restrict qLD, double* __restrict qLDiagInv) {
    for (int i = nv - 1; i >= 0; --i) {
      double* __restrict Li = qLD + i * (i + 1) / 2;
      const double invD = 1.0 / Li[i];
      qLDiagInv[i] = invD;
      for (int k = 0; k < i; ++k) {
        const double lk_raw = Li[k];
        if (lk_raw == 0.0) continue;
        const double lik = lk_raw * invD;
        double* __restrict Lk = qLD + k * (k + 1) / 2;
#if defined(__aarch64__) || defined(_M_ARM64)
        const float64x2_t vlik = vdupq_n_f64(lik);
        int j = 0;
        for (; j + 1 <= k; j += 2) {
          vst1q_f64(Lk + j, vsubq_f64(vld1q_f64(Lk + j), vmulq_f64(vlik, vld1q_f64(Li + j))));
        }
        if (j <= k) Lk[j] -= lik * Li[j];
#else
        for (int j = 0; j <= k; ++j) Lk[j] -= lik * Li[j];
#endif
      }
#if defined(__aarch64__) || defined(_M_ARM64)
      const float64x2_t vinvD = vdupq_n_f64(invD);
      int k = 0;
      for (; k + 1 < i; k += 2) vst1q_f64(Li + k, vmulq_f64(vld1q_f64(Li + k), vinvD));
      if (k < i) Li[k] *= invD;
#else
      for (int k = 0; k < i; ++k) Li[k] *= invD;
#endif
    }
  }

  static inline void SolveM39(const double* __restrict qLD, const double* __restrict qLDiagInv,
                              double* __restrict x, const double* __restrict b) {
    for (int i = 0; i < nv; ++i) x[i] = b[i];
    for (int i = nv - 1; i >= 0; --i) {
      const double* __restrict Li = qLD + i * (i + 1) / 2;
      const double xi = x[i];
#if defined(__aarch64__) || defined(_M_ARM64)
      const float64x2_t vxi = vdupq_n_f64(xi);
      int j = 0;
      for (; j + 1 < i; j += 2) {
        vst1q_f64(x + j, vsubq_f64(vld1q_f64(x + j), vmulq_f64(vld1q_f64(Li + j), vxi)));
      }
      if (j < i) x[j] -= Li[j] * xi;
#else
      for (int j = 0; j < i; ++j) x[j] -= Li[j] * xi;
#endif
    }
    for (int i = 0; i < nv; ++i) x[i] *= qLDiagInv[i];
    for (int i = 0; i < nv; ++i) {
      const double* __restrict Li = qLD + i * (i + 1) / 2;
      double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
      int j = 0;
      for (; j + 4 <= i; j += 4) {
        s0 += Li[j] * x[j];
        s1 += Li[j+1] * x[j+1];
        s2 += Li[j+2] * x[j+2];
        s3 += Li[j+3] * x[j+3];
      }
      double s = (s0 + s2) + (s1 + s3);
      for (; j < i; ++j) s += Li[j] * x[j];
      x[i] -= s;
    }
  }
#endif
#ifdef ORACLARVA_TEST_SOLVER
  static constexpr int kStride = 40;
  std::array<int, 14> body_dof_end_{};

  static inline void MulM39(const double* __restrict M, const double* __restrict v,
                            double* __restrict res) {
    for (int i = 0; i < nv; ++i) res[i] = 0.0;
    for (int i = 0; i < nv; ++i) {
      const double* __restrict Mi = M + i * (i + 1) / 2;
      const double vi = v[i];
      double s = Mi[i] * vi;
      for (int j = 0; j < i; ++j) {
        s += Mi[j] * v[j];
        res[j] += Mi[j] * vi;
      }
      res[i] += s;
    }
  }

  static inline bool LDLTFactor39(double* __restrict U, double* __restrict Ddiag,
                                  double* __restrict invDdiag) {
    for (int i = 0; i < nv; ++i) {
      double* __restrict Ui = U + i * kStride;
      const double di = Ui[i];
      if (di <= mjMINVAL) return false;
      const double inv_d = 1.0 / di;
      Ddiag[i] = di;
      invDdiag[i] = inv_d;
      Ui[i] = 1.0;
      for (int j = i + 1; j < nv; ++j) {
        const double s = Ui[j] * inv_d;
        if (s == 0.0) continue;
        double* __restrict Uj = U + j * kStride;
#if defined(__aarch64__) || defined(_M_ARM64)
        const float64x2_t vs = vdupq_n_f64(s);
        int k = j;
        for (; k + 1 < nv; k += 2) {
          vst1q_f64(Uj + k, vsubq_f64(vld1q_f64(Uj + k), vmulq_f64(vs, vld1q_f64(Ui + k))));
        }
        if (k < nv) Uj[k] -= s * Ui[k];
#else
        for (int k = j; k < nv; ++k) Uj[k] -= s * Ui[k];
#endif
      }
#if defined(__aarch64__) || defined(_M_ARM64)
      const float64x2_t vinv = vdupq_n_f64(inv_d);
      int k = i + 1;
      for (; k + 1 < nv; k += 2) vst1q_f64(Ui + k, vmulq_f64(vld1q_f64(Ui + k), vinv));
      if (k < nv) Ui[k] *= inv_d;
#else
      for (int k = i + 1; k < nv; ++k) Ui[k] *= inv_d;
#endif
    }
    return true;
  }

  static inline void LDLTSolve39(const double* __restrict U, const double* __restrict invDdiag,
                                 double* __restrict x, const double* __restrict rhs) {
    for (int i = 0; i < nv; ++i) x[i] = rhs[i];
    for (int i = 0; i < nv; ++i) {
      const double* __restrict Ui = U + i * kStride;
      const double xi = x[i];
#if defined(__aarch64__) || defined(_M_ARM64)
      const float64x2_t vxi = vdupq_n_f64(xi);
      int k = i + 1;
      for (; k + 1 < nv; k += 2) {
        vst1q_f64(x + k, vsubq_f64(vld1q_f64(x + k), vmulq_f64(vld1q_f64(Ui + k), vxi)));
      }
      if (k < nv) x[k] -= Ui[k] * xi;
#else
      for (int k = i + 1; k < nv; ++k) x[k] -= Ui[k] * xi;
#endif
    }
    for (int i = 0; i < nv; ++i) x[i] *= invDdiag[i];
    for (int i = nv - 1; i >= 0; --i) {
      const double* __restrict Ui = U + i * kStride;
      double s = x[i];
#if defined(__aarch64__) || defined(_M_ARM64)
      float64x2_t acc = vdupq_n_f64(0.0);
      int k = i + 1;
      for (; k + 1 < nv; k += 2) {
        acc = vaddq_f64(acc, vmulq_f64(vld1q_f64(Ui + k), vld1q_f64(x + k)));
      }
      s -= (vgetq_lane_f64(acc, 0) + vgetq_lane_f64(acc, 1));
      if (k < nv) s -= Ui[k] * x[k];
#else
      for (int k = i + 1; k < nv; ++k) s -= Ui[k] * x[k];
#endif
      x[i] = s;
    }
  }

  template <bool FlgPlus>
  static inline bool LDLTUpdate39(double* __restrict U, double* __restrict Ddiag,
                                  double* __restrict invDdiag, double* __restrict v,
                                  double alpha_val) {
    double a = FlgPlus ? alpha_val : -alpha_val;
    for (int j = 0; j < nv; ++j) {
      const double vj = v[j];
      if (vj == 0.0) continue;
      const double d_old = Ddiag[j];
      const double p = a * vj;
      const double d_new = d_old + p * vj;
      if (d_new <= mjMINVAL) return false;
      const double inv_d_new = 1.0 / d_new;
      Ddiag[j] = d_new;
      invDdiag[j] = inv_d_new;
      const double b = p * inv_d_new;
      a = (d_old * inv_d_new) * a;
      double* __restrict Uj = U + j * kStride;
#if defined(__aarch64__) || defined(_M_ARM64)
      const float64x2_t vvj = vdupq_n_f64(vj);
      const float64x2_t vb = vdupq_n_f64(b);
      int k = j + 1;
      for (; k + 1 < nv; k += 2) {
        const float64x2_t uk = vld1q_f64(Uj + k);
        const float64x2_t vk = vsubq_f64(vld1q_f64(v + k), vmulq_f64(vvj, uk));
        vst1q_f64(v + k, vk);
        vst1q_f64(Uj + k, vaddq_f64(uk, vmulq_f64(vb, vk)));
      }
      if (k < nv) {
        const double uk = Uj[k];
        const double vk = v[k] - vj * uk;
        v[k] = vk;
        Uj[k] = uk + b * vk;
      }
#else
      for (int k = j + 1; k < nv; ++k) {
        const double uk = Uj[k];
        const double vk = v[k] - vj * uk;
        v[k] = vk;
        Uj[k] = uk + b * vk;
      }
#endif
    }
    return true;
  }

  inline bool SolvePrimal39(const mjModel* m, mjData* d) const {
    const int nefc = d->nefc;
    if (nefc == 0) {
      std::copy_n(d->qacc_smooth, nv, d->qacc);
      std::fill_n(d->qfrc_constraint, nv, 0.0);
      d->solver_niter[0] = 0;
      return true;
    }
    if (nefc > 64) return false;
    int row_end[64];
    for (int r = 0; r < nefc; ++r) {
      if (d->efc_type[r] != mjCNSTR_CONTACT_PYRAMIDAL) return false;
      const int con = d->efc_id[r];
      const int b1 = m->geom_bodyid[d->contact[con].geom[1]];
      row_end[r] = b1 > 0 ? body_dof_end_[b1] : nv;
    }

    const double* __restrict M = d->M;
    const double* __restrict J = d->efc_J;
    const double* __restrict D = d->efc_D;
    const double* __restrict aref = d->efc_aref;
    const double* __restrict qfrc_smooth = d->qfrc_smooth;
    const double* __restrict qacc_smooth = d->qacc_smooth;

    double jar[64], jar_warm[64], Jv[64];
    double Ma[nv], Ma_warm[nv], Mv[nv];
    double qacc[nv], search[nv], grad[nv];
    double Ddiag[nv], invDdiag[nv];
    alignas(16) double U[nv * kStride];

    double cost_smooth = 0.0;
    for (int r = 0; r < nefc; ++r) {
      const double* __restrict Jr = J + r * nv;
      const int end = row_end[r];
      double s = 0.0;
      for (int k = 0; k < end; ++k) s += Jr[k] * qacc_smooth[k];
      const double b = s - aref[r];
      d->efc_b[r] = b;
      jar[r] = b;
      if (b < 0.0) cost_smooth += 0.5 * D[r] * b * b;
    }

    bool use_warm = false;
    if (!(m->opt.disableflags & mjDSBL_WARMSTART)) {
      const double* __restrict warm = d->qacc_warmstart;
      MulM39(M, warm, Ma_warm);
      double cost_warm = 0.0;
      for (int i = 0; i < nv; ++i)
        cost_warm += 0.5 * (warm[i] - qacc_smooth[i]) * (Ma_warm[i] - qfrc_smooth[i]);
      for (int r = 0; r < nefc; ++r) {
        const double* __restrict Jr = J + r * nv;
        const int end = row_end[r];
        double s = 0.0;
        for (int k = 0; k < end; ++k) s += Jr[k] * warm[k];
        const double jw = s - aref[r];
        jar_warm[r] = jw;
        if (jw < 0.0) cost_warm += 0.5 * D[r] * jw * jw;
      }
      if (cost_warm < cost_smooth) use_warm = true;
    }

    if (use_warm) {
      std::copy_n(d->qacc_warmstart, nv, qacc);
      std::copy_n(Ma_warm, nv, Ma);
      std::copy_n(jar_warm, nefc, jar);
    } else {
      std::copy_n(qacc_smooth, nv, qacc);
      std::copy_n(qfrc_smooth, nv, Ma);
    }

    auto update_constraints = [&]() {
      std::fill_n(d->qfrc_constraint, nv, 0.0);
      double c = 0.0;
      for (int i = 0; i < nv; ++i)
        c += 0.5 * (qacc[i] - qacc_smooth[i]) * (Ma[i] - qfrc_smooth[i]);
      for (int r = 0; r < nefc; ++r) {
        const double j = jar[r];
        if (j < 0.0) {
          d->efc_state[r] = mjCNSTRSTATE_QUADRATIC;
          const double f = -D[r] * j;
          d->efc_force[r] = f;
          c += 0.5 * D[r] * j * j;
          const double* __restrict Jr = J + r * nv;
          const int end = row_end[r];
          for (int k = 0; k < end; ++k) d->qfrc_constraint[k] += Jr[k] * f;
        } else {
          d->efc_state[r] = mjCNSTRSTATE_SATISFIED;
          d->efc_force[r] = 0.0;
        }
      }
      for (int i = 0; i < nv; ++i) grad[i] = Ma[i] - qfrc_smooth[i] - d->qfrc_constraint[i];
      return c;
    };

    auto factorize_hessian = [&]() {
      std::fill_n(U, nv * kStride, 0.0);
      for (int i = 0; i < nv; ++i) {
        const double* __restrict Mi = M + i * (i + 1) / 2;
        for (int j = 0; j <= i; ++j) U[j * kStride + i] = Mi[j];
      }
      for (int r = 0; r < nefc; ++r) {
        if (d->efc_state[r] == mjCNSTRSTATE_QUADRATIC) {
          const double dr = D[r];
          const double* __restrict Jr = J + r * nv;
          const int end = row_end[r];
          for (int i = 0; i < end; ++i) {
            const double s = dr * Jr[i];
            if (s == 0.0) continue;
            double* __restrict Ui = U + i * kStride;
#if defined(__aarch64__) || defined(_M_ARM64)
            const float64x2_t vs = vdupq_n_f64(s);
            int k = i;
            for (; k + 1 < end; k += 2) {
              vst1q_f64(Ui + k, vaddq_f64(vld1q_f64(Ui + k), vmulq_f64(vs, vld1q_f64(Jr + k))));
            }
            if (k < end) Ui[k] += s * Jr[k];
#else
            for (int k = i; k < end; ++k) Ui[k] += s * Jr[k];
#endif
          }
        }
      }
      return LDLTFactor39(U, Ddiag, invDdiag);
    };

    double cost = update_constraints();
    const double scale = 1.0 / (m->stat.meaninertia * nv);
    const double tol = m->opt.tolerance;
    {
      double gnorm0 = 0.0;
      for (int i = 0; i < nv; ++i) gnorm0 += grad[i] * grad[i];
      if (std::sqrt(gnorm0) * scale < tol) {
        std::copy_n(qacc, nv, d->qacc);
        d->solver_niter[0] = 0;
        return true;
      }
    }
    if (!factorize_hessian()) return false;

    const int max_iter = m->opt.iterations;
    const int max_ls = m->opt.ls_iterations;
    const double ls_tol = m->opt.ls_tolerance;

    int iter = 0;
    for (; iter < max_iter; ++iter) {
      double neg_grad[nv];
      for (int i = 0; i < nv; ++i) neg_grad[i] = -grad[i];
      LDLTSolve39(U, invDdiag, search, neg_grad);
      MulM39(M, search, Mv);
      for (int r = 0; r < nefc; ++r) {
        const double* __restrict Jr = J + r * nv;
        const int end = row_end[r];
        double s = 0.0;
        for (int k = 0; k < end; ++k) s += Jr[k] * search[k];
        Jv[r] = s;
      }

      double q2 = 0.0, q1 = 0.0, q0 = 0.0;
      for (int i = 0; i < nv; ++i) {
        q2 += 0.5 * search[i] * Mv[i];
        q1 += search[i] * (Ma[i] - qfrc_smooth[i]);
        q0 += 0.5 * (qacc[i] - qacc_smooth[i]) * (Ma[i] - qfrc_smooth[i]);
      }

      auto eval_ls = [&](double alpha, double& c_out, double& d1_out, double& d2_out) {
        c_out = alpha * alpha * q2 + alpha * q1 + q0;
        d1_out = 2.0 * alpha * q2 + q1;
        d2_out = 2.0 * q2;
        for (int r = 0; r < nefc; ++r) {
          const double j = jar[r] + alpha * Jv[r];
          if (j < 0.0) {
            const double dj = D[r] * j;
            const double jv = Jv[r];
            c_out += 0.5 * dj * j;
            d1_out += dj * jv;
            d2_out += D[r] * jv * jv;
          }
        }
      };

      struct Point { double alpha, cost, d1, d2; };
      Point p0{}, p1{}, p2{};
      p0.alpha = 0.0;
      eval_ls(0.0, p0.cost, p0.d1, p0.d2);
      double snorm = 0.0;
      for (int i = 0; i < nv; ++i) snorm += search[i] * search[i];
      snorm = std::sqrt(snorm);
      const double gtol = ls_tol * snorm * m->stat.meaninertia * nv;

      double best_alpha = 0.0;
      if (p0.d1 < 0.0) {
        double alpha = (p0.d2 > mjMINVAL) ? (-p0.d1 / p0.d2) : 0.0;
        p1.alpha = alpha;
        eval_ls(alpha, p1.cost, p1.d1, p1.d2);
        if (std::abs(p1.d1) <= gtol) {
          best_alpha = p1.alpha;
        } else {
          bool bracketed = false;
          if (p1.d1 > 0.0) {
            p2 = p1; p1 = p0; bracketed = true;
            best_alpha = p2.alpha;
          } else {
            p2 = p1;
            for (int ls = 1; ls < max_ls; ++ls) {
              double next_a = p2.alpha - p2.d1 / std::max(p2.d2, mjMINVAL);
              if (next_a <= p2.alpha) next_a = p2.alpha * 2.0 + 1.0;
              p1 = p2; p2.alpha = next_a;
              eval_ls(p2.alpha, p2.cost, p2.d1, p2.d2);
              if (std::abs(p2.d1) <= gtol) { best_alpha = p2.alpha; break; }
              if (p2.d1 > 0.0) { bracketed = true; best_alpha = p2.alpha; break; }
            }
            if (!bracketed && best_alpha == 0.0) best_alpha = p2.alpha;
          }
          if (bracketed) {
            Point p_cur = (std::abs(p1.d1) < std::abs(p2.d1)) ? p1 : p2;
            for (int ls = 2; ls < max_ls; ++ls) {
              double next_a = p_cur.alpha - p_cur.d1 / std::max(p_cur.d2, mjMINVAL);
              if (!(next_a > p1.alpha && next_a < p2.alpha)) next_a = 0.5 * (p1.alpha + p2.alpha);
              p_cur.alpha = next_a;
              eval_ls(next_a, p_cur.cost, p_cur.d1, p_cur.d2);
              if (std::abs(p_cur.d1) <= gtol) { best_alpha = next_a; break; }
              if (p_cur.d1 < 0.0) p1 = p_cur; else p2 = p_cur;
              best_alpha = (std::abs(p1.d1) < std::abs(p2.d1)) ? p1.alpha : p2.alpha;
              if (p2.alpha - p1.alpha <= 1e-14 * (1.0 + std::abs(p1.alpha))) break;
            }
          }
        }
      }

      if (best_alpha == 0.0) break;
      for (int i = 0; i < nv; ++i) {
        qacc[i] += best_alpha * search[i];
        Ma[i] += best_alpha * Mv[i];
      }
      for (int r = 0; r < nefc; ++r) jar[r] += best_alpha * Jv[r];

      int old_state[64];
      std::copy_n(d->efc_state, nefc, old_state);
      const double old_cost = cost;
      cost = update_constraints();

      int nchg = 0;
      for (int r = 0; r < nefc; ++r) if (d->efc_state[r] != old_state[r]) ++nchg;
      if (nchg > 0) {
        bool ok = (nchg <= 4);
        if (ok) {
          for (int r = 0; r < nefc; ++r) {
            if (d->efc_state[r] != old_state[r]) {
              const double* __restrict Jr = J + r * nv;
              alignas(16) double vec[nv];
              const int end = row_end[r];
              for (int k = 0; k < end; ++k) vec[k] = Jr[k];
              for (int k = end; k < nv; ++k) vec[k] = 0.0;
              const bool add = (d->efc_state[r] == mjCNSTRSTATE_QUADRATIC);
              if (!(add ? LDLTUpdate39<true>(U, Ddiag, invDdiag, vec, D[r])
                        : LDLTUpdate39<false>(U, Ddiag, invDdiag, vec, D[r]))) {
                ok = false;
                break;
              }
            }
          }
        }
        if (!ok && !factorize_hessian()) return false;
      }

      const double imp = scale * (old_cost - cost);
      double new_gnorm = 0.0;
      for (int i = 0; i < nv; ++i) new_gnorm += grad[i] * grad[i];
      new_gnorm = std::sqrt(new_gnorm) * scale;
      if (imp < tol || new_gnorm < tol) {
        ++iter;
        break;
      }
    }
    std::copy_n(qacc, nv, d->qacc);
    d->solver_niter[0] = iter;
    return true;
  }
#endif

  inline void Prepare(const mjModel* m) {
    bool ok=mjVERSION_HEADER==4001000 && mj_version()==mjVERSION_HEADER && sizeof(mjtNum)==8 &&
            !mjcb_control && !mjcb_passive && !m->nsensor && !m->nplugin && !m->nflex &&
            !m->opt.enableflags &&
#ifdef ORACLARVA_SINGLE_TREE
            !(m->opt.disableflags & ~mjDSBL_ISLAND) &&
#else
            !m->opt.disableflags &&
#endif
            m->opt.integrator==mjINT_IMPLICITFAST &&
            m->ntendon==460 && m->njnt==nv && m->nJmom==2481 && m->nq==nv && m->nv==nv && m->ntree==1 &&
            m->nC==780 && m->nD==nv*nv && m->na==na && m->nu==499 && m->nactuator==499 &&
            m->nout==499 && !m->opt.density && !m->opt.viscosity && m->opt.timestep==.0001;
    // The specialized derivative excludes nonlinear damping and tendon dynamics.
    for(int i=0;i<m->ntendon && ok;++i) {
      ok=m->tendon_damping[i]==0 && m->tendon_armature[i]==0;
      for(int k=0;k<mjNPOLY && ok;++k) ok=m->tendon_dampingpoly[i*mjNPOLY+k]==0;
    }
    for(int i=0;i<nv && ok;++i) {
      ok=m->D_rowadr[i]==nv*i && m->D_rownnz[i]==nv && m->M_rownnz[i]==i+1 &&
         m->M_rowadr[i]==i*(i+1)/2;
      ok=ok && (m->jnt_type[i]==mjJNT_SLIDE || m->jnt_type[i]==mjJNT_HINGE);
      for(int k=0;k<mjNPOLY && ok;++k) ok=m->dof_dampingpoly[i*mjNPOLY+k]==0;
      for(int j=0;j<nv && ok;++j)
        ok=m->D_colind[i*nv+j]==j && (j>i || m->M_colind[m->M_rowadr[i]+j]==j);
    }
    for(int i=0;i<499 && ok;++i) {
      ok=m->actuator_outadr[i]==i && m->actuator_outnum[i]==1 &&
         m->actuator_ctrladr[i]==i && m->actuator_ctrlnum[i]==1 &&
         (i<na || m->actuator_dyntype[i]==mjDYN_NONE) &&
         m->actuator_gaintype[i]==mjGAIN_FIXED &&
         m->actuator_biastype[i]==(i>=na && i<486 ? mjBIAS_AFFINE : mjBIAS_NONE);
      if(i<na)
        ok=ok && m->actuator_dyntype[i]==mjDYN_FILTEREXACT && m->actuator_actadr[i]==i &&
           !m->actuator_actlimited[i] && m->actuator_dynprm[mjNDYN*i]==.035;
    }
    if(!ok) throw std::runtime_error("unsupported Step 98 implicit model");
#ifdef ORACLARVA_TEST_SOLVER
    for (int b = 0; b < 14; ++b) body_dof_end_[b] = m->body_dofadr[b] + m->body_dofnum[b];
#endif
    scratch.reset(mj_makeData(m));
    if(!scratch) throw std::bad_alloc();
  }

#ifdef ORACLARVA_TEST_ACTUATION
#if defined(__ANDROID__) && (!defined(ORACLARVA_DEVICE_IMPLICIT_DEBUG) || defined(NDEBUG))
#error Actuation requires specialized Debug physics
#endif
  bool fixed_actuation=false;
#ifndef __ANDROID__
  const bool audit_actuation=std::getenv("ORACLARVA_AUDIT_ACTUATION")!=nullptr;
#endif
  void ValidateActuation(const mjModel* m) const {
    if (m->opt.disableactuator) throw std::runtime_error("disabled actuators");
    for (int i=0;i<499;i++) {
      auto* b=m->actuator_biasprm+i*mjNBIAS;
      if (m->actuator_actearly[i] || m->actuator_forcelimited[i] || m->actuator_delay[i] ||
          !m->actuator_ctrllimited[i] || m->actuator_ctrlrange[2*i]!=0 ||
          m->actuator_ctrlrange[2*i+1]!=1 || b[0] || b[1] || m->actuator_damping[i] ||
          (i<na && m->actuator_actnum[i]!=1))
        throw std::runtime_error("unsupported actuation");
    }
    for (int i=0;i<nv;i++) if(m->jnt_actfrclimited[i] || m->jnt_actgravcomp[i])
      throw std::runtime_error("unsupported joint forces");
    for (int i=0;i<na;i++) if(m->tendon_actfrclimited[i])
      throw std::runtime_error("unsupported tendon force limit");
  }
  inline void FixedActuation(const mjModel* m, mjData* d) const {
    if (d->time==0) ValidateActuation(m);
    for (int i=0;i<na;i++) {
      d->act_dot[i]=(std::clamp(d->ctrl[i],0.,1.)-d->act[i])/.035;
      // MuJoCo adds its zero bias, including when the product is negative zero.
      d->actuator_force[i]=m->actuator_gainprm[i*mjNGAIN]*d->act[i]+0.;
    }
    for (int i=na;i<499;i++) {
      d->actuator_force[i]=m->actuator_gainprm[i*mjNGAIN]*std::clamp(d->ctrl[i],0.,1.);
      if (i<486) d->actuator_force[i]+=m->actuator_biasprm[i*mjNBIAS+2]*d->actuator_velocity[i];
    }
    std::fill_n(d->qfrc_actuator,nv,0.);
    int first=0;
#if defined(ORACLARVA_TEST_TRIPLE_FORCE) && !defined(__ANDROID__)
    // Two-site tendons address three contiguous child DOFs. Keep each lane's
    // original reduction order, including repeated runs on the same segment.
    if (d->time==0) {
      for (int i=0;i<na;++i) {
        const int col=d->moment_colind[3*i];
        if (m->actuator_trntype[i]!=mjTRN_TENDON || m->actuator_trnid[2*i]!=i ||
            d->moment_rowadr[i]!=3*i || d->moment_rownnz[i]!=3 || col<0 || col>nv-3 ||
            d->moment_colind[3*i+1]!=col+1 || d->moment_colind[3*i+2]!=col+2)
          throw std::runtime_error("unsupported tendon force layout");
      }
    }
    while (first<na) {
      const int col=d->moment_colind[3*first];
      double* q=d->qfrc_actuator+col;
      double x=q[0],y=q[1],z=q[2];
      do {
        const double f=d->actuator_force[first];
        const double* a=d->actuator_moment+3*first;
        x+=a[0]*f;
        y+=a[1]*f;
        z+=a[2]*f;
        ++first;
      } while (first<na && d->moment_colind[3*first]==col);
      q[0]=x; q[1]=y; q[2]=z;
    }
#endif
    for (int i=first;i<499;i++) {
      int begin=d->moment_rowadr[i], end=begin+d->moment_rownnz[i];
      for (int j=begin;j<end;j++)
        d->qfrc_actuator[d->moment_colind[j]]+=d->actuator_moment[j]*d->actuator_force[i];
    }
  }
#endif
#ifdef ORACLARVA_PROFILE_MUJOCO
  std::array<double,6> phase_us{};
#endif
#ifdef ORACLARVA_TEST_DENSE_DERIVATIVE
#if !defined(ORACLARVA_TEST_ACTUATION) || (defined(__ANDROID__) && (!defined(ORACLARVA_DEVICE_IMPLICIT_DEBUG) || defined(NDEBUG)))
#error Dense derivative requires specialized Debug actuation
#endif
  bool dense_derivative=false;
#ifdef __ANDROID__
  static constexpr bool audit_derivative=false;
#else
  const bool audit_derivative=std::getenv("ORACLARVA_AUDIT_DERIVATIVE")!=nullptr;
#endif
  // Expand one sparse actuator at a time so columns are contiguous. Preserve
  // actuator order and (c * moment[j]) * moment[k] even above the diagonal.
#ifdef ORACLARVA_TEST_ZERO_ROWS
#ifdef __ANDROID__
#error Zero-row derivative is a host experiment
#endif
  bool skip_zero_rows=false;
#endif
  template<bool SkipZeros=false>
  static inline void AssembleDense(const mjModel* m,const mjData* d,double* __restrict deriv) {
    for(int i=na;i<486;++i) {
      const double c=m->actuator_biasprm[i*mjNBIAS+2];
      const int begin=d->moment_rowadr[i], end=begin+d->moment_rownnz[i];
      if constexpr (SkipZeros) if (c==0.) continue;
      double columns[nv]{};
#ifdef ORACLARVA_TEST_ZERO_ROWS
      for(int k=begin;k<end;++k) {
        columns[d->moment_colind[k]]=d->actuator_moment[k];
      }
      int j = begin;
#if defined(__aarch64__) || defined(_M_ARM64)
      for (; j + 1 < end; j += 2) {
        const int col0 = d->moment_colind[j], col1 = d->moment_colind[j+1];
        const double s0 = c * d->actuator_moment[j], s1 = c * d->actuator_moment[j+1];
        if constexpr (SkipZeros) {
          if (s0 == 0.0 && s1 == 0.0) continue;
        }
        double* __restrict row0 = deriv + nv * col0;
        double* __restrict row1 = deriv + nv * col1;
        const int lim0 = col0 + 1, lim1 = col1 + 1;
        const int lim_min = std::min(lim0, lim1);
        const float64x2_t vs0 = vdupq_n_f64(s0), vs1 = vdupq_n_f64(s1);
        int k = 0;
        for (; k + 1 < lim_min; k += 2) {
          const float64x2_t ck = vld1q_f64(columns + k);
          vst1q_f64(row0 + k, vaddq_f64(vld1q_f64(row0 + k), vmulq_f64(vs0, ck)));
          vst1q_f64(row1 + k, vaddq_f64(vld1q_f64(row1 + k), vmulq_f64(vs1, ck)));
        }
        for (int k0 = k; k0 < lim0; ++k0) row0[k0] += s0 * columns[k0];
        for (int k1 = k; k1 < lim1; ++k1) row1[k1] += s1 * columns[k1];
      }
#endif
      for(;j<end;++j) {
        const int colj = d->moment_colind[j];
        double* __restrict row=deriv+nv*colj;
        const double scale=c*d->actuator_moment[j];
        if constexpr (SkipZeros) if (scale==0.) continue;
        const int lim = colj + 1;
#if defined(__aarch64__) || defined(_M_ARM64)
        const float64x2_t vs = vdupq_n_f64(scale);
        int k = 0;
        for (; k + 1 < lim; k += 2) {
          vst1q_f64(row + k, vaddq_f64(vld1q_f64(row + k), vmulq_f64(vs, vld1q_f64(columns + k))));
        }
        if (k < lim) row[k] += scale * columns[k];
#else
        for(int k=0;k<lim;++k) row[k]+=scale*columns[k];
#endif
      }
#else
      for(int k=begin;k<end;++k) columns[d->moment_colind[k]]=d->actuator_moment[k];
      for(int j=begin;j<end;++j) {
        double* row=deriv+nv*d->moment_colind[j];
        const double scale=c*d->actuator_moment[j];
        if constexpr (SkipZeros) if (scale==0.) continue;
        for(int k=0;k<nv;++k) row[k]+=scale*columns[k];
      }
#endif
    }
  }
  inline void DenseDerivative(const mjModel* m,const mjData* d,double* deriv) const {
#ifdef ORACLARVA_TEST_ZERO_ROWS
    if (skip_zero_rows) return AssembleDense<true>(m,d,deriv);
#endif
    AssembleDense<>(m,d,deriv);
  }
#endif
  inline void Step2(const mjModel* m,mjData* d) {
#ifdef ORACLARVA_PROFILE_MUJOCO
    using Clock=std::chrono::steady_clock;
    auto previous=Clock::now();
    auto mark=[&](int index) {
      const auto now=Clock::now();
      phase_us[index]+=std::chrono::duration<double,std::micro>(now-previous).count();
      previous=now;
    };
#else
    auto mark=[](int) {};
#endif
    if(d->time==0) Prepare(m);
#ifdef ORACLARVA_TEST_ACTUATION
    if (fixed_actuation) {
      FixedActuation(m,d);
#ifndef __ANDROID__
      if(audit_actuation) {
        auto audit=[&](const double* a,const double* b,int n,const char* label) {
          for(int i=0;i<n;i++) if(std::memcmp(a+i,b+i,sizeof(double))) {
            std::fprintf(stderr,"%s %d %.17g %.17g time %.8g\n",label,i,a[i],b[i],d->time);
            throw std::runtime_error("actuation mismatch");
          }
        };
        std::array<double,na> dot{};
        std::array<double,499> force{};
        std::array<double,nv> q{};
        std::copy_n(d->act_dot,na,dot.begin());
        std::copy_n(d->actuator_force,499,force.begin());
        std::copy_n(d->qfrc_actuator,nv,q.begin());
        mj_fwdActuation(m,d);
        audit(dot.data(),d->act_dot,na,"dot");
        audit(force.data(),d->actuator_force,499,"force");
        audit(q.data(),d->qfrc_actuator,nv,"q");
      }
#endif
    }
    else
#endif
    mj_fwdActuation(m,d);
    mark(0);
#ifdef ORACLARVA_TEST_SOLVER
    for (int i = 0; i < nv; ++i)
      d->qfrc_smooth[i] = d->qfrc_applied[i] - d->qfrc_bias[i] + d->qfrc_passive[i] + d->qfrc_actuator[i];
    SolveM39(d->qLD, d->qLDiagInv, d->qacc_smooth, d->qfrc_smooth);
    mark(1);
    if (!SolvePrimal39(m, d)) mj_fwdConstraint(m, d);
    mark(2);
#else
    mj_fwdAcceleration(m,d);
    mark(1);
    mj_fwdConstraint(m,d);
    mark(2);
#ifndef ORACLARVA_TEST_VELOCITY
    mj_sensorAcc(m,d);
    mj_checkAcc(m,d);
#endif
#endif
    auto* deriv=d->qDeriv;
#ifdef ORACLARVA_TEST_ZERO_ROWS
    if (dense_derivative && !audit_derivative) {
      for (int i = 0; i < nv; ++i) std::fill_n(deriv + i * nv, i + 1, 0.0);
    } else
#endif
    std::fill_n(deriv,nv*nv,0.);
#ifdef ORACLARVA_TEST_DENSE_DERIVATIVE
    if (dense_derivative && !audit_derivative) DenseDerivative(m,d,deriv);
    else
#endif
    for(int i=na;i<486;++i) {
      const double c=m->actuator_biasprm[i*mjNBIAS+2];
      const int begin=d->moment_rowadr[i], end=begin+d->moment_rownnz[i];
      for(int j=begin;j<end;++j) {
        double* row=deriv+nv*d->moment_colind[j];
        const double scale=c*d->actuator_moment[j];
        for(int k=begin;k<end;++k) row[d->moment_colind[k]]+=scale*d->actuator_moment[k];
      }
    }
#if defined(ORACLARVA_TEST_DENSE_DERIVATIVE) && !defined(__ANDROID__)
    if (dense_derivative && audit_derivative) {
      std::array<double,nv*nv> alternate{};
      DenseDerivative(m,d,alternate.data());
      if (std::memcmp(deriv,alternate.data(),sizeof(alternate)))
        throw std::runtime_error("different derivative at "+std::to_string(d->time));
    }
#endif
    const double dt=m->opt.timestep;
#if defined(ORACLARVA_TEST_SOLVER) || defined(ORACLARVA_TEST_FACTORM)
    std::array<double,nv> force{}, acceleration{};
    for(int i=0;i<nv;++i) {
      deriv[nv*i+i]-=m->dof_damping[i];
      const int start=i*(i+1)/2;
      for(int j=0;j<=i;++j) d->qH[start+j]=d->M[start+j]-dt*deriv[i*nv+j];
      force[i]=d->qfrc_smooth[i]+d->qfrc_constraint[i];
    }
    mark(3);
    FactorM39(d->qH, d->qHDiagInv);
    SolveM39(d->qH, d->qHDiagInv, acceleration.data(), force.data());
    mark(4);
#else
    auto* s=scratch.get();
    std::array<double,nv> force{}, acceleration{};
    double* __restrict sM = s->M;
    const double* __restrict dM = d->M;
    for(int i=0;i<nv;++i) {
      deriv[nv*i+i]-=m->dof_damping[i];
      const int start=i*(i+1)/2;
      double* __restrict sMi = sM + start;
      const double* __restrict dMi = dM + start;
      const double* __restrict di_row = deriv + i * nv;
#if defined(__aarch64__) || defined(_M_ARM64)
      const float64x2_t vdt = vdupq_n_f64(dt);
      int j = 0;
      for (; j + 1 <= i; j += 2) {
        vst1q_f64(sMi + j, vsubq_f64(vld1q_f64(dMi + j), vmulq_f64(vdt, vld1q_f64(di_row + j))));
      }
      if (j <= i) sMi[j] = dMi[j] - dt * di_row[j];
#else
      for(int j=0;j<=i;++j) sMi[j]=dMi[j]-dt*di_row[j];
#endif
      force[i]=d->qfrc_smooth[i]+d->qfrc_constraint[i];
    }
    mark(3);
    mj_factorM(m,s);
    mj_solveM(m,s,acceleration.data(),force.data(),1);
    mark(4);
#if !defined(ORACLARVA_TEST_ZERO_ROWS)
    std::copy_n(s->qLD,780,d->qH);
    std::copy_n(s->qLDiagInv,nv,d->qHDiagInv);
#else
    if (!(dense_derivative && !audit_derivative)) {
      std::copy_n(s->qLD,780,d->qH);
      std::copy_n(s->qLDiagInv,nv,d->qHDiagInv);
    }
#endif
#endif
    const double decay=1.-std::exp(-dt/.035);
    for(int i=0;i<na;++i) d->act[i]+=d->act_dot[i]*.035*decay;
    for(int i=0;i<nv;++i) d->qvel[i]+=dt*acceleration[i];
#ifdef ORACLARVA_TEST_SOLVER
    for(int i=0;i<nv;++i) d->qpos[i]+=dt*d->qvel[i];
#else
    mj_integratePos(m,d->qpos,d->qvel,dt);
#endif
    d->time+=dt;
    std::copy_n(d->qacc,nv,d->qacc_warmstart);
    mark(5);
  }
};
}  // namespace oraclarva::implicit_test
