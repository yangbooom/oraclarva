#pragma once
#include <cstdint>

namespace oraclarva {

struct M4BrainSpec {
  std::uint32_t n_neurons;
  std::uint32_t nnz;
  std::uint32_t seed;
  double bg_weight_mv;
  double decay_g;
  const std::uint32_t* indptr;   // length n_neurons + 1
  const std::uint16_t* indices;  // length nnz
  const double* weights;         // length nnz
  const double* bg_prob;         // length n_neurons
  // Transducer & descending/ORN groups
  double transducer_hz;
  double beta;
  double tau_s;
  double inhibition_scale;
  const std::uint32_t* group_ptrs[7];
  std::uint32_t group_sizes[7];
  std::uint64_t pcg_state_lo[2], pcg_state_hi[2];
  std::uint64_t pcg_inc_lo[2], pcg_inc_hi[2];
  const std::uint64_t* ke_double;  // 256
  const double* we_double;         // 256
  const double* fe_double;         // 256
  double ziggurat_exp_r;
};

struct M4ProbeResult {
  double displacement_y_um;
  double displacement_x_um;
  std::int64_t pdm_dn_spikes;
  std::int64_t steering_dn_left;
  std::int64_t steering_dn_right;
  std::int64_t cast_steps;
  std::int64_t mdn_spikes;
  std::int64_t forward_dn_spikes;
};

}  // namespace oraclarva

#if defined(__GNUC__) || defined(__clang__)
#define ORACLARVA_EXPORT __attribute__((visibility("default")))
#else
#define ORACLARVA_EXPORT
#endif

extern "C" ORACLARVA_EXPORT int oraclarva_m4_run_planar_probe(
    const char* bundle_dir,
    const char* cast_path,
    const oraclarva::M4BrainSpec* brain_spec,
    double baseline,
    double gx,
    double gy,
    std::int32_t duration_ms,
    double* out_trace,
    oraclarva::M4ProbeResult* out_result,
    char* err_buf,
    std::int32_t err_buf_len);
