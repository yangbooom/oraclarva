#include "m4_probe_accel.hpp"
#include "research_loop.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace {

void WriteErr(char* err_buf, std::int32_t err_buf_len, const char* msg) {
  if (!err_buf || err_buf_len <= 0) return;
  std::snprintf(err_buf, static_cast<std::size_t>(err_buf_len), "%s", msg ? msg : "unknown error");
}

}  // namespace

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
    std::int32_t err_buf_len) {
  if (!bundle_dir || !cast_path || !brain_spec || !out_result || duration_ms < 1) {
    WriteErr(err_buf, err_buf_len, "invalid probe arguments");
    return 2;
  }
  try {
    oraclarva::ResearchLoop loop(bundle_dir, cast_path, *brain_spec);
#ifdef ORACLARVA_TEST_ZERO_ROWS
    loop.body().EnableZeroRows();
#elif defined(ORACLARVA_TEST_TWO_SITE)
    loop.body().EnableTwoSite();
#endif
#ifdef ORACLARVA_TEST_FUSED_TENDON
    loop.body().SetFusedTendon();
#endif
    const auto init_xyz = loop.body().PositionsMeters();
    double init_sum_x = 0.0;
    double init_sum_y = 0.0;
    for (int i = 0; i < 13; ++i) {
      init_sum_x += init_xyz[3 * i];
      init_sum_y += init_xyz[3 * i + 1];
    }
    const double init_cx = init_sum_x / 13.0;
    const double init_cy = init_sum_y / 13.0;

    std::int64_t left_total = 0;
    std::int64_t right_total = 0;
    std::int64_t mdn_total = 0;
    std::int64_t fwd_total = 0;
    std::int64_t pdm_total = 0;
    std::int64_t cast_steps = 0;
    std::array<double, 46> last_row{};
    oraclarva::ResearchLoop::Timing timing{};
    for (std::int32_t ms = 0; ms < duration_ms; ++ms) {
      last_row = loop.Step(baseline, gx, gy, {}, nullptr, &timing);
      left_total += static_cast<std::int64_t>(timing[0]);
      right_total += static_cast<std::int64_t>(timing[1]);
      mdn_total += static_cast<std::int64_t>(timing[2]);
      fwd_total += static_cast<std::int64_t>(timing[3]);
      pdm_total += static_cast<std::int64_t>(timing[4]);
      if (last_row[45] != 0.0) ++cast_steps;
      if (out_trace) {
        std::copy(last_row.begin(), last_row.end(), out_trace + static_cast<std::size_t>(ms) * 46);
      }
    }
    const auto& pending = loop.odor_loop().pending_counts();
    left_total += pending[0];
    right_total += pending[1];
    mdn_total += pending[2];
    fwd_total += pending[3];
    pdm_total += pending[4];

    // Exact Python scalar summation order: (final_center - initial_center) * 1e6.
    double sum_x = 0.0;
    double sum_y = 0.0;
    for (int i = 0; i < 13; ++i) {
      sum_x += last_row[3 * i];
      sum_y += last_row[3 * i + 1];
    }
    out_result->displacement_x_um = ((sum_x / 13.0) - init_cx) * 1e6;
    out_result->displacement_y_um = ((sum_y / 13.0) - init_cy) * 1e6;
    out_result->steering_dn_left = left_total;
    out_result->steering_dn_right = right_total;
    out_result->mdn_spikes = mdn_total;
    out_result->forward_dn_spikes = fwd_total;
    out_result->pdm_dn_spikes = pdm_total;
    out_result->cast_steps = cast_steps;
    return 0;
  } catch (const std::exception& e) {
    WriteErr(err_buf, err_buf_len, e.what());
    return 1;
  }
}
