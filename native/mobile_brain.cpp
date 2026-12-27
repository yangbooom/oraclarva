#ifdef ORACLARVA_ODOR_CUT
#if !defined(ORACLARVA_PROBE_THIN) || defined(__ANDROID__)
#error "odor cut is a host-only indexed control"
#endif
#include <cstdlib>
#endif
#ifdef ORACLARVA_MEAN_ORN_PROBE
#if !defined(ORACLARVA_PROBE_THIN) || defined(__ANDROID__)
#error "mean ORN intervention requires host thinning probe"
#endif
#include "mean_orn_probe.hpp"
#endif
#if defined(ORACLARVA_PROBE_THIN) && !defined(ORACLARVA_PROBE_COUNTER)
#error "Thinning probe requires indexed positive draws"
#endif
#ifdef ORACLARVA_PROBE_COUNTER
#include "probe_draw.hpp"
#endif
#include "mobile_brain.hpp"
#ifdef ORACLARVA_ALLOCATION_TEST
#include "mobile_alloc_profile.hpp"
#endif

#include <algorithm>
#include <cmath>
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif
#include <fstream>
#include <limits>
#include <stdexcept>

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize ("fp-contract=off")
#endif

namespace oraclarva {
namespace {

constexpr std::size_t kDelay = 18;
constexpr double kRest = -52.0;

template <typename T>
void Read(std::istream& file, T* values, std::size_t count = 1) {
  if (count && !file.read(reinterpret_cast<char*>(values), sizeof(T) * count))
    throw std::runtime_error("truncated brain graph");
}

}  // namespace

MobileBrain::MobileBrain(const std::string& path) {
  // OLBRAIN1 is little-endian for arm64-v8a and x86_64.
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot open brain graph");
  char magic[8];
  Read(input, magic, 8);
  if (std::string(magic, 8) != "OLBRAIN1") throw std::runtime_error("unknown brain graph");
  std::uint32_t n, edges, seed;
  Read(input, &n);
  Read(input, &edges);
  Read(input, &seed);
  Read(input, &bg_weight_);
  Read(input, &decay_);
  if (!n || n > 65536 || edges > 16000000 || !std::isfinite(bg_weight_) ||
      !(decay_ > 0.0 && decay_ < 1.0))
    throw std::runtime_error("invalid brain header");
  input.seekg(0, std::ios::end);
  if (input.tellg() != 36LL + 4LL * (n + 1) + 10LL * edges + 8LL * n)
    throw std::runtime_error("wrong brain file length");
  input.seekg(36);
  offsets_.resize(n + 1);
  targets_.resize(edges);
  weights_.resize(edges);
  bg_.resize(n);
  Read(input, offsets_.data(), n + 1);
  Read(input, targets_.data(), edges);
  Read(input, weights_.data(), edges);
  Read(input, bg_.data(), n);
  InitState(n, edges, seed);
}

#ifdef ORACLARVA_PROBE_ACCEL
MobileBrain::MobileBrain(const M4BrainSpec& spec) {
  const std::uint32_t n = spec.n_neurons, edges = spec.nnz, seed = spec.seed;
  bg_weight_ = spec.bg_weight_mv;
  decay_ = spec.decay_g;
  if (!n || n > 65536 || edges > 16000000 || !std::isfinite(bg_weight_) ||
      !(decay_ > 0.0 && decay_ < 1.0) || !spec.indptr || (edges && (!spec.indices || !spec.weights)) ||
      !spec.bg_prob)
    throw std::runtime_error("invalid brain spec");
  offsets_.assign(spec.indptr, spec.indptr + n + 1);
  targets_.assign(spec.indices, spec.indices + edges);
  weights_.assign(spec.weights, spec.weights + edges);
  bg_.assign(spec.bg_prob, spec.bg_prob + n);
  InitState(n, edges, seed);
}
#endif

void MobileBrain::InitState(std::uint32_t n, std::uint32_t edges, std::uint32_t seed) {
  if (offsets_.front() || offsets_.back() != edges ||
      !std::is_sorted(offsets_.begin(), offsets_.end()))
    throw std::runtime_error("invalid CSR offsets");
  for (std::size_t k = 0; k < edges; ++k)
    if (targets_[k] >= n || !std::isfinite(weights_[k]))
      throw std::runtime_error("invalid brain edge");
#ifdef ORACLARVA_PROBE_COUNTER
  if (seed >= 0x40000000u || n > 4096) throw std::invalid_argument("probe domain");
#endif
#ifdef ORACLARVA_PROBE_THIN
  retention_.assign(n,1.);
#endif
  seed_ = seed;
  rng_.seed(seed);
#ifdef ORACLARVA_F1_BACKGROUND
  if (n!=3108) throw std::invalid_argument("unexpected extension size");
  extension_rng_.seed(seed ^ 0x4f52414eu);
#endif
#ifdef ORACLARVA_PROBE_SEPARATE_STIMULUS
  stimulus_rng_.seed(seed ^ 0x9e3779b9u);
#endif
  v_.assign(n, kRest);
  g_.resize(n);
  ring_.resize(n * kDelay);
  refractory_.resize(n);
  counts_.resize(n);
  fired_.reserve(n);
  next_.assign(n, std::numeric_limits<std::int64_t>::max());
#ifdef ORACLARVA_TEST_BRAIN_OPT
  log_q_.resize(n);
  for (std::size_t i = 0; i < n; ++i)
    log_q_[i] = (bg_[i] > 0 && bg_[i] < 1.0 / 3.0) ? std::log(1.0 - bg_[i]) : 0.0;
#endif
  for (std::size_t i = 0; i < n; ++i) {
    if (!std::isfinite(bg_[i]) || bg_[i] < 0 || (bg_[i] > 0 && bg_[i] < 1e-15))
      throw std::runtime_error("invalid background probability");
#ifdef ORACLARVA_F1_BACKGROUND
    if (bg_[i] > 0) next_[i] = CellGap(i) - 1;
#else
    if (bg_[i] > 0) next_[i] = Gap(bg_[i]) - 1;
#endif
  }
}

// NumPy legacy MT19937 draws 53 bits in this order. std::uniform_real_distribution
// and std::geometric_distribution have no cross-platform stream guarantee.
static double DrawUniform(std::mt19937& stream) {
  const auto high = stream() >> 5;
  const auto low = stream() >> 6;
  return (high * 67108864.0 + low) / 9007199254740992.0;
}

#ifdef ORACLARVA_F1_BACKGROUND
std::int64_t MobileBrain::CellGap(std::size_t i) {
  if(i<3066) return Gap(bg_[i]);
  if(!(bg_[i]>0 && bg_[i]<1./3.)) throw std::invalid_argument("extension probability");
  return static_cast<std::int64_t>(std::ceil(std::log(1.-DrawUniform(extension_rng_)) /
                                            std::log(1.-bg_[i])));
}
#endif

double MobileBrain::Uniform() { return DrawUniform(rng_); }

std::int64_t MobileBrain::Gap(double probability) {
  const double p = std::min(1.0, probability);
  const double u = Uniform();
  const double q = 1.0 - p;
  if (p < 1.0 / 3.0) return static_cast<std::int64_t>(std::ceil(std::log(1.0 - u) / std::log(q)));
  double mass = p, sum = p;
  std::int64_t gap = 1;
  while (u > sum) {
    mass *= q;
    if (sum + mass == sum) break;
    sum += mass;
    ++gap;
  }
  return gap;
}

void MobileBrain::Advance(std::uint32_t ticks, const std::vector<Stimulus>& stimuli) {
  const auto n = v_.size();
  for (std::size_t s = 0; s < stimuli.size(); ++s) {
    const auto& item = stimuli[s];
    if (item.neuron >= n || !std::isfinite(item.rate_hz) || item.rate_hz < 0 ||
        (s && stimuli[s-1].neuron >= item.neuron))
      throw std::invalid_argument("expected sorted unique brain stimuli");
  }
  AdvanceOrdered(ticks, stimuli);
}

void MobileBrain::AdvanceOrdered(std::uint32_t ticks, const std::vector<Stimulus>& stimuli) {
#ifdef ORACLARVA_PROBE_COUNTER
  if (tick_+ticks > (1<<21)) throw std::out_of_range("probe duration");
#endif
  const auto n = v_.size();
  std::fill(counts_.begin(), counts_.end(), 0);
  for (std::uint32_t t = 0; t < ticks; ++t, ++tick_) {
    auto* slot = ring_.data() + (tick_ % kDelay) * n;
#ifdef ORACLARVA_PROBE_COUNTER
#ifdef ORACLARVA_PULSE_CLOCK
    const auto pulse_tick=tick_+pulse_offset_;
    const auto pulse_seed=pulse_seed_.value_or(seed_);
#else
    const auto pulse_tick=tick_;
    const auto pulse_seed=seed_;
#endif
    for (const auto& item : stimuli)
      if (ProbeDraw(pulse_seed,pulse_tick,item.neuron) < item.rate_hz * 0.1 / 1000.0) {
        g_[item.neuron] += 68.75;
#ifdef ORACLARVA_PULSE_CLOCK
        pulse_events_.push_back(static_cast<std::uint32_t>(pulse_tick*4096+item.neuron));
#endif
      }
#else
#ifdef ORACLARVA_PROBE_SEPARATE_STIMULUS
    auto& stimulus_stream = stimulus_rng_;
#else
    auto& stimulus_stream = rng_;
#endif
    for (const auto& item : stimuli)
      if (DrawUniform(stimulus_stream) < item.rate_hz * 0.1 / 1000.0) g_[item.neuron] += 68.75;
#endif
#ifdef ORACLARVA_F1_OBSERVER
    constexpr std::array<std::size_t,2> targets{468,1880};
    if(n!=3066) throw std::invalid_argument("unexpected f1 graph size");
    if(tick_>=10000) for(std::size_t j=0;j<2;++j) {
      const auto cell=targets[j];
      f1_log[j][0]+=slot[cell];
      f1_log[j][1]+=refractory_[cell]>0;
    }
#endif
    fired_.clear();
#ifdef ORACLARVA_TEST_BRAIN_OPT
    {
      double* __restrict g = g_.data();
      double* __restrict v = v_.data();
      double* __restrict s_ptr = slot;
      std::int64_t* __restrict next = next_.data();
      std::uint8_t* __restrict ref = refractory_.data();
      const double* __restrict bg = bg_.data();
      std::int64_t* __restrict cnt = counts_.data();
      const auto t_cur = tick_;
      const double decay = decay_;
      const double bg_w = bg_weight_;
      const double* __restrict log_q = log_q_.data();
      std::size_t i = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
      const float64x2_t vzero = vdupq_n_f64(0.0);
      const float64x2_t vkrest = vdupq_n_f64(kRest);
      const float64x2_t vdt = vdupq_n_f64(0.005);
      const float64x2_t vdecay = vdupq_n_f64(decay);
      const float64x2_t vthresh = vdupq_n_f64(-45.0);
      for (; i + 1 < n; i += 2) {
        if (__builtin_expect(next[i] > t_cur && next[i+1] > t_cur && (ref[i] | ref[i+1]) == 0, 1)) {
          float64x2_t gi = vaddq_f64(vld1q_f64(g + i), vld1q_f64(s_ptr + i));
          vst1q_f64(s_ptr + i, vzero);
          const float64x2_t vold = vld1q_f64(v + i);
          const float64x2_t vi = vaddq_f64(vold, vmulq_f64(vdt, vaddq_f64(vsubq_f64(vkrest, vold), gi)));
          gi = vmulq_f64(gi, vdecay);
          const uint64x2_t spk = vcgeq_f64(vi, vthresh);
          if (__builtin_expect((vgetq_lane_u64(spk, 0) | vgetq_lane_u64(spk, 1)) == 0, 1)) {
            vst1q_f64(v + i, vi);
            vst1q_f64(g + i, gi);
            continue;
          }
          // Fall through: at least one neuron in pair fired; handle exact per-neuron spike
          for (std::size_t j = i; j < i + 2; ++j) {
            double vj = (j == i) ? vgetq_lane_f64(vi, 0) : vgetq_lane_f64(vi, 1);
            double gj = (j == i) ? vgetq_lane_f64(gi, 0) : vgetq_lane_f64(gi, 1);
            if (vj >= -45.0) {
              vj = kRest;
              gj = 0.0;
              ref[j] = 22;
              fired_.push_back(j);
              ++cnt[j];
            }
            v[j] = vj;
            g[j] = gj;
          }
          continue;
        }
        for (std::size_t j = i; j < i + 2; ++j) {
          double gi = g[j] + s_ptr[j];
          s_ptr[j] = 0.0;
          if (__builtin_expect(next[j] <= t_cur, 0)) {
#ifdef ORACLARVA_PROBE_THIN
            if (retention_[j] == 1. || ProbeDraw(seed_^0x80000000u, t_cur, j) < retention_[j])
#endif
              gi += bg_w;
#ifdef ORACLARVA_F1_BACKGROUND
            next[j] = t_cur + CellGap(j);
#else
            if (__builtin_expect(bg[j] < 1.0 / 3.0, 1)) {
              const double u = DrawUniform(rng_);
              next[j] = t_cur + static_cast<std::int64_t>(std::ceil(std::log(1.0 - u) / log_q[j]));
            } else {
              next[j] = t_cur + Gap(bg[j]);
            }
#endif
          }
          if (__builtin_expect(ref[j] != 0, 0)) {
            --ref[j];
            g[j] = gi;
            continue;
          }
          double vi = v[j] + 0.005 * (kRest - v[j] + gi);
          gi *= decay;
          if (__builtin_expect(vi >= -45.0, 0)) {
            vi = kRest;
            gi = 0.0;
            ref[j] = 22;
            fired_.push_back(j);
            ++cnt[j];
          }
          v[j] = vi;
          g[j] = gi;
        }
      }
#endif
      for (; i < n; ++i) {
        double gi = g[i] + s_ptr[i];
        s_ptr[i] = 0.0;
        if (__builtin_expect(next[i] <= t_cur, 0)) {
#ifdef ORACLARVA_PROBE_THIN
          if (retention_[i] == 1. || ProbeDraw(seed_^0x80000000u, t_cur, i) < retention_[i])
#endif
            gi += bg_w;
#ifdef ORACLARVA_F1_BACKGROUND
          next[i] = t_cur + CellGap(i);
#else
          if (__builtin_expect(bg[i] < 1.0 / 3.0, 1)) {
            const double u = DrawUniform(rng_);
            next[i] = t_cur + static_cast<std::int64_t>(std::ceil(std::log(1.0 - u) / log_q[i]));
          } else {
            next[i] = t_cur + Gap(bg[i]);
          }
#endif
        }
        if (__builtin_expect(ref[i] != 0, 0)) {
          --ref[i];
          g[i] = gi;
          continue;
        }
        double vi = v[i] + 0.005 * (kRest - v[i] + gi);
        gi *= decay;
        if (__builtin_expect(vi >= -45.0, 0)) {
          vi = kRest;
          gi = 0.0;
          ref[i] = 22;
          fired_.push_back(i);
          ++cnt[i];
        }
        v[i] = vi;
        g[i] = gi;
      }
    }
#else
    for (std::size_t i = 0; i < n; ++i) {
      g_[i] += slot[i];
      slot[i] = 0;
      if (next_[i] <= tick_) {
#ifdef ORACLARVA_PROBE_THIN
        // Schedule all candidate events, even those suppressed by sensory input.
        if (retention_[i] == 1. || ProbeDraw(seed_^0x80000000u,tick_,i)<retention_[i])
#endif
          g_[i] += bg_weight_;
#ifdef ORACLARVA_F1_BACKGROUND
        next_[i] = tick_ + CellGap(i);
#else
        next_[i] = tick_ + Gap(bg_[i]);
#endif
      }
      if (refractory_[i]) {
        --refractory_[i];
        continue;  // Incoming g accumulates but does not decay while refractory.
      }
      v_[i] += 0.005 * (kRest - v_[i] + g_[i]);
      g_[i] *= decay_;
      if (v_[i] >= -45.0) {
        v_[i] = kRest;
        g_[i] = 0;
        refractory_[i] = 22;
        fired_.push_back(i);
        ++counts_[i];
      }
    }
#endif
#ifdef ORACLARVA_ALLOCATION_TEST
    allocations.Spike(300000+tick_);
    for (auto id : fired_) allocations.Spike(id);
#endif
#ifdef ORACLARVA_F1_OBSERVER
    if(tick_>=10000) for(std::size_t j=0;j<2;++j) {
      const auto cell=targets[j];
      f1_log[j][2]+=v_[cell]-kRest;
      f1_log[j][3]+=v_[cell]>=-46.;
      f1_log[j][4]+=refractory_[cell]==22;
    }
#endif
    // Deliver only after the entire current slot has been consumed.
    for (auto pre : fired_) {
      for (auto k = offsets_[pre]; k < offsets_[pre+1]; ++k)
        slot[targets_[k]] += weights_[k];
      if (plastic_) plastic_->Spike(pre, slot);
    }
    if (plastic_) plastic_->Tick();
  }
}

MobileOdorLoop::MobileOdorLoop(const std::string& graph, const std::string& channels)
    : brain_(graph), baseline_(brain_.bg_) {
  std::ifstream file(channels, std::ios::binary);
  char magic[8];
  Read(file, magic, 8);
  std::uint32_t seed;
  Read(file, &seed);
  if (std::string(magic, 8) != "OLORN001" || seed != brain_.seed_)
    throw std::runtime_error("wrong odor channels or seed");
  Read(file, &gain_);
  Read(file, &beta_);
  Read(file, &tau_);
  Read(file, &inhibition_);
  if (!(gain_ > 0 && tau_ > 0 && inhibition_ > 0 && std::isfinite(beta_) &&
        std::isfinite(gain_) && std::isfinite(tau_) && std::isfinite(inhibition_)))
    throw std::runtime_error("invalid transducer parameters");
  for (auto& group : groups_) {
    std::uint32_t size;
    Read(file, &size);
    if (size > baseline_.size()) throw std::runtime_error("oversized odor group");
    group.resize(size);
    Read(file, group.data(), size);
    for (auto neuron : group)
      if (neuron >= baseline_.size()) throw std::runtime_error("unknown odor neuron");
  }
  for (auto& generator : rng_) {
    Read(file, &generator.state);
    Read(file, &generator.increment);
  }
  Read(file, cutoff_.data(), 256);
  Read(file, width_.data(), 256);
  Read(file, density_.data(), 256);
  Read(file, &tail_);
  if (file.peek() != std::char_traits<char>::eof()) throw std::runtime_error("extra odor data");
  InitChannels();
}

#ifdef ORACLARVA_PROBE_ACCEL
MobileOdorLoop::MobileOdorLoop(const M4BrainSpec& spec)
    : brain_(spec), baseline_(brain_.bg_) {
  gain_ = spec.transducer_hz;
  beta_ = spec.beta;
  tau_ = spec.tau_s;
  inhibition_ = spec.inhibition_scale;
  if (!(gain_ > 0 && tau_ > 0 && inhibition_ > 0 && std::isfinite(beta_) &&
        std::isfinite(gain_) && std::isfinite(tau_) && std::isfinite(inhibition_)))
    throw std::runtime_error("invalid transducer parameters");
  for (std::size_t g = 0; g < groups_.size(); ++g) {
    const std::uint32_t size = spec.group_sizes[g];
    if (size > baseline_.size()) throw std::runtime_error("oversized odor group");
    if (size && !spec.group_ptrs[g]) throw std::runtime_error("null odor group");
    groups_[g].assign(spec.group_ptrs[g], spec.group_ptrs[g] + size);
    for (auto neuron : groups_[g])
      if (neuron >= baseline_.size()) throw std::runtime_error("unknown odor neuron");
  }
  for (std::size_t side = 0; side < 2; ++side) {
    rng_[side].state = (static_cast<unsigned __int128>(spec.pcg_state_hi[side]) << 64) | spec.pcg_state_lo[side];
    rng_[side].increment = (static_cast<unsigned __int128>(spec.pcg_inc_hi[side]) << 64) | spec.pcg_inc_lo[side];
  }
  if (!spec.ke_double || !spec.we_double || !spec.fe_double)
    throw std::runtime_error("missing ziggurat tables");
  std::copy_n(spec.ke_double, 256, cutoff_.begin());
  std::copy_n(spec.we_double, 256, width_.begin());
  std::copy_n(spec.fe_double, 256, density_.begin());
  tail_ = spec.ziggurat_exp_r;
  InitChannels();
}
#endif

void MobileOdorLoop::InitChannels() {
  for (std::size_t side = 0; side < 2; ++side) {
    sensory_[side][2] = 1.0;
    for (auto i : groups_[side])
      if (baseline_[i] >= 1.0/3.0) throw std::runtime_error("expected low-rate ORN input");
  }
#ifdef ORACLARVA_MEAN_ORN_PROBE
  for (int side=0;side<2;++side) {
    if (groups_[side].size()!=3) throw std::runtime_error("expected three ORNs per side");
    for(auto id:groups_[side])
      if(baseline_[id]!=baseline_[groups_[0][0]]) throw std::runtime_error("unequal ORN backgrounds");
  }
#endif
  rates_.reserve(groups_[0].size()+groups_[1].size());
}

std::uint64_t MobileOdorLoop::Pcg::Draw() {
  constexpr auto multiplier =
      (static_cast<unsigned __int128>(0x2360ed051fc65da4ULL) << 64) | 0x4385df649fccf645ULL;
  state = state * multiplier + increment;
  const auto bits = static_cast<std::uint64_t>(state ^ (state >> 64));
  const auto rotation = static_cast<unsigned>(state >> 122);
  return (bits >> rotation) | (bits << ((64 - rotation) & 63));
}

double MobileOdorLoop::Pcg::Uniform() { return (Draw() >> 11) * 0x1p-53; }

double MobileOdorLoop::Exponential(Pcg& rng) {
  // 256-layer exponential ziggurat. Consume an extra draw only on rejection.
  for (int attempt = 0; attempt < 128; ++attempt) {
    const auto draw = rng.Draw();
    const auto layer = (draw >> 3) & 255;
    const auto point = draw >> 11;
    const auto x = point * width_[layer];
    if (point < cutoff_[layer]) return x;
    if (!layer) return tail_ - std::log1p(-rng.Uniform());
    const auto y = density_[layer] + rng.Uniform() * (density_[layer-1] - density_[layer]);
    if (y < std::exp(-x)) return x;
  }
  throw std::runtime_error("invalid exponential table");
}

void MobileOdorLoop::Transduce(std::size_t side, double intensity) {
  auto& [adapted, drive, factor] = sensory_[side];
  if (!brain_.tick_) adapted = intensity;
  adapted += 0.001 / tau_ * (intensity - adapted);
  drive = intensity - beta_ * adapted;
  double target = std::clamp(1.0 + std::min(0.0, drive) / inhibition_, 0.0, 1.0);
  if (target > 0.999) target = 1.0;
  if (std::abs(target-factor) > 1e-3 || (target != factor && (target == 0 || target == 1))) {
    factor = target;
    for (auto i : groups_[side]) {
#ifdef ORACLARVA_PROBE_THIN
      brain_.retention_[i] = factor;
#else
      const auto p = brain_.bg_[i] = baseline_[i] * factor;
#ifdef ORACLARVA_TEST_BRAIN_OPT
      brain_.log_q_[i] = (p > 0 && p < 1.0 / 3.0) ? std::log(1.0 - p) : 0.0;
#endif
      if (p == 0) {
        brain_.next_[i] = std::numeric_limits<std::int64_t>::max();
      } else {
        const auto gap = std::ceil(-Exponential(rng_[side]) / std::log1p(-p));
        if (!(gap >= 0 && gap < 0x1p63)) throw std::runtime_error("invalid ORN gap");
        brain_.next_[i] = brain_.tick_ + static_cast<std::int64_t>(gap) - 1;
      }
#endif
    }
  }
  if (drive > 0)
    for (auto i : groups_[side]) rates_.push_back({i, gain_ * drive});
}

MobileOdorLoop::Counts MobileOdorLoop::Advance(
    double left, double right, const std::vector<MobileBrain::Stimulus>& extra) {
  if (!std::isfinite(left) || !std::isfinite(right))
    throw std::invalid_argument("nonfinite odor");
  rates_.clear();
  Transduce(0, std::max(left, 0.0));
  Transduce(1, std::max(right, 0.0));
#ifdef ORACLARVA_FACTOR_PROBE
#if !defined(ORACLARVA_PROBE_THIN) || defined(__ANDROID__)
#error "factorial sensory replay requires host indexed thinning"
#endif
  if (factor_mask<0 || factor_mask>7 || !extra.empty())
    throw std::invalid_argument("invalid sensory factorial");
  if (factor_mask) {
    rates_.clear();
    double rate[2], keep[2];
    for (int side=0;side<2;++side) {
      rate[side]=std::clamp(gain_*sensory_[side][1],0.,(factor_mask&1)?150.:10000.);
      keep[side]=(factor_mask&4)?1.:sensory_[side][2];
    }
    if (factor_mask&2) {
      rate[0]=rate[1]=(rate[0]+rate[1])*.5;
      keep[0]=keep[1]=(keep[0]+keep[1])*.5;
    }
    for (int side=0;side<2;++side) for (auto id:groups_[side]) {
      brain_.retention_[id]=keep[side];
      if (rate[side]>0) rates_.push_back({id,rate[side]});
    }
  }
#endif
#ifdef ORACLARVA_ODOR_CUT
  static const auto cut_ms = [] {
    const char* raw = std::getenv("ORACLARVA_CUT_MS");
    char* end = nullptr;
    const long ms = raw ? std::strtol(raw, &end, 10) : -1;
    if (!raw || raw == end || *end || ms < 0 || ms > 20000)
      throw std::invalid_argument("invalid odor cut time");
    return ms;
  }();
  if (brain_.tick_ >= 10 * cut_ms) {
    rates_.clear();
    for (int side=0; side<2; ++side)
      for (auto id : groups_[side]) brain_.retention_[id] = 1.;
  }
#endif
#ifdef ORACLARVA_MEAN_ORN_PROBE
  if (!extra.empty()) throw std::invalid_argument("mean ORN probe expects sensory histories only");
  const auto shared=MeanOrnInputs(sensory_,gain_);
  rates_.clear();
  for(int side=0;side<2;++side) for(auto id:groups_[side]){
    brain_.retention_[id]=shared.retention;
    if(shared.rate_hz>0) rates_.push_back({id,shared.rate_hz});
  }
#endif
#ifdef ORACLARVA_ONSET_PROBE
#if !defined(ORACLARVA_PROBE_THIN) || defined(__ANDROID__)
#error "onset replay is a host-only indexed probe"
#endif
  if (!extra.empty() || onset_arm<0 || onset_arm>3) throw std::invalid_argument("invalid onset condition");
  if (onset_arm==1) for (auto& r:rates_) r.rate_hz=std::min(r.rate_hz,150.);
  if (onset_arm>=2) {
    rates_.clear();
    if (onset_arm==2)
      for(int side=0;side<2;++side) for(auto i:groups_[side]) rates_.push_back({i,150.});
  }
#endif
  if (brain_.plastic_ && !extra.empty()) {
    // Continuous training uses Python dict.update: explicit stimulation replaces
    // a matching ORN rate after transduction, without another random draw.
    rates_.erase(std::remove_if(rates_.begin(), rates_.end(), [&](const auto& orn) {
      return std::any_of(extra.begin(), extra.end(), [&](const auto& item) {
        return item.neuron == orn.neuron;
      });
    }), rates_.end());
  }
  rates_.insert(rates_.end(), extra.begin(), extra.end());
  std::sort(rates_.begin(), rates_.end(), [](auto a, auto b) { return a.neuron < b.neuron; });
  brain_.Advance(10, rates_);
  const auto delivered = pending_;
  pending_.fill(0);
  for (std::size_t channel = 0; channel < pending_.size(); ++channel)
    for (auto i : groups_[2+channel]) pending_[channel] += brain_.counts_[i];
  return delivered;
}

}  // namespace oraclarva
