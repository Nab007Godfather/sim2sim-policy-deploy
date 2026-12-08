// Policy observation, shared by deploy_loop and the ROS2 policy_node. Header-only, no dependencies.
//
// Mirrors src/sim2sim/env.py exactly (the closed-loop parity test checks this):
//   build_obs   8 floats: cos q1, sin q1, cos q2, sin q2, 0.1*qd1, 0.1*qd2, target - tip (x, z)
//   history H   H == 1: build_obs only. H >= 2: H frames, newest first, each frame =
//               build_obs (8) + the clipped command sent on the previous step (2).
//               At the start of an episode every slot holds the first frame with a zero command.
// ObsHistory allocates in its constructor only; reset() and push() are real-time safe.
#pragma once

#include <cmath>
#include <cstring>
#include <vector>

namespace sim2sim {

constexpr double kLink1 = 0.3;  // metres; keep in sync with arm.xml and plant.py
constexpr double kLink2 = 0.3;
constexpr int kJoints = 2;
constexpr int kObsDim = 8;
constexpr int kFrameDim = kObsDim + kJoints;
constexpr int kMaxHistory = 32;

inline void tip_position(const double* q, double* xz) {
  xz[0] = kLink1 * std::cos(q[0]) + kLink2 * std::cos(q[0] + q[1]);
  xz[1] = kLink1 * std::sin(q[0]) + kLink2 * std::sin(q[0] + q[1]);
}

// Same layout as build_obs() in src/sim2sim/env.py.
inline void build_obs(const double* q, const double* qd, const double* target, float* obs) {
  double xz[2];
  tip_position(q, xz);
  obs[0] = static_cast<float>(std::cos(q[0]));
  obs[1] = static_cast<float>(std::sin(q[0]));
  obs[2] = static_cast<float>(std::cos(q[1]));
  obs[3] = static_cast<float>(std::sin(q[1]));
  obs[4] = static_cast<float>(0.1 * qd[0]);
  obs[5] = static_cast<float>(0.1 * qd[1]);
  obs[6] = static_cast<float>(target[0] - xz[0]);
  obs[7] = static_cast<float>(target[1] - xz[1]);
}

// History length for a policy input size, as history_for_obs_dim() in env.py; 0 if none matches.
inline int history_for_obs_dim(int dim) {
  if (dim == kObsDim) return 1;
  if (dim % kFrameDim == 0 && dim / kFrameDim >= 2 && dim / kFrameDim <= kMaxHistory) {
    return dim / kFrameDim;
  }
  return 0;
}

class ObsHistory {
 public:
  // history must be in [1, kMaxHistory] (use history_for_obs_dim to obtain it).
  explicit ObsHistory(int history)
      : history_(history), buf_(history == 1 ? kObsDim : static_cast<std::size_t>(history) * kFrameDim) {}

  int history() const noexcept { return history_; }
  int dim() const noexcept { return static_cast<int>(buf_.size()); }
  const float* data() const noexcept { return buf_.data(); }

  // First observation of an episode: fill every slot with it and a zero previous command.
  void reset(const float* obs) noexcept {
    const float zero[kJoints] = {0.0f, 0.0f};
    write_frame(0, obs, zero);
    for (int h = 1; h < history_; ++h) {
      std::memcpy(buf_.data() + h * kFrameDim, buf_.data(), sizeof(float) * kFrameDim);
    }
  }

  // Every later observation, with the clipped command that was sent on the previous step.
  void push(const float* obs, const float* previous_command) noexcept {
    if (history_ > 1) {
      std::memmove(buf_.data() + kFrameDim, buf_.data(),
                   sizeof(float) * static_cast<std::size_t>(history_ - 1) * kFrameDim);
    }
    write_frame(0, obs, previous_command);
  }

 private:
  void write_frame(int slot, const float* obs, const float* command) noexcept {
    float* dst = buf_.data() + slot * kFrameDim;
    std::memcpy(dst, obs, sizeof(float) * kObsDim);
    if (history_ > 1) std::memcpy(dst + kObsDim, command, sizeof(float) * kJoints);
  }

  int history_;
  std::vector<float> buf_;
};

}  // namespace sim2sim
