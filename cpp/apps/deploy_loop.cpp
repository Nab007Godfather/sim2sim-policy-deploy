// Closed-loop deployment of an exported policy against a MuJoCo plant, in C++.
//
//   deploy_loop --policy policy.bin --model arm.xml --params params.txt
//               --episodes episodes.txt --out finals.txt [--paced CYCLES] [--rt-priority]
//
// * Replays the episodes in episodes.txt (lines: q1 q2 target_x target_z) and writes the final
//   tip-to-target distance of each to finals.txt. src/sim2sim/parity.py compares these numbers
//   with the Python rollout.
// * Prints timing statistics of the control computation (observation + policy inference).
// * With --paced N it additionally runs N cycles at a fixed 50 Hz rate (sleep_until a steady-clock
//   deadline) and reports period jitter. This is soft real time on a general-purpose OS.
//
// The plant perturbation, observation (incl. history) and 50 Hz control step mirror
// src/sim2sim/{plant,env}.py. The observation history length is read from the policy's input size.
#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <sched.h>
#include <sys/mman.h>
#endif

#include "sim2sim/mlp.hpp"
#include "sim2sim/observation.hpp"

namespace {

using sim2sim::kJoints;
using sim2sim::kObsDim;

constexpr int kFrameSkip = 4;
constexpr int kMaxSteps = 150;
constexpr auto kPeriod = std::chrono::milliseconds(20);

struct Params {
  double mass_scale = 1.0;
  double damping_scale = 1.0;
  double frictionloss = 0.0;
  double gear_scale = 1.0;
  int delay_steps = 0;
};

Params read_params(const std::string& path) {
  Params p;
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open params file " + path);
  std::string key;
  double value;
  while (f >> key >> value) {
    if (key == "mass_scale") p.mass_scale = value;
    else if (key == "damping_scale") p.damping_scale = value;
    else if (key == "frictionloss") p.frictionloss = value;
    else if (key == "gear_scale") p.gear_scale = value;
    else if (key == "delay_steps") p.delay_steps = static_cast<int>(value);
    else throw std::runtime_error("unknown parameter " + key);
  }
  return p;
}

struct Episode {
  double q0[kJoints];
  double target[2];
};

std::vector<Episode> read_episodes(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open episodes file " + path);
  std::vector<Episode> episodes;
  Episode e{};
  while (f >> e.q0[0] >> e.q0[1] >> e.target[0] >> e.target[1]) episodes.push_back(e);
  if (episodes.empty()) throw std::runtime_error("no episodes in " + path);
  return episodes;
}

class Plant {
 public:
  explicit Plant(const std::string& xml) {
    char err[1000] = "";
    model_ = mj_loadXML(xml.c_str(), nullptr, err, sizeof err);
    if (model_ == nullptr) throw std::runtime_error(std::string("mj_loadXML: ") + err);
    data_ = mj_makeData(model_);
    links_[0] = mj_name2id(model_, mjOBJ_BODY, "link1");
    links_[1] = mj_name2id(model_, mjOBJ_BODY, "link2");
    if (links_[0] < 0 || links_[1] < 0 || model_->nv != kJoints || model_->nu != kJoints) {
      throw std::runtime_error("unexpected model layout");
    }
    base_mass_.assign(model_->body_mass, model_->body_mass + model_->nbody);
    base_inertia_.assign(model_->body_inertia, model_->body_inertia + 3 * model_->nbody);
    base_damping_.assign(model_->dof_damping, model_->dof_damping + model_->nv);
    for (int a = 0; a < model_->nu; ++a) base_gear_.push_back(model_->actuator_gear[6 * a]);
  }
  ~Plant() {
    mj_deleteData(data_);
    mj_deleteModel(model_);
  }
  Plant(const Plant&) = delete;
  Plant& operator=(const Plant&) = delete;

  void set_params(const Params& p) {
    for (int body : links_) {
      model_->body_mass[body] = base_mass_[body] * p.mass_scale;
      for (int k = 0; k < 3; ++k) {
        model_->body_inertia[3 * body + k] = base_inertia_[3 * body + k] * p.mass_scale;
      }
    }
    for (int d = 0; d < model_->nv; ++d) {
      model_->dof_damping[d] = base_damping_[d] * p.damping_scale;
      model_->dof_frictionloss[d] = p.frictionloss;
    }
    for (int a = 0; a < model_->nu; ++a) model_->actuator_gear[6 * a] = base_gear_[a] * p.gear_scale;
    mj_setConst(model_, data_);
    delay_ = p.delay_steps;
  }

  void reset(const double* q0) {
    mj_resetData(model_, data_);
    data_->qpos[0] = q0[0];
    data_->qpos[1] = q0[1];
    mj_forward(model_, data_);
    queue_.assign(static_cast<std::size_t>(delay_), std::array<double, kJoints>{0.0, 0.0});
  }

  void step(const float* action) {
    queue_.push_back({std::clamp(static_cast<double>(action[0]), -1.0, 1.0),
                      std::clamp(static_cast<double>(action[1]), -1.0, 1.0)});
    const auto applied = queue_.front();
    queue_.pop_front();
    data_->ctrl[0] = applied[0];
    data_->ctrl[1] = applied[1];
    for (int i = 0; i < kFrameSkip; ++i) mj_step(model_, data_);
  }

  const double* q() const { return data_->qpos; }
  const double* qd() const { return data_->qvel; }

 private:
  mjModel* model_ = nullptr;
  mjData* data_ = nullptr;
  int links_[2] = {-1, -1};
  int delay_ = 0;
  std::vector<double> base_mass_, base_inertia_, base_damping_, base_gear_;
  std::deque<std::array<double, kJoints>> queue_;
};

double percentile(std::vector<double> values, double p) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const std::size_t idx = std::min(values.size() - 1, static_cast<std::size_t>(p * (values.size() - 1) + 0.5));
  return values[idx];
}

using Clock = std::chrono::steady_clock;

// The policy plus its observation history and the last command it sent.
struct Controller {
  Controller(sim2sim::Mlp& policy, int history_length) : mlp(policy), history(history_length) {}

  sim2sim::Mlp& mlp;
  sim2sim::ObsHistory history;
  float last_command[kJoints] = {0.0f, 0.0f};
  bool episode_start = true;

  void begin_episode() { episode_start = true; }
};

// One control step: observe, infer, actuate. Returns the compute time in microseconds.
double control_step(Plant& plant, Controller& c, const double* target) {
  float obs[kObsDim];
  float action[kJoints];
  const auto t0 = Clock::now();
  sim2sim::build_obs(plant.q(), plant.qd(), target, obs);
  if (c.episode_start) {
    c.history.reset(obs);
    c.episode_start = false;
  } else {
    c.history.push(obs, c.last_command);
  }
  c.mlp.forward(c.history.data(), action);
  const auto t1 = Clock::now();
  for (int j = 0; j < kJoints; ++j) c.last_command[j] = std::clamp(action[j], -1.0f, 1.0f);
  plant.step(action);
  return std::chrono::duration<double, std::micro>(t1 - t0).count();
}

void try_realtime_priority() {
#if defined(__linux__)
  sched_param sp{};
  sp.sched_priority = 80;
  if (sched_setscheduler(0, SCHED_FIFO, &sp) != 0) {
    std::fprintf(stderr, "warning: SCHED_FIFO not granted (needs privileges); running at normal priority\n");
  }
  if (mlockall(MCL_CURRENT | MCL_FUTURE) != 0) {
    std::fprintf(stderr, "warning: mlockall failed; page faults are possible\n");
  }
#else
  std::fprintf(stderr, "warning: --rt-priority is only implemented on Linux\n");
#endif
}

}  // namespace

int main(int argc, char** argv) {
  std::string policy_path, model_path, params_path, episodes_path, out_path;
  long paced_cycles = 0;
  bool rt_priority = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error("missing value for " + arg);
      return argv[++i];
    };
    if (arg == "--policy") policy_path = next();
    else if (arg == "--model") model_path = next();
    else if (arg == "--params") params_path = next();
    else if (arg == "--episodes") episodes_path = next();
    else if (arg == "--out") out_path = next();
    else if (arg == "--paced") paced_cycles = std::stol(next());
    else if (arg == "--rt-priority") rt_priority = true;
    else throw std::runtime_error("unknown argument " + arg);
  }
  if (policy_path.empty() || model_path.empty() || params_path.empty() || episodes_path.empty()) {
    std::fprintf(stderr, "usage: %s --policy P --model M --params T --episodes E [--out F] "
                         "[--paced N] [--rt-priority]\n", argv[0]);
    return 2;
  }

  try {
    sim2sim::Mlp mlp;
    std::string error;
    if (!mlp.load(policy_path, &error)) throw std::runtime_error("policy: " + error);
    const int history = sim2sim::history_for_obs_dim(mlp.in_dim());
    if (history == 0 || mlp.out_dim() != kJoints) throw std::runtime_error("policy has wrong dimensions");
    Controller controller(mlp, history);

    Plant plant(model_path);
    plant.set_params(read_params(params_path));
    const std::vector<Episode> episodes = read_episodes(episodes_path);

    std::vector<double> compute_us;
    compute_us.reserve(episodes.size() * kMaxSteps);
    std::ofstream out;
    if (!out_path.empty()) out.open(out_path);
    out.precision(17);

    for (const Episode& e : episodes) {
      plant.reset(e.q0);
      controller.begin_episode();
      for (int step = 0; step < kMaxSteps; ++step) compute_us.push_back(control_step(plant, controller, e.target));
      double xz[2];
      sim2sim::tip_position(plant.q(), xz);
      const double dist = std::hypot(e.target[0] - xz[0], e.target[1] - xz[1]);
      if (out.is_open()) out << dist << "\n";
    }
    std::printf("{\"history\": %d, \"episodes\": %zu, \"cycles\": %zu, \"compute_us\": {\"p50\": %.2f, \"p99\": %.2f, \"max\": %.2f}}\n",
                history, episodes.size(), compute_us.size(), percentile(compute_us, 0.50),
                percentile(compute_us, 0.99), percentile(compute_us, 1.0));

    if (paced_cycles > 0) {
      if (rt_priority) try_realtime_priority();
      std::vector<double> cycle_us, jitter_us;
      cycle_us.reserve(paced_cycles);
      jitter_us.reserve(paced_cycles);
      const Episode& e = episodes.front();
      plant.reset(e.q0);
      controller.begin_episode();
      auto next_deadline = Clock::now() + kPeriod;
      auto previous_start = Clock::time_point{};
      for (long k = 0; k < paced_cycles; ++k) {
        const auto start = Clock::now();
        if (previous_start != Clock::time_point{}) {
          const double period_us = std::chrono::duration<double, std::micro>(start - previous_start).count();
          jitter_us.push_back(std::fabs(period_us - 20000.0));
        }
        previous_start = start;
        if (k % kMaxSteps == 0) {
          plant.reset(e.q0);
          controller.begin_episode();
        }
        control_step(plant, controller, e.target);
        cycle_us.push_back(std::chrono::duration<double, std::micro>(Clock::now() - start).count());
        std::this_thread::sleep_until(next_deadline);
        next_deadline += kPeriod;
      }
      std::printf("{\"paced_cycles\": %ld, \"rate_hz\": 50, \"rt_priority\": %s, "
                  "\"cycle_compute_us\": {\"p50\": %.1f, \"p99\": %.1f, \"max\": %.1f}, "
                  "\"period_error_us\": {\"p50\": %.1f, \"p99\": %.1f, \"max\": %.1f}}\n",
                  paced_cycles, rt_priority ? "true" : "false",
                  percentile(cycle_us, 0.50), percentile(cycle_us, 0.99), percentile(cycle_us, 1.0),
                  percentile(jitter_us, 0.50), percentile(jitter_us, 0.99), percentile(jitter_us, 1.0));
    }
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "error: %s\n", ex.what());
    return 1;
  }
  return 0;
}
