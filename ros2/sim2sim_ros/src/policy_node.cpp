// ROS2 node that runs an exported policy at a fixed rate.
//
//   subscribes  /joint_states    sensor_msgs/JointState     (shoulder, elbow position + velocity)
//               /target          geometry_msgs/Point        (x, z in metres; y is ignored)
//   publishes   /joint_commands  std_msgs/Float64MultiArray (normalised torque in [-1, 1]^2)
//
// The observation, including its history, is built by sim2sim/observation.hpp, which mirrors
// src/sim2sim/env.py. The history length is read from the policy's input size. A new /target
// marks a new episode and restarts the history, as ReachEnv.reset() does in training.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "geometry_msgs/msg/point.hpp"
#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "sim2sim/mlp.hpp"
#include "sim2sim/observation.hpp"
#include "std_msgs/msg/float64_multi_array.hpp"

namespace {
using sim2sim::kJoints;
using sim2sim::kObsDim;
}  // namespace

class PolicyNode : public rclcpp::Node {
 public:
  PolicyNode() : Node("policy_node") {
    const auto policy_path = declare_parameter<std::string>("policy_path", "policy.bin");
    const double rate_hz = declare_parameter<double>("rate_hz", 50.0);
    stats_window_ = declare_parameter<int>("stats_window", 500);

    std::string error;
    if (!mlp_.load(policy_path, &error)) {
      RCLCPP_FATAL(get_logger(), "cannot load policy '%s': %s", policy_path.c_str(), error.c_str());
      throw std::runtime_error("policy load failed");
    }
    const int history = sim2sim::history_for_obs_dim(mlp_.in_dim());
    if (history == 0 || mlp_.out_dim() != kJoints) {
      throw std::runtime_error("policy has unexpected dimensions");
    }
    history_ = std::make_unique<sim2sim::ObsHistory>(history);
    compute_us_.reserve(static_cast<std::size_t>(stats_window_));

    state_sub_ = create_subscription<sensor_msgs::msg::JointState>(
        "/joint_states", 10, [this](sensor_msgs::msg::JointState::ConstSharedPtr msg) {
          if (msg->position.size() < static_cast<std::size_t>(kJoints) ||
              msg->velocity.size() < static_cast<std::size_t>(kJoints)) {
            return;
          }
          for (int i = 0; i < kJoints; ++i) {
            q_[i] = msg->position[i];
            qd_[i] = msg->velocity[i];
          }
          have_state_ = true;
        });
    target_sub_ = create_subscription<geometry_msgs::msg::Point>(
        "/target", 10, [this](geometry_msgs::msg::Point::ConstSharedPtr msg) {
          if (!have_target_ || msg->x != target_[0] || msg->z != target_[1]) episode_start_ = true;
          target_[0] = msg->x;
          target_[1] = msg->z;
          have_target_ = true;
        });
    command_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>("/joint_commands", 10);
    timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / rate_hz), [this] { tick(); });
    RCLCPP_INFO(get_logger(), "policy loaded (%d -> %d, history %d), running at %.0f Hz", mlp_.in_dim(),
                mlp_.out_dim(), history, rate_hz);
  }

 private:
  void tick() {
    if (!have_state_ || !have_target_) return;  // nothing sensible to do before the first messages
    const auto t0 = std::chrono::steady_clock::now();

    float obs[kObsDim];
    sim2sim::build_obs(q_, qd_, target_, obs);
    if (episode_start_) {
      history_->reset(obs);
      episode_start_ = false;
    } else {
      history_->push(obs, last_command_);
    }
    float action[kJoints];
    mlp_.forward(history_->data(), action);
    for (int j = 0; j < kJoints; ++j) last_command_[j] = std::clamp(action[j], -1.0f, 1.0f);

    std_msgs::msg::Float64MultiArray cmd;
    cmd.data = {static_cast<double>(last_command_[0]), static_cast<double>(last_command_[1])};
    command_pub_->publish(cmd);

    const auto t1 = std::chrono::steady_clock::now();
    compute_us_.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    if (static_cast<int>(compute_us_.size()) >= stats_window_) {
      std::sort(compute_us_.begin(), compute_us_.end());
      RCLCPP_INFO(get_logger(), "compute time over %zu cycles: p50 %.1f us, p99 %.1f us, max %.1f us",
                  compute_us_.size(), compute_us_[compute_us_.size() / 2],
                  compute_us_[compute_us_.size() * 99 / 100], compute_us_.back());
      compute_us_.clear();
    }
  }

  sim2sim::Mlp mlp_;
  std::unique_ptr<sim2sim::ObsHistory> history_;
  float last_command_[kJoints] = {0.0f, 0.0f};
  bool episode_start_ = true;
  double q_[kJoints] = {0, 0};
  double qd_[kJoints] = {0, 0};
  double target_[2] = {0, 0};
  bool have_state_ = false;
  bool have_target_ = false;
  int stats_window_ = 500;
  std::vector<double> compute_us_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr state_sub_;
  rclcpp::Subscription<geometry_msgs::msg::Point>::SharedPtr target_sub_;
  rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr command_pub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  try {
    rclcpp::spin(std::make_shared<PolicyNode>());
  } catch (const std::exception& ex) {
    RCLCPP_FATAL(rclcpp::get_logger("policy_node"), "%s", ex.what());
    rclcpp::shutdown();
    return 1;
  }
  rclcpp::shutdown();
  return 0;
}
