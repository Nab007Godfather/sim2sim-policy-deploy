// ROS2 node that runs an exported policy at a fixed rate.
//
//   subscribes  /joint_states    sensor_msgs/JointState     (shoulder, elbow position + velocity)
//               /target          geometry_msgs/Point        (x, z in metres; y is ignored)
//   publishes   /joint_commands  std_msgs/Float64MultiArray (normalised torque in [-1, 1]^2)
//
// The observation layout is identical to build_obs() in src/sim2sim/env.py.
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
#include "std_msgs/msg/float64_multi_array.hpp"

namespace {
constexpr double kL1 = 0.3;  // keep in sync with arm.xml
constexpr double kL2 = 0.3;
constexpr int kObsDim = 8;
constexpr int kJoints = 2;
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
    if (mlp_.in_dim() != kObsDim || mlp_.out_dim() != kJoints) {
      throw std::runtime_error("policy has unexpected dimensions");
    }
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
          target_[0] = msg->x;
          target_[1] = msg->z;
          have_target_ = true;
        });
    command_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>("/joint_commands", 10);
    timer_ = create_wall_timer(std::chrono::duration<double>(1.0 / rate_hz), [this] { tick(); });
    RCLCPP_INFO(get_logger(), "policy loaded (%d -> %d), running at %.0f Hz", mlp_.in_dim(), mlp_.out_dim(), rate_hz);
  }

 private:
  void tick() {
    if (!have_state_ || !have_target_) return;  // nothing sensible to do before the first messages
    const auto t0 = std::chrono::steady_clock::now();

    const double tip_x = kL1 * std::cos(q_[0]) + kL2 * std::cos(q_[0] + q_[1]);
    const double tip_z = kL1 * std::sin(q_[0]) + kL2 * std::sin(q_[0] + q_[1]);
    float obs[kObsDim] = {static_cast<float>(std::cos(q_[0])),  static_cast<float>(std::sin(q_[0])),
                          static_cast<float>(std::cos(q_[1])),  static_cast<float>(std::sin(q_[1])),
                          static_cast<float>(0.1 * qd_[0]),     static_cast<float>(0.1 * qd_[1]),
                          static_cast<float>(target_[0] - tip_x), static_cast<float>(target_[1] - tip_z)};
    float action[kJoints];
    mlp_.forward(obs, action);

    std_msgs::msg::Float64MultiArray cmd;
    cmd.data = {std::clamp(static_cast<double>(action[0]), -1.0, 1.0),
                std::clamp(static_cast<double>(action[1]), -1.0, 1.0)};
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
