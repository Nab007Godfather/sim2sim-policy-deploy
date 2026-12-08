#!/usr/bin/env python3
"""ROS2 wrapper around the MuJoCo plant: the stand-in for the 'real' robot.

  subscribes  /joint_commands  std_msgs/Float64MultiArray   normalised torque in [-1, 1]^2
  publishes   /joint_states    sensor_msgs/JointState
              /target          geometry_msgs/Point          current reach target (x, z)
              /final_distance  std_msgs/Float64             tip-to-target distance at episode end

Runs the held-out plant by default. Requires `pip install -e .` of this repository.
Any actuation delay comes from real ROS message latency, so the plant's own delay is 0.
"""

import dataclasses

import numpy as np
import rclpy
from geometry_msgs.msg import Point
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64, Float64MultiArray

from sim2sim.env import MAX_STEPS
from sim2sim.params import HELD_OUT, NOMINAL
from sim2sim.plant import ArmPlant, forward_kinematics


class PlantNode(Node):
    def __init__(self):
        super().__init__("plant_node")
        self.declare_parameter("plant", "held_out")  # "held_out" or "nominal"
        self.declare_parameter("seed", 0)
        base = HELD_OUT if self.get_parameter("plant").value == "held_out" else NOMINAL
        self.plant = ArmPlant()
        self.plant.set_params(dataclasses.replace(base, delay_steps=0, obs_noise_std=0.0))
        self.rng = np.random.default_rng(int(self.get_parameter("seed").value))
        self.command = np.zeros(2)
        self.steps = 0
        self.target = np.zeros(2)
        self._new_episode()

        self.create_subscription(Float64MultiArray, "/joint_commands", self._on_command, 10)
        self.state_pub = self.create_publisher(JointState, "/joint_states", 10)
        self.target_pub = self.create_publisher(Point, "/target", 10)
        self.result_pub = self.create_publisher(Float64, "/final_distance", 10)
        self.create_timer(0.02, self._tick)  # 50 Hz, the rate the policy was trained at

    def _on_command(self, msg: Float64MultiArray) -> None:
        if len(msg.data) >= 2:
            self.command = np.array(msg.data[:2], dtype=np.float64)

    def _new_episode(self) -> None:
        q0 = self.rng.uniform(-2.0, 2.0, 2)
        self.target = forward_kinematics(self.rng.uniform(-2.0, 2.0, 2))
        self.plant.reset(q0)
        self.steps = 0

    def _tick(self) -> None:
        self.plant.step(self.command)
        self.steps += 1
        state = JointState()
        state.header.stamp = self.get_clock().now().to_msg()
        state.name = ["shoulder", "elbow"]
        state.position = self.plant.q.tolist()
        state.velocity = self.plant.qd.tolist()
        self.state_pub.publish(state)
        self.target_pub.publish(Point(x=float(self.target[0]), y=0.0, z=float(self.target[1])))
        if self.steps >= MAX_STEPS:
            dist = float(np.linalg.norm(self.target - forward_kinematics(self.plant.q)))
            self.result_pub.publish(Float64(data=dist))
            self.get_logger().info(f"episode finished: final distance {dist * 100:.1f} cm")
            self._new_episode()


def main() -> None:
    rclpy.init()
    rclpy.spin(PlantNode())
    rclpy.shutdown()


if __name__ == "__main__":
    main()
