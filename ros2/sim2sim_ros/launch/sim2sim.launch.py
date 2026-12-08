from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("policy_path", default_value="policy.bin"),
            DeclareLaunchArgument("plant", default_value="held_out"),
            Node(
                package="sim2sim_ros",
                executable="plant_node.py",
                output="screen",
                parameters=[{"plant": LaunchConfiguration("plant")}],
            ),
            Node(
                package="sim2sim_ros",
                executable="policy_node",
                output="screen",
                parameters=[{"policy_path": LaunchConfiguration("policy_path")}],
            ),
        ]
    )
