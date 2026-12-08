cmake_minimum_required(VERSION 3.16)
project(sim2sim_ros)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(std_msgs REQUIRED)

# The MLP header lives in the repository's cpp/ directory. Build from the repository root with
#   colcon build --base-paths ros2/sim2sim_ros
# so that this relative path resolves.
set(SIM2SIM_CPP_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/../../cpp/include)
if(NOT EXISTS ${SIM2SIM_CPP_INCLUDE}/sim2sim/mlp.hpp)
  message(FATAL_ERROR "mlp.hpp not found at ${SIM2SIM_CPP_INCLUDE}; run colcon from the repository root")
endif()

add_executable(policy_node src/policy_node.cpp)
target_include_directories(policy_node PRIVATE ${SIM2SIM_CPP_INCLUDE})
ament_target_dependencies(policy_node rclcpp sensor_msgs geometry_msgs std_msgs)

install(TARGETS policy_node DESTINATION lib/${PROJECT_NAME})
install(PROGRAMS scripts/plant_node.py DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY launch DESTINATION share/${PROJECT_NAME})

ament_package()
