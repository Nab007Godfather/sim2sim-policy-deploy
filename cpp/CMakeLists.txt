cmake_minimum_required(VERSION 3.16)
project(sim2sim_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(-Wall -Wextra -Wpedantic)

# Header-only MLP: no dependencies, usable from the ROS2 node as well.
add_library(sim2sim_mlp INTERFACE)
target_include_directories(sim2sim_mlp INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

# Parity test against the Python reference (needs fixture files, see `make parity`).
add_executable(parity_test tests/parity_test.cpp)
target_link_libraries(parity_test PRIVATE sim2sim_mlp)

enable_testing()
set(FIXTURE_DIR "" CACHE PATH "Directory holding policy.bin and golden.bin")
if(FIXTURE_DIR)
  add_test(NAME mlp_parity COMMAND parity_test ${FIXTURE_DIR}/policy.bin ${FIXTURE_DIR}/golden.bin)
endif()

# Closed-loop deployment app, built only when MuJoCo is available.
# `python scripts/mujoco_paths.py` prints values that work with the pip-installed MuJoCo.
set(MUJOCO_INCLUDE_DIR "" CACHE PATH "Directory containing mujoco/mujoco.h")
set(MUJOCO_LIBRARY "" CACHE FILEPATH "Path to libmujoco")
if(MUJOCO_INCLUDE_DIR AND MUJOCO_LIBRARY)
  add_executable(deploy_loop apps/deploy_loop.cpp)
  target_include_directories(deploy_loop SYSTEM PRIVATE ${MUJOCO_INCLUDE_DIR})
  target_link_libraries(deploy_loop PRIVATE sim2sim_mlp ${MUJOCO_LIBRARY} pthread)
  get_filename_component(MUJOCO_LIB_DIR ${MUJOCO_LIBRARY} DIRECTORY)
  set_target_properties(deploy_loop PROPERTIES BUILD_RPATH ${MUJOCO_LIB_DIR})
else()
  message(STATUS "MUJOCO_INCLUDE_DIR / MUJOCO_LIBRARY not set: skipping deploy_loop")
endif()
