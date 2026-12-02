cmake_minimum_required(VERSION 3.20)
project(hae_planner_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# No -ffast-math: the parity tests require Python's IEEE results bit for bit.
# -ffp-contract=off keeps the compiler from fusing a * b + c into one rounding.
add_compile_options(-Wall -Wextra -ffp-contract=off)

add_library(hae_corridor src/corridor.cpp)
target_include_directories(hae_corridor PUBLIC include)

add_executable(corridor_parity tests/corridor_parity.cpp)
target_link_libraries(corridor_parity PRIVATE hae_corridor)
