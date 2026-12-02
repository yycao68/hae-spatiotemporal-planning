cmake_minimum_required(VERSION 3.20)
project(hae_planner_cpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
# No -ffast-math: the parity tests require Python's IEEE results bit for bit.
# -ffp-contract=off keeps the compiler from fusing a * b + c into one rounding.
# Applied to this project's targets only (not to the fetched OSQP).
set(HAE_FLAGS -Wall -Wextra -ffp-contract=off)

add_library(hae_corridor src/corridor.cpp)
target_include_directories(hae_corridor PUBLIC include)
target_compile_options(hae_corridor PRIVATE ${HAE_FLAGS})

add_executable(corridor_parity tests/corridor_parity.cpp)
target_link_libraries(corridor_parity PRIVATE hae_corridor)
target_compile_options(corridor_parity PRIVATE ${HAE_FLAGS})

# The coupled QP's fast path on the OSQP C library 1.0.0, the version the Python osqp
# wheel bundles. By default it is fetched and built here without OSQP's profiling,
# interrupt and printing hooks (about 20 % faster per solve than the Homebrew build);
# -DHAE_SYSTEM_OSQP=ON uses an installed OSQP 1.0.0 instead.
option(HAE_SYSTEM_OSQP "Use an installed OSQP (find_package) instead of building v1.0.0" OFF)
if(HAE_SYSTEM_OSQP)
  find_package(osqp REQUIRED)
  set(HAE_OSQP_TARGET osqp::osqpstatic)
else()
  include(FetchContent)
  set(OSQP_BUILD_SHARED_LIB OFF CACHE BOOL "" FORCE)
  set(OSQP_BUILD_DEMO_EXE OFF CACHE BOOL "" FORCE)
  set(OSQP_ENABLE_PRINTING OFF CACHE BOOL "" FORCE)
  set(OSQP_ENABLE_PROFILING OFF CACHE BOOL "" FORCE)
  set(OSQP_ENABLE_INTERRUPT OFF CACHE BOOL "" FORCE)
  set(OSQP_USE_LONG ON CACHE BOOL "" FORCE)
  FetchContent_Declare(osqp GIT_REPOSITORY https://github.com/osqp/osqp.git GIT_TAG v1.0.0 GIT_SHALLOW TRUE)
  FetchContent_MakeAvailable(osqp)
  set(HAE_OSQP_TARGET osqpstatic)
endif()
add_library(hae_qp src/qp.cpp)
target_include_directories(hae_qp PUBLIC include)
target_link_libraries(hae_qp PUBLIC ${HAE_OSQP_TARGET})
target_compile_options(hae_qp PRIVATE ${HAE_FLAGS})

# The exact backstop (coupled_planner.CoupledQP.prob_exact) on Clarabel 0.11.1, the
# version the Python clarabel package has. Clarabel is Rust: its C interface
# (Clarabel.cpp) is built with cargo. Without it a failed fast solve that requests
# the backstop returns NeedsBackstop.
find_program(CARGO cargo)
if(CARGO)
  set(HAE_CLARABEL_DEFAULT ON)
else()
  set(HAE_CLARABEL_DEFAULT OFF)
endif()
option(HAE_CLARABEL "Build the exact backstop on Clarabel (needs cargo)" ${HAE_CLARABEL_DEFAULT})
if(HAE_CLARABEL)
  include(FetchContent)
  FetchContent_Declare(clarabel_cpp GIT_REPOSITORY https://github.com/oxfordcontrol/Clarabel.cpp.git
                       GIT_TAG v0.11.1 GIT_SHALLOW TRUE GIT_SUBMODULES "Clarabel.rs")
  FetchContent_GetProperties(clarabel_cpp)
  if(NOT clarabel_cpp_POPULATED)
    FetchContent_Populate(clarabel_cpp)
  endif()
  set(HAE_CLARABEL_TARGET_DIR ${CMAKE_BINARY_DIR}/clarabel-cargo)
  set(HAE_CLARABEL_LIB ${HAE_CLARABEL_TARGET_DIR}/release/${CMAKE_STATIC_LIBRARY_PREFIX}clarabel_c${CMAKE_STATIC_LIBRARY_SUFFIX})
  add_custom_command(OUTPUT ${HAE_CLARABEL_LIB}
                     COMMAND ${CMAKE_COMMAND} -E env CARGO_TARGET_DIR=${HAE_CLARABEL_TARGET_DIR}
                             ${CARGO} build --release --manifest-path ${clarabel_cpp_SOURCE_DIR}/rust_wrapper/Cargo.toml
                     COMMENT "Building Clarabel (cargo)" VERBATIM)
  add_custom_target(clarabel_cargo DEPENDS ${HAE_CLARABEL_LIB})
  add_library(clarabel_c STATIC IMPORTED GLOBAL)
  set_target_properties(clarabel_c PROPERTIES IMPORTED_LOCATION ${HAE_CLARABEL_LIB}
                        INTERFACE_INCLUDE_DIRECTORIES ${clarabel_cpp_SOURCE_DIR}/include)
  add_dependencies(clarabel_c clarabel_cargo)
  if(UNIX AND NOT APPLE)
    set_property(TARGET clarabel_c PROPERTY INTERFACE_LINK_LIBRARIES pthread dl m)
  endif()
  target_link_libraries(hae_qp PUBLIC clarabel_c)
  target_compile_definitions(hae_qp PUBLIC HAE_HAVE_CLARABEL=1)
endif()

add_executable(qp_parity tests/qp_parity.cpp)
target_link_libraries(qp_parity PRIVATE hae_qp)
target_compile_options(qp_parity PRIVATE ${HAE_FLAGS})

# HAE-async's per-mode fast solve (candidates, footprint re-solves, merge topology)
add_library(hae_primary src/primary.cpp)
target_include_directories(hae_primary PUBLIC include)
target_link_libraries(hae_primary PUBLIC hae_corridor hae_qp)
target_compile_options(hae_primary PRIVATE ${HAE_FLAGS})

add_executable(fast_solve_parity tests/fast_solve_parity.cpp)
target_link_libraries(fast_solve_parity PRIVATE hae_primary)
target_compile_options(fast_solve_parity PRIVATE ${HAE_FLAGS})

# HAE-async's complete primary loop (state machine, hold check, brake law)
add_library(hae_async_loop src/async_loop.cpp)
target_include_directories(hae_async_loop PUBLIC include)
target_link_libraries(hae_async_loop PUBLIC hae_primary)
target_compile_options(hae_async_loop PRIVATE ${HAE_FLAGS})

# The escape ladder (CoupledSingleStageHAE.plan up to its plan and level)
add_library(hae_ladder src/ladder.cpp)
target_include_directories(hae_ladder PUBLIC include)
target_link_libraries(hae_ladder PUBLIC hae_async_loop)
target_compile_options(hae_ladder PRIVATE ${HAE_FLAGS})

add_executable(ladder_parity tests/ladder_parity.cpp)
target_link_libraries(ladder_parity PRIVATE hae_ladder)
target_compile_options(ladder_parity PRIVATE ${HAE_FLAGS})

add_executable(cycle_parity tests/cycle_parity.cpp)
target_link_libraries(cycle_parity PRIVATE hae_ladder)
target_compile_options(cycle_parity PRIVATE ${HAE_FLAGS})


# Python binding for closed-loop runs in the nuPlan replay (sim/latency/cpp_planner.py)
option(HAE_PYTHON "Build the hae_cpp Python module (needs pybind11)" OFF)
if(HAE_PYTHON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  set_target_properties(hae_corridor hae_qp hae_primary hae_async_loop hae_ladder PROPERTIES POSITION_INDEPENDENT_CODE ON)
  if(TARGET osqpstatic)
    set_target_properties(osqpstatic PROPERTIES POSITION_INDEPENDENT_CODE ON)
  endif()
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  execute_process(COMMAND ${Python_EXECUTABLE} -m pybind11 --cmakedir OUTPUT_VARIABLE pybind11_DIR
                  OUTPUT_STRIP_TRAILING_WHITESPACE)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(hae_cpp python/hae_cpp.cpp)
  target_link_libraries(hae_cpp PRIVATE hae_ladder)
  target_compile_options(hae_cpp PRIVATE ${HAE_FLAGS})
endif()
