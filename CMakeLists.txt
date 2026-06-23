cmake_minimum_required(VERSION 3.14)
project(edgemoe VERSION 0.0.1 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# GPU backend: CUDA optional (Jetson), all others always off. CUDA wiring is
# deferred until the CPU path is complete.
option(EDGEMOE_CUDA "Enable CUDA backend via ggml" OFF)

if(EDGEMOE_CUDA)
    set(GGML_CUDA ON CACHE BOOL "" FORCE)
else()
    set(GGML_CUDA OFF CACHE BOOL "" FORCE)
endif()

set(GGML_METAL   OFF CACHE BOOL "" FORCE)
set(GGML_VULKAN  OFF CACHE BOOL "" FORCE)
set(GGML_OPENCL  OFF CACHE BOOL "" FORCE)
set(GGML_SYCL    OFF CACHE BOOL "" FORCE)
set(GGML_RPC     OFF CACHE BOOL "" FORCE)

add_subdirectory(extern/ggml)

find_package(Threads REQUIRED)

# Core engine library. Sources are added incrementally as each component lands.
add_library(edgemoe_core STATIC
    src/version.cpp
    src/model_config.cpp
    src/manifest.cpp
    src/resident_weights.cpp
    src/kv_cache.cpp
    src/executor.cpp
    src/expert_store.cpp
    src/expert_cache.cpp
    src/session.cpp
    src/telemetry.cpp
)

target_include_directories(edgemoe_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/extern/ggml/include
)

target_link_libraries(edgemoe_core PUBLIC ggml ggml-base ggml-cpu Threads::Threads)

if(EDGEMOE_CUDA)
    target_link_libraries(edgemoe_core PUBLIC ggml-cuda)
    target_compile_definitions(edgemoe_core PUBLIC EDGEMOE_HAS_CUDA=1)
endif()

# Tokenizer/sampler: a separate concern, built as their own target.
add_library(edgemoe_support STATIC
    src/support/tokenizer.cpp
    src/support/sampler.cpp
)
target_include_directories(edgemoe_support PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/extern/ggml/include
)
target_link_libraries(edgemoe_support PUBLIC ggml-base)

add_executable(edgemoe_infer src/main.cpp)
target_link_libraries(edgemoe_infer PRIVATE edgemoe_core edgemoe_support)

add_executable(edgemoe_test tests/test_main.cpp)
target_link_libraries(edgemoe_test PRIVATE edgemoe_core edgemoe_support)
