# gutteil-runner: C++17 inference runner for Gutteil model packages (ADR-0011).
#
#   edge/cpp/fetch_onnxruntime.sh                          # pinned ONNX Runtime, SHA-256 checked
#   uv run --group cpp cmake -S edge/cpp -B edge/cpp/build -DCMAKE_BUILD_TYPE=Release
#   uv run --group cpp cmake --build edge/cpp/build -j
#   uv run --group cpp ctest --test-dir edge/cpp/build --output-on-failure
cmake_minimum_required(VERSION 3.20)
project(gutteil_runner VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(ORT_VERSION 1.32.0)
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64")
  set(ORT_PLATFORM osx-arm64)
elseif(UNIX AND NOT APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  set(ORT_PLATFORM linux-x64)
else()
  message(FATAL_ERROR "no pinned ONNX Runtime build for ${CMAKE_SYSTEM_NAME}/${CMAKE_SYSTEM_PROCESSOR}")
endif()
set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime-${ORT_PLATFORM}-${ORT_VERSION}"
    CACHE PATH "Extracted ONNX Runtime release (see fetch_onnxruntime.sh)")
if(NOT EXISTS "${ONNXRUNTIME_ROOT}/.verified")
  message(FATAL_ERROR "ONNX Runtime not found at ${ONNXRUNTIME_ROOT}; run edge/cpp/fetch_onnxruntime.sh first")
endif()
find_library(ONNXRUNTIME_LIB onnxruntime PATHS "${ONNXRUNTIME_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)

# Bit-exact arithmetic for the resize port: no fused multiply-add contraction.
set(GUTTEIL_FP_FLAGS -ffp-contract=off)
set(GUTTEIL_WARNINGS -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wno-sign-conversion)

add_library(stb_image STATIC src/stb_image_impl.cpp)
target_include_directories(stb_image SYSTEM PUBLIC vendor)
target_compile_options(stb_image PRIVATE -w)

add_library(gutteil_core STATIC src/json.cpp src/sha256.cpp src/image.cpp src/package.cpp)
target_include_directories(gutteil_core PUBLIC src)
target_compile_options(gutteil_core PRIVATE ${GUTTEIL_WARNINGS} ${GUTTEIL_FP_FLAGS})
target_link_libraries(gutteil_core PUBLIC stb_image)

add_executable(gutteil-runner src/main.cpp src/model.cpp)
target_include_directories(gutteil-runner SYSTEM PRIVATE "${ONNXRUNTIME_ROOT}/include")
target_compile_options(gutteil-runner PRIVATE ${GUTTEIL_WARNINGS} ${GUTTEIL_FP_FLAGS})
target_link_libraries(gutteil-runner PRIVATE gutteil_core "${ONNXRUNTIME_LIB}")
set_target_properties(gutteil-runner PROPERTIES BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib")

enable_testing()
add_executable(unit_tests tests/unit_tests.cpp)
target_compile_options(unit_tests PRIVATE ${GUTTEIL_WARNINGS})
target_link_libraries(unit_tests PRIVATE gutteil_core)
add_test(NAME unit_tests COMMAND unit_tests)
