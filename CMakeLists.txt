cmake_minimum_required(VERSION 3.24)
project(exact_4bit_lm_head LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES "native")
endif()

find_package(CUDAToolkit REQUIRED)

add_library(exact_4bit_head SHARED
  csrc/workspace.cu
  csrc/path1_bf16_q4.cu
  csrc/path1_bf16_i8_screen.cu
  csrc/path2_q8_nibble.cu
  csrc/path3_i8_peel.cu
)
target_compile_options(exact_4bit_head PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-ftz=false --fmad=true>)
target_compile_definitions(exact_4bit_head PRIVATE E4H_BUILD_FLAGS_STR="-O3 -std=c++17 -arch=${CMAKE_CUDA_ARCHITECTURES} -ftz=false --fmad=true")
target_include_directories(exact_4bit_head PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/csrc)
target_link_libraries(exact_4bit_head PUBLIC CUDA::cudart CUDA::cublas)

add_executable(exact_4bit_test csrc/test_exact_4bit.cu)
target_link_libraries(exact_4bit_test PRIVATE exact_4bit_head)

add_executable(exact_4bit_bench csrc/bench_exact_4bit.cu)
target_link_libraries(exact_4bit_bench PRIVATE exact_4bit_head)
