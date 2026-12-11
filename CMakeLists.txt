cmake_minimum_required(VERSION 3.25)
project(blocksim LANGUAGES CXX)

option(BLOCKSIM_ENABLE_CUDA "Build the single-GPU backend (Hopper SM90)" OFF)

add_library(blocksim STATIC src/simulator.cpp)
target_compile_features(blocksim PUBLIC cxx_std_17)
target_include_directories(blocksim PUBLIC include PRIVATE src)

if(BLOCKSIM_ENABLE_CUDA)
    enable_language(CUDA)
    if(CMAKE_CUDA_COMPILER_VERSION VERSION_LESS 13.0)
        message(FATAL_ERROR "blocksim requires CUDA Toolkit 13.0 or newer")
    endif()
    find_package(mathdx REQUIRED COMPONENTS cusolverdx CONFIG)
    target_sources(blocksim PRIVATE src/cuda_backend.cu)
    target_link_libraries(blocksim PRIVATE mathdx::cusolverdx_fatbin)
    set_target_properties(blocksim PROPERTIES
        CUDA_ARCHITECTURES 90-real CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
        CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON
        INTERPROCEDURAL_OPTIMIZATION ON)
else()
    target_sources(blocksim PRIVATE src/no_cuda.cpp)
endif()

include(CTest)
if(BUILD_TESTING)
    add_executable(blocksim_cpu_tests tests/cpu.cpp)
    target_include_directories(blocksim_cpu_tests PRIVATE src tests)
    target_link_libraries(blocksim_cpu_tests PRIVATE blocksim)
    add_test(NAME blocksim.cpu COMMAND blocksim_cpu_tests)

    if(BLOCKSIM_ENABLE_CUDA)
        add_executable(blocksim_cuda_tests tests/cuda.cpp)
        target_link_libraries(blocksim_cuda_tests PRIVATE blocksim)
        add_test(NAME blocksim.cuda COMMAND blocksim_cuda_tests)
    endif()
endif()
