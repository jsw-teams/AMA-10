cmake_minimum_required(VERSION 3.16)
project(AMA10 VERSION 2026.12.20 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

option(AMA10_ENABLE_OPENMP "Enable OpenMP parallelization if available" ON)
option(AMA10_NATIVE_ARCH "Enable -march=native (AVX2/FMA/NEON) optimizations" ON)

add_library(ama10_core STATIC
    src/tensor.c
    src/spectral.c
    src/hkv.c
    src/opencl_backend.c
    src/opencl_core.c
    src/chunking.c
    src/core.c
    src/transfusion.c
    src/omni.c
    src/optim.c
    src/data.c
    src/align.c
    src/eval.c
    src/runtime.c
)

target_include_directories(ama10_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(MSVC)
    target_compile_options(ama10_core PRIVATE /W4 /O2 /arch:AVX2)
else()
    target_compile_options(ama10_core PRIVATE -O3 -Wall -Wextra -Wpedantic)
    if(AMA10_NATIVE_ARCH)
        target_compile_options(ama10_core PRIVATE -march=native)
    endif()
    target_link_libraries(ama10_core PUBLIC m)
endif()

if(AMA10_ENABLE_OPENMP)
    find_package(OpenMP)
    if(OpenMP_C_FOUND)
        target_link_libraries(ama10_core PUBLIC OpenMP::OpenMP_C)
        target_compile_definitions(ama10_core PUBLIC AMA10_USE_OPENMP=1)
    endif()
endif()

add_executable(ama10 src/main.c)
target_link_libraries(ama10 PRIVATE ama10_core)

add_executable(test_ama10 tests/test_ama10.c)
target_link_libraries(test_ama10 PRIVATE ama10_core)

enable_testing()
add_test(NAME ama10_full_suite COMMAND test_ama10)
