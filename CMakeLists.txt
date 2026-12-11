cmake_minimum_required(VERSION 3.8)

project(CONDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED True)

include_directories(${PROJECT_SOURCE_DIR}/include)
#OpenMP
find_package(OpenMP)
if (OPENMP_FOUND)
    set (CMAKE_C_FLAGS "${CMAKE_C_FLAGS} ${OpenMP_C_FLAGS}")
    set (CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${OpenMP_CXX_FLAGS}")
else()
    message(FATAL_ERROR "no OpenMP supprot")
endif()
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-builtin-malloc -fno-builtin-calloc -fno-builtin-realloc -fno-builtin-free")
add_compile_options(-O3 -Wall)
add_definitions(-DINFO)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-march=x86-64-v3" CONDA_HAS_X86_64_V3)
    if(CONDA_HAS_X86_64_V3)
        add_compile_options(-march=x86-64-v3)
    else()
        # GCC 9 supports the individual features but has no x86-64-v3 target name.
        add_compile_options(-march=x86-64 -mavx2 -mbmi -mbmi2 -mcx16 -mf16c -mfma
                            -mlzcnt -mmovbe -mpopcnt -msahf -msse4.2 -mxsave)
    endif()
    set(CONDA_INTERNALS_ARCHIVE "${PROJECT_SOURCE_DIR}/lib/libconda_internals.a")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
    add_compile_options(-march=armv8-a)
    set(CONDA_INTERNALS_ARCHIVE "${PROJECT_SOURCE_DIR}/lib/libconda_internals_aarch64.a")
else()
    message(FATAL_ERROR "No CONDA internals archive for ${CMAKE_SYSTEM_PROCESSOR}")
endif()

add_subdirectory(src)
add_subdirectory(tests)
