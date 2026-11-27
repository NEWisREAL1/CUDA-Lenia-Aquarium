# Lenia CUDA benchmark -- CPE393 GPU project
cmake_minimum_required(VERSION 3.24)

# GPU arch: build for the GPU in this machine unless overridden
# (e.g. -DCMAKE_CUDA_ARCHITECTURES=86 when building for another machine).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(lenia LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(CUDAToolkit 12.0 REQUIRED)

option(LENIA_NVTX "Emit NVTX ranges (for nsys/ncu)" ON)
option(LENIA_BUILD_TESTS "Build the ctest suite" ON)

# ---------------------------------------------------------------------------
# Compiler flags. The CPU reference is a correctness reference: no fast-math.
# CMake's gcc Release default is -O3; the plan fixes -O2 for the CPU baseline.
# ---------------------------------------------------------------------------
if(MSVC)
  set(CMAKE_CXX_FLAGS_RELEASE "/O2 /Ob2 /DNDEBUG")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/fp:precise> $<$<COMPILE_LANGUAGE:CXX>:/W3>
                      $<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CXX>:/permissive->)
  add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX)
else()
  set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG")
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:-Wall> $<$<COMPILE_LANGUAGE:CXX>:-Wextra>)
endif()
# -lineinfo: source-level view in Nsight Compute without changing codegen.
add_compile_options($<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)

# ---------------------------------------------------------------------------
# Build info (git hash, flags, arch) baked into the binary for env.json/CSV.
# ---------------------------------------------------------------------------
find_package(Git QUIET)
set(LENIA_GIT_HASH "nogit")
set(LENIA_GIT_DIRTY "unknown")
if(GIT_FOUND AND EXISTS "${CMAKE_SOURCE_DIR}/.git")
  execute_process(COMMAND ${GIT_EXECUTABLE} rev-parse --short HEAD
                  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR} OUTPUT_VARIABLE LENIA_GIT_HASH
                  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET RESULT_VARIABLE _git_rc)
  if(NOT _git_rc EQUAL 0)
    set(LENIA_GIT_HASH "nocommit")
  endif()
  execute_process(COMMAND ${GIT_EXECUTABLE} status --porcelain --untracked-files=no
                  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR} OUTPUT_VARIABLE _git_status
                  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
  if(_git_status STREQUAL "")
    set(LENIA_GIT_DIRTY "clean")
  else()
    set(LENIA_GIT_DIRTY "dirty")
  endif()
endif()
if(CMAKE_BUILD_TYPE)
  set(LENIA_BUILD_TYPE "${CMAKE_BUILD_TYPE}")
  string(TOUPPER "${CMAKE_BUILD_TYPE}" _bt)
  set(LENIA_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${_bt}}")
  set(LENIA_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} ${CMAKE_CUDA_FLAGS_${_bt}} -lineinfo")
else()
  set(LENIA_BUILD_TYPE "multi-config")
  set(LENIA_CXX_FLAGS "${CMAKE_CXX_FLAGS} (per-config)")
  set(LENIA_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -lineinfo (per-config)")
endif()
if(MSVC)
  string(APPEND LENIA_CXX_FLAGS " /fp:precise")
endif()
string(STRIP "${LENIA_CXX_FLAGS}" LENIA_CXX_FLAGS)
string(STRIP "${LENIA_CUDA_FLAGS}" LENIA_CUDA_FLAGS)
# Flags go into C string literals: escape quotes.
string(REPLACE "\"" "\\\"" LENIA_CXX_FLAGS "${LENIA_CXX_FLAGS}")
string(REPLACE "\"" "\\\"" LENIA_CUDA_FLAGS "${LENIA_CUDA_FLAGS}")
set(LENIA_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES}")
if(DEFINED CMAKE_CUDA_ARCHITECTURES_NATIVE)
  set(LENIA_CUDA_ARCHS "${CMAKE_CUDA_ARCHITECTURES} (${CMAKE_CUDA_ARCHITECTURES_NATIVE})")
endif()
configure_file(src/util/build_info.h.in ${CMAKE_BINARY_DIR}/generated/build_info.h @ONLY)

# ---------------------------------------------------------------------------
# Library: core + util + sim + every implementation folder (src/impls/*).
# Folders starting with "_" (e.g. _template) are skeletons and not built.
# ---------------------------------------------------------------------------
file(GLOB LENIA_LIB_SOURCES CONFIGURE_DEPENDS
     src/core/*.cpp src/util/*.cpp src/util/*.cu src/sim/*.cpp)
file(GLOB LENIA_IMPL_SOURCES CONFIGURE_DEPENDS src/impls/*/*.cpp src/impls/*/*.cu)
list(FILTER LENIA_IMPL_SOURCES EXCLUDE REGEX "/src/impls/_[^/]*/")

add_library(lenia_lib STATIC ${LENIA_LIB_SOURCES} ${LENIA_IMPL_SOURCES})
target_include_directories(lenia_lib PUBLIC
  ${CMAKE_SOURCE_DIR}/src ${CMAKE_SOURCE_DIR}/third_party ${CMAKE_BINARY_DIR}/generated)
target_link_libraries(lenia_lib PUBLIC CUDA::cudart CUDA::cufft)
if(LENIA_NVTX)
  # NVTX3 is header-only and ships with the CUDA toolkit.
  target_compile_definitions(lenia_lib PUBLIC LENIA_USE_NVTX=1)
  target_include_directories(lenia_lib PUBLIC ${CUDAToolkit_INCLUDE_DIRS})
  if(NOT WIN32)
    target_link_libraries(lenia_lib PUBLIC ${CMAKE_DL_LIBS})
  endif()
endif()
set_target_properties(lenia_lib PROPERTIES CUDA_SEPARABLE_COMPILATION OFF)

# Compile-check the copy-me skeleton so it never rots (object library, never linked).
file(GLOB LENIA_TEMPLATE_SOURCES CONFIGURE_DEPENDS src/impls/_template/*.cu src/impls/_template/*.cpp)
if(LENIA_TEMPLATE_SOURCES)
  add_library(lenia_template_check OBJECT ${LENIA_TEMPLATE_SOURCES})
  target_link_libraries(lenia_template_check PRIVATE lenia_lib)
endif()

file(GLOB LENIA_APP_SOURCES CONFIGURE_DEPENDS src/app/*.cpp)
add_executable(lenia ${LENIA_APP_SOURCES})
target_link_libraries(lenia PRIVATE lenia_lib)

# ---------------------------------------------------------------------------
# Tests (ctest). Tiny homemade CHECK macro, no framework.
# Tests run from the source dir so relative paths (presets/...) resolve.
# ---------------------------------------------------------------------------
if(LENIA_BUILD_TESTS)
  enable_testing()
  file(GLOB LENIA_TEST_SOURCES CONFIGURE_DEPENDS tests/test_*.cpp)
  foreach(src ${LENIA_TEST_SOURCES})
    get_filename_component(name ${src} NAME_WE)
    add_executable(${name} ${src})
    target_link_libraries(${name} PRIVATE lenia_lib)
    target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/tests)
    add_test(NAME ${name} COMMAND ${name} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  endforeach()
endif()
