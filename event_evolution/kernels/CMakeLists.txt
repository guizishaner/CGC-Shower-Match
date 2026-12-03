# Build the standalone MGBW coordinate and H projection kernels loaded by build-kernels.
# This project needs no PYTHIA or LHAPDF. Configure it with empty CMAKE_BUILD_TYPE and
# CMAKE_CXX_FLAGS so that each target compiles with exactly the flags listed here.
cmake_minimum_required(VERSION 3.16)
project(mgbw_kernels CXX)
set(SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/../src")
function(kernel target source)
  add_library(${target} SHARED "${SOURCES}/${source}")
  target_compile_options(${target} PRIVATE ${ARGN})
  set_target_properties(${target} PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON
                        CXX_EXTENSIONS OFF PREFIX "" LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endfunction()
# Loaded by generator/kernels/build.py.
kernel(coordinate coordinate_kernel.cpp -O3)
target_include_directories(coordinate PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../include")
# Loaded by generator/kernels/build.py and generator/kernels/four_point.py.
kernel(coordinate_no_contract coordinate_kernel.cpp -O3 -ffp-contract=off)
target_include_directories(coordinate_no_contract PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/../include")
kernel(projection projection_kernel.cpp -O3 -ffp-contract=off)
