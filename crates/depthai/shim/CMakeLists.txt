# Builds libdepthai_shim.a against an installed depthai-core (see ../build-prebuilt/build.sh).
cmake_minimum_required(VERSION 3.16)
project(dai_shim CXX)
set(CMAKE_CXX_STANDARD 14)
find_package(depthai CONFIG REQUIRED)
add_library(depthai_shim STATIC dai_shim.cpp)
target_link_libraries(depthai_shim PRIVATE depthai::core)
