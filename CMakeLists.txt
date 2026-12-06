cmake_minimum_required(VERSION 3.18)
project(optrot1d LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(OPTROT1D_BUILD_PYTHON "Build the pyoptrot1d Python module" ON)
option(OPTROT1D_BUILD_EXAMPLES "Build the C++ example" OFF)

# ---------------------------------------------------------------------------
# Dependencies: Eigen (system install, otherwise downloaded), OpenMP (optional)
# ---------------------------------------------------------------------------
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT TARGET Eigen3::Eigen)
    message(STATUS "Eigen3 not found on the system -- downloading Eigen 3.4.0")
    include(FetchContent)
    FetchContent_Declare(eigen
        URL https://gitlab.com/libeigen/eigen/-/archive/3.4.0/eigen-3.4.0.tar.gz
        URL_HASH SHA256=8586084f71f9bde545ee7fa6d00288b264a2b7ac3607b974e54d13e7162c1c72)
    FetchContent_GetProperties(eigen)
    if(NOT eigen_POPULATED)
        FetchContent_Populate(eigen)
    endif()
    add_library(Eigen3::Eigen INTERFACE IMPORTED)
    set_target_properties(Eigen3::Eigen PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${eigen_SOURCE_DIR}")
endif()

find_package(OpenMP)
if(NOT OpenMP_CXX_FOUND)
    message(STATUS "OpenMP not found -- branch-and-bound runs single-threaded")
endif()

# ---------------------------------------------------------------------------
# Header-only engine
# ---------------------------------------------------------------------------
add_library(optrot1d INTERFACE)
target_include_directories(optrot1d INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(optrot1d INTERFACE Eigen3::Eigen)
if(OpenMP_CXX_FOUND)
    target_link_libraries(optrot1d INTERFACE OpenMP::OpenMP_CXX)
endif()

# ---------------------------------------------------------------------------
# Python module (pyoptrot1d._core)
# ---------------------------------------------------------------------------
if(OPTROT1D_BUILD_PYTHON)
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 2.12 CONFIG QUIET)
    if(NOT pybind11_FOUND)
        execute_process(
            COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
            OUTPUT_VARIABLE pybind11_DIR
            OUTPUT_STRIP_TRAILING_WHITESPACE)
        find_package(pybind11 2.12 CONFIG REQUIRED)
    endif()
    pybind11_add_module(_core src/bindings.cpp src/reference_triangles.cpp src/fusion_escapes.cpp)
    target_link_libraries(_core PRIVATE optrot1d)
    install(TARGETS _core LIBRARY DESTINATION pyoptrot1d)
endif()

# ---------------------------------------------------------------------------
# C++ example
# ---------------------------------------------------------------------------
if(OPTROT1D_BUILD_EXAMPLES)
    add_executable(quickstart examples/quickstart.cpp)
    target_link_libraries(quickstart PRIVATE optrot1d)
endif()
