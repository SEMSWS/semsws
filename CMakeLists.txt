# SPDX-License-Identifier: GPL-3.0-or-later
cmake_minimum_required(VERSION 3.20)

# C++ standard MUST be set before project() / find_package() so that every
# imported target (MFEM, adios2, HDF5) and every downstream .cpp inherits
# C++17. MFEM's dfem/ headers use CTAD + std::string_view / std::variant
# and fail to parse under C++14 on NVHPC.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

project(SEMSWS LANGUAGES C CXX VERSION 0.1.0)

set(CMAKE_INSTALL_RPATH_USE_LINK_PATH ON)
if(NOT DEFINED CMAKE_INSTALL_RPATH)
    set(CMAKE_INSTALL_RPATH "${CMAKE_INSTALL_PREFIX}/${CMAKE_INSTALL_LIBDIR}")
endif()

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    message(STATUS "CMAKE_BUILD_TYPE not set; defaulting to Release.")
    set(CMAKE_BUILD_TYPE Release CACHE STRING
        "Build type (Debug | Release | RelWithDebInfo | MinSizeRel)" FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
        "Debug" "Release" "RelWithDebInfo" "MinSizeRel")
endif()

include(GNUInstallDirs)

# A switch over an enum that misses a value is how a new material or physics
# goes unhandled in one place. Plain C++ only: nvcc's generated code is not ours
# to warn about.
add_compile_options("$<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang>:-Wswitch>")

add_subdirectory(src)

option(SEMSWS_BUILD_TESTS "Build C++ unit tests" ON)
if(SEMSWS_BUILD_TESTS)
    enable_testing()
endif()

# src/ decided whether this is a GPU build and called enable_language(CUDA),
# but that call only reaches src/ and below. mesher/ and test/unit/ link the
# same libmfem.a and so must compile the same way, which means enabling the
# language here, in the scope they are added from. Guarded on the flag src/
# pushed up; on a CPU MFEM this is a no-op.
if(SEM_USE_CUDA)
    enable_language(CUDA)
endif()

# The Cartesian mesh generator. Deliberately after src/ but sharing nothing
# with it: it links MFEM directly, not sem_*.
add_subdirectory(mesher)

# find_package(semsws): the layer libraries and `sem` (src/), and
# sem_mesher_common (mesher/common), as semsws::<name>.
install(EXPORT semswsTargets
    NAMESPACE semsws::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/semsws)

if(SEMSWS_BUILD_TESTS)
    add_subdirectory(test/unit)
    # Every #include stays within the layers its library declares
    # (src/CMakeLists.txt DEPS). Static libraries linked through `sem` never
    # fail on an undeclared dependency, so this is what catches one.
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        add_test(NAME layer_dependencies
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_layers.py
                         ${CMAKE_CURRENT_SOURCE_DIR})
        add_test(NAME layer_dependencies_are_caught
                 COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_layers_test.py
                         ${CMAKE_CURRENT_SOURCE_DIR})
    endif()
endif()
