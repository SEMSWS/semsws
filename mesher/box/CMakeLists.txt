# SPDX-License-Identifier: GPL-3.0-or-later
# =============================================================================
# mesher/box — the Cartesian mesh generator (box_mesh)
#
# A separate program from the solver, sharing none of the sem_* libraries. It
# meets the solver at a mesh file and nothing else: the file, the element
# attributes on it, the boundary attributes, and the named attribute sets.
#
# It is not independent of MFEM — writing the native format with high-order
# nodes by hand is not realistic — so "separate" means a separate target on top
# of MFEM, not a separate dependency set.
#
# It lives in this repository rather than beside it so that one `ctest` covers
# both halves of that contract. The boundary-attribute numbering in particular
# is held here and in include/common/BoundaryUtils.hpp independently, and a
# drift between them damps the wrong face while the run still succeeds.
# =============================================================================

add_library(sem_box_mesher STATIC
    src/BandedBox.cpp
    src/ElevationFit.cpp
)

target_include_directories(sem_box_mesher PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

# MPI is taken as a target, found in this directory. It used to come from
# ${MPI_LIBRARIES} and ${MPI_INCLUDE_PATH}, FindMPI's backward-compatibility
# variables, borrowed from src/ through PARENT_SCOPE -- and those reached
# `sem_box_mesher` but not the executables that link it, because a bare `-lmpi`
# among a PUBLIC list is a flag rather than a library and does not propagate
# the way a target does. Nothing said so while the linker was `mpicxx`, which
# adds -lmpi of its own accord. Under a CUDA MFEM the link driver is plain
# g++, and the mesher's three test executables failed on every MPI symbol in
# libmfem.a while `box_mesh` -- which happens to also link yaml-cpp -- went
# through.
find_package(MPI REQUIRED COMPONENTS CXX)

# The `mfem` target carries its own include directories, the TPL ones included;
# listing MFEM_INCLUDE_DIRS here as well would pick up MFEM's headers without
# hypre's and hide that the target is what matters.
target_link_libraries(sem_box_mesher PUBLIC ${MFEM_LIBRARIES} MPI::MPI_CXX
                      sem_mesher_common)
target_compile_features(sem_box_mesher PUBLIC cxx_std_17)

# Under a CUDA MFEM everything that links libmfem.a is compiled and linked by
# nvcc, here as much as in src/. Leaving a target on the host compiler does
# not fail where it is written: it fails at the link, first on nvcc-only flags
# MFEM's config.mk hands over and then on cudart symbols nvcc would have
# linked by itself. Anything below that links sem_box_mesher belongs in this list.
if(SEM_USE_CUDA)
    set_source_files_properties(src/BandedBox.cpp
                                src/ElevationFit.cpp
                                src/BoxConfig.cpp
                                src/box_mesh.cpp
                                PROPERTIES LANGUAGE CUDA)
endif()

# The tool. yaml-cpp is the only thing it needs beyond the library, and it is
# the parser the rest of the project already uses -- a second one would be a
# second set of behaviours for the same file format.
find_package(yaml-cpp 0.9.0 REQUIRED)
# The description, read apart from the program that builds it, so that a test
# can hold it to the solver's own (test/unit/box_config_schema_test.cpp).
add_library(sem_box_config STATIC src/BoxConfig.cpp)
target_link_libraries(sem_box_config PUBLIC sem_box_mesher yaml-cpp::yaml-cpp)
target_compile_features(sem_box_config PUBLIC cxx_std_17)
add_executable(box_mesh src/box_mesh.cpp)
target_link_libraries(box_mesh PRIVATE sem_box_config)
# The tools' command-line parser and error handling (src/tools/ToolArgs.hpp,
# ToolMain.hpp), header-only, so that box_mesh parses and fails as every tool
# does without linking a sem_* library.
target_include_directories(box_mesh PRIVATE ${PROJECT_SOURCE_DIR}/src/tools)
# Say the linker language rather than leave CMake to infer it. src/'s
# executables are inferred correctly because every source they own is CUDA;
# this one was not, and an inferred CXX link is where the nvcc-only flags in
# MFEM's config.mk surface as "g++: unrecognized command line option
# '-Xlinker=-rpath,...'".
if(SEM_USE_CUDA)
    set_target_properties(box_mesh PROPERTIES LINKER_LANGUAGE CUDA)
endif()
target_compile_features(box_mesh PRIVATE cxx_std_17)

# Installed alongside the solver's own tools. A mesher that builds but does not
# install is a mesher nobody can run from an installed prefix, which is where
# the pytest suites look for it.
include(GNUInstallDirs)
install(TARGETS box_mesh RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(TARGETS sem_box_mesher sem_box_config ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/semsws
        FILES_MATCHING PATTERN "*.hpp")

# -----------------------------------------------------------------------------
# Tests — standalone self-asserting executables, as under test/unit/.
# Serial: the mesher builds a serial Mesh and writes it; partitioning is the
# solver-side tool's job.
# -----------------------------------------------------------------------------
if(SEMSWS_BUILD_TESTS)
    function(add_mesher_test name)
        if(SEM_USE_CUDA)
            set_source_files_properties(test/${name}.cpp PROPERTIES LANGUAGE CUDA)
        endif()
        add_executable(${name} test/${name}.cpp)
        if(SEM_USE_CUDA)
            set_target_properties(${name} PROPERTIES LINKER_LANGUAGE CUDA)
        endif()
        target_link_libraries(${name} PRIVATE sem_box_mesher)
        # The solver's include tree, for the tests only. `common/BoundaryUtils.hpp`
        # is header-only, and the boundary test has to read the solver's own
        # name-to-attribute map rather than restate it: this convention is held
        # in two places by construction, and a drift between them damps the
        # wrong face while the run still succeeds. The library above stays
        # independent; only the test knows both sides.
        target_include_directories(${name} PRIVATE ${PROJECT_SOURCE_DIR}/include)
        target_compile_features(${name} PRIVATE cxx_std_17)
        add_test(NAME ${name} COMMAND ${name})
    endfunction()

    add_mesher_test(banded_box_test)
    add_mesher_test(doubling_template_test)
    add_mesher_test(doubling_enumeration_test)
    add_mesher_test(topography_test)

    # Not registered with CTest: it writes a mesh to look at rather than
    # asserting anything.
    if(SEM_USE_CUDA)
        set_source_files_properties(test/dump_doubled_mesh.cpp PROPERTIES LANGUAGE CUDA)
    endif()
    add_executable(dump_doubled_mesh test/dump_doubled_mesh.cpp)
    if(SEM_USE_CUDA)
        set_target_properties(dump_doubled_mesh PROPERTIES LINKER_LANGUAGE CUDA)
    endif()
    target_link_libraries(dump_doubled_mesh PRIVATE sem_box_mesher)
    target_compile_features(dump_doubled_mesh PRIVATE cxx_std_17)

    if(SEM_USE_CUDA)
        set_source_files_properties(test/dump_topography_mesh.cpp PROPERTIES LANGUAGE CUDA)
    endif()
    add_executable(dump_topography_mesh test/dump_topography_mesh.cpp)
    if(SEM_USE_CUDA)
        set_target_properties(dump_topography_mesh PROPERTIES LINKER_LANGUAGE CUDA)
    endif()
    target_link_libraries(dump_topography_mesh PRIVATE sem_box_mesher)
    target_compile_features(dump_topography_mesh PRIVATE cxx_std_17)
endif()
