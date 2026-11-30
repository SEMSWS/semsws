# SPDX-License-Identifier: GPL-3.0-or-later
# =============================================================================
# mesher/common — what the two meshers share
#
# The rules both meshers follow, written once: how the interfaces between
# layers are marked and named, the share of relief the surface taper gives a
# node, the hexahedral block a 3D doubling is made of, and the regular
# elevation grid (which smooth_kernel reads too). The box mesher and the
# sphere mesher link this, and through the latter so does every tool.
#
# On top of MFEM and nothing else, like the box mesher: it is below both
# meshers, so it can depend on neither, and below the solver, so it links no
# sem_* library.
# =============================================================================

add_library(sem_mesher_common STATIC
    src/ElevationGrid.cpp
    src/InterfaceMarking.cpp
)

target_include_directories(sem_mesher_common PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}/semsws>
)

find_package(MPI REQUIRED COMPONENTS CXX)
target_link_libraries(sem_mesher_common PUBLIC ${MFEM_LIBRARIES} MPI::MPI_CXX)
target_compile_features(sem_mesher_common PUBLIC cxx_std_17)

# Under a CUDA MFEM everything that links libmfem.a compiles as CUDA; see
# mesher/box/CMakeLists.txt for what leaving it on the host compiler does.
if(SEM_USE_CUDA)
    set_source_files_properties(src/ElevationGrid.cpp src/InterfaceMarking.cpp
                                PROPERTIES LANGUAGE CUDA)
endif()

include(GNUInstallDirs)
install(TARGETS sem_mesher_common EXPORT semswsTargets ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/semsws
        FILES_MATCHING PATTERN "*.hpp")
