# SPDX-License-Identifier: GPL-3.0-or-later
# =============================================================================
# Unit tests — standalone self-asserting C++ executables registered with CTest.
#
# Each test_* program returns 0 on success, non-zero on failure.
# =============================================================================

# Every test below is launched through the MPI launcher, single-rank ones
# included. Two thirds of these binaries call Mpi::Init, and on an HPC-X
# installation that call does not return unless the process was started by
# mpirun: the test hangs until the queue kills it rather than failing, which
# is how it presents -- every entry taking exactly the timeout. The launcher
# costs nothing for the handful that never touch MPI.
function(add_sem_test name)
    add_test(NAME ${name}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} 1
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:${name}>
                     ${MPIEXEC_POSTFLAGS})
endfunction()

# CRUST1.0 is fetched, not shipped (scripts/fetch_crust1.sh). A test that reads
# it returns 77 without it, which CTest reports as a skip: a skip is not a pass,
# since without the data the test asserts nothing. SEMSWS_DATA points at the
# source tree's data/ so a build tree outside it still finds the fetched copy.
function(sem_test_needs_crust1 name)
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77
                         ENVIRONMENT "SEMSWS_DATA=${PROJECT_SOURCE_DIR}/data")
endfunction()

function(add_sem_unit_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE sem_srcrecv sem_config)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_features(${name} PRIVATE cxx_std_17)
    add_sem_test(${name})
endfunction()

# A material read from a file, checked on a mesh. sem_material carries the
# coefficient and sem_geo the table underneath it; MFEM comes with them.
function(add_sem_material_grid_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE sem_material sem_geo sem_config)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_features(${name} PRIVATE cxx_std_17)
    add_sem_test(${name})
endfunction()

# Helper that links against sem_fwi (and its transitive deps) for the
# sensitivity kernel tests. Keeps the default helper above light for observed-data
# tests that don't need FWI symbols.
function(add_sem_fwi_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE sem_fwi sem_integ sem_material sem_config)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_features(${name} PRIVATE cxx_std_17)
    add_sem_test(${name})
endfunction()

# Geodesy layer — pure math, no MFEM objects and no MPI, so these link only
# sem_geo and run in a fraction of a second.
function(add_sem_geo_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE sem_geo)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_features(${name} PRIVATE cxx_std_17)
    add_sem_test(${name})
endfunction()

add_sem_geo_test(geo_coords_test)
add_sem_geo_test(geo_chunk_map_test)
add_sem_geo_test(geo_radial_model_test)
add_sem_geo_test(geo_ellipticity_test)
add_sem_geo_test(geo_normal_modes_test)
add_sem_geo_test(geo_crust1_test)
add_sem_geo_test(geo_crust1_surface_test)
sem_test_needs_crust1(geo_crust1_test)
sem_test_needs_crust1(geo_crust1_surface_test)
add_sem_geo_test(geo_column_table_test)
add_sem_geo_test(geo_geographic_grid_test)

# Spherical mesh generation. RadialLayering is still pure geometry, so it
# links only sem_sphere_mesher + sem_geo.
function(add_sem_mesh_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE sem_sphere_mesher sem_geo)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_features(${name} PRIVATE cxx_std_17)
    add_sem_test(${name})
endfunction()

add_sem_mesh_test(geo_layered_model_test)
add_sem_mesh_test(mesh_radial_layering_test)
# The grid-line / cell registration flag, whose test compared the span with
# itself and so reported every file as grid-line.
add_sem_mesh_test(mesh_gmt_registration_test)
# A relief box over the date line, read from both sides of the file.
add_sem_mesh_test(mesh_gmt_date_line_test)
# Builds real mfem::Mesh objects, so it needs MFEM but still no MPI.
add_sem_mesh_test(mesh_chunk_test)
add_sem_mesh_test(mesh_global_test)
add_sem_mesh_test(mesh_doubling_planner_test)
add_sem_geo_test(mesh_provenance_test)
add_sem_mesh_test(mesh_reference_block_test)
add_sem_mesh_test(mesh_radial_surface_fit_test)
add_sem_mesh_test(mesh_gridded_surface_test)
add_sem_mesh_test(mesh_interface_smoothing_test)

# The mesher itself. Everything below the tool has tests; the tool had none,
# and every defect found in it so far was found by running it by hand. It links
# nothing -- it runs the binary and reads what it says -- so it needs the path,
# which CTest supplies.
add_executable(sphere_mesh_tool_test sphere_mesh_tool_test.cpp)
target_include_directories(sphere_mesh_tool_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(sphere_mesh_tool_test PRIVATE cxx_std_17)
# For `Geo::BundledCrust1`: the test has to look for the data the same way the
# tool does, or it skips its only CRUST1.0 coverage on a build where the tool
# finds it and the test does not.
target_link_libraries(sphere_mesh_tool_test PRIVATE sem_geo)
add_test(NAME sphere_mesh_tool_test
         COMMAND sphere_mesh_tool_test $<TARGET_FILE:sphere_mesh>)
sem_test_needs_crust1(sphere_mesh_tool_test)
add_dependencies(sphere_mesh_tool_test sphere_mesh)

# The model-to-grid tool, likewise. Its two safeguards -- splitting a level off
# a discontinuity, and refusing two levels the table would fold into one -- were
# both silently skipped by a descending axis, and nothing ran it.
add_executable(model_grid_tool_test model_grid_tool_test.cpp)
target_include_directories(model_grid_tool_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(model_grid_tool_test PRIVATE cxx_std_17)
# Require.hpp reports through MPI, and this test links no sem_* library to
# bring it in. With mpicxx as the compiler that went unnoticed; a CUDA build
# links with g++ and failed on MPI_Initialized. Found here, as mesher/box
# does, because src/'s MPI target is not visible from this directory.
find_package(MPI REQUIRED COMPONENTS CXX)
target_link_libraries(model_grid_tool_test PRIVATE MPI::MPI_CXX)
add_test(NAME model_grid_tool_test
         COMMAND model_grid_tool_test $<TARGET_FILE:model_grid>)
sem_test_needs_crust1(model_grid_tool_test)
add_dependencies(model_grid_tool_test model_grid)

# The toroidal-mode tool: what it refuses, and the degrees it found nothing for.
add_executable(normal_modes_tool_test normal_modes_tool_test.cpp)
target_include_directories(normal_modes_tool_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(normal_modes_tool_test PRIVATE cxx_std_17)
target_link_libraries(normal_modes_tool_test PRIVATE MPI::MPI_CXX)
add_test(NAME normal_modes_tool_test
         COMMAND normal_modes_tool_test $<TARGET_FILE:normal_modes>)
add_dependencies(normal_modes_tool_test normal_modes)

# A partition file only proves itself when read the way the solver reads it,
# which needs one rank per partition -- so this one is registered per rank
# count rather than run serially like its neighbours above.
add_executable(mesh_part_writer_test mesh_part_writer_test.cpp)
target_include_directories(mesh_part_writer_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(mesh_part_writer_test PRIVATE sem_sphere_mesher sem_util sem_geo)
target_compile_features(mesh_part_writer_test PRIVATE cxx_std_17)
foreach(np 1 2 4)
    add_test(NAME mesh_part_writer_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:mesh_part_writer_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# Evaluating a 1D reference model on a mesh built from it, so it needs the
# material layer as well as the mesher.
function(add_sem_material_mesh_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE sem_material sem_sphere_mesher sem_geo sem_config)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_features(${name} PRIVATE cxx_std_17)
    add_sem_test(${name})
endfunction()

add_sem_material_mesh_test(material_radial_coefficient_test)
add_sem_material_mesh_test(material_mixed_radial_test)
sem_test_needs_crust1(material_mixed_radial_test)
add_sem_material_mesh_test(material_geographic_model_test)
add_sem_material_mesh_test(material_geographic_config_test)

# A geographic model read once per node and shared through one window, at the
# rank counts that share it: the same model as a rank's own read, and the same
# refusal on every rank.
add_executable(material_node_shared_grid_test material_node_shared_grid_test.cpp)
target_link_libraries(material_node_shared_grid_test PRIVATE sem_material sem_geo sem_config)
target_include_directories(material_node_shared_grid_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(material_node_shared_grid_test PRIVATE cxx_std_17)
foreach(np 1 2 4)
    add_test(NAME material_node_shared_grid_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:material_node_shared_grid_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# CRUST1.0 read on one rank and broadcast, at the rank counts that share it:
# the same cells as a rank's own read, one read per tables, the same refusal.
add_executable(material_crust1_shared_test material_crust1_shared_test.cpp)
target_link_libraries(material_crust1_shared_test PRIVATE sem_material sem_geo sem_config)
target_include_directories(material_crust1_shared_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(material_crust1_shared_test PRIVATE cxx_std_17)
foreach(np 1 2 4)
    add_test(NAME material_crust1_shared_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:material_crust1_shared_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()




# The ocean load lives in the operator layer but is checked against a mesh, so
# it needs both.
function(add_sem_operator_mesh_test name)
    add_executable(${name} ${name}.cpp)
    target_link_libraries(${name} PRIVATE sem_operator sem_sphere_mesher sem_material
                          sem_config sem_geo)
    target_include_directories(${name} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_features(${name} PRIVATE cxx_std_17)
    add_sem_test(${name})
endfunction()

add_sem_operator_mesh_test(operator_ocean_load_test)
# The whole operator, stepped with and without the water: it needs the source
# collection the operator links against, so it takes everything.
add_executable(operator_ocean_normal_test operator_ocean_normal_test.cpp)
target_link_libraries(operator_ocean_normal_test PRIVATE sem)
target_include_directories(operator_ocean_normal_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(operator_ocean_normal_test PRIVATE cxx_std_17)
# On the host, and on mfem's debug device, which takes the device path.
foreach(dev cpu debug)
    foreach(np 1 2)
        add_test(NAME operator_ocean_normal_test_${dev}_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE}
                         ${MPIEXEC_NUMPROC_FLAG} ${np}
                         ${MPIEXEC_PREFLAGS}
                         $<TARGET_FILE:operator_ocean_normal_test>
                         ${MPIEXEC_POSTFLAGS})
        set_tests_properties(operator_ocean_normal_test_${dev}_np${np}
                             PROPERTIES ENVIRONMENT "SEMSWS_TEST_DEVICE=${dev}")
    endforeach()
endforeach()
add_sem_operator_mesh_test(operator_cerjan_taper_test)

add_sem_unit_test(config_cubed_sphere_test)
add_sem_unit_test(observed_types_test)
add_sem_unit_test(vanrossum_misfit_test)
# envelope_misfit_test -- the Hilbert transform's antisymmetry, envelopes of a
# windowed cosine, a monotone J in a time shift, the adjoint source and the
# Gauss-Newton term against finite differences, plain and normalised.
add_sem_unit_test(envelope_misfit_test)
# envelope_probe -- not a test: prints what the envelope misfit computes for
# given traces, for the plots that check it (no add_test).
add_executable(envelope_probe envelope_probe.cpp)
target_link_libraries(envelope_probe PRIVATE sem_srcrecv sem_config)
target_compile_features(envelope_probe PRIVATE cxx_std_17)
# das_fibre_test -- DAS channel layout along a fibre, shortened gauges at its
# ends, a gauge around a corner, a fibre on a slope, an arc drawn as chords
# converging at second order, and the end difference against the N-point
# average of the axial strain.
add_sem_unit_test(das_fibre_test)
# The collocation the whole scheme rests on, checked rather than named.
add_sem_unit_test(sem_basis_test)
# The validator, which had a hundred and eight refusals and no test.
add_sem_unit_test(config_validation_test)
# Every row of ConfigSchema() against a config that states it and against
# each way of getting it wrong.
add_sem_unit_test(config_schema_test)
# mesh.box as the solver's schema has it and as box_mesh reads it: the same keys
# and the same verdicts, the two sharing no library.
add_sem_unit_test(box_config_schema_test)
target_link_libraries(box_config_schema_test PRIVATE sem_box_config)
# The fluid-solid mesh partition: pairs kept, phases balanced, no part without.
add_sem_unit_test(coupled_partition_test)
# The acoustic phi-source: starts at zero, does not drift.
add_sem_unit_test(phi_integration_test)
# The cc_pair noise model: whitening and the jitter correction against a
# dense reference built from the definitions.
add_sem_unit_test(cc_noise_model_test)
# The normalised cc_pair residual: gradient, linearisation and Gauss-Newton
# product against central differences on random correlations.
add_sem_unit_test(cc_unit_correlation_test)
add_sem_material_grid_test(material_cartesian_grid_test)
# `by_attribute_mixed`, whose three sub-modes had no test and no example config
# in this tree. Same helper: the builder and the grid reader, on a real mesh.
add_sem_material_grid_test(material_mixed_modes_test)
# plain `by_attribute`, the one table format that is not a lattice and stays on
# its own reader. It had no test in either repo: every `by_attribute` under
# test/ was `by_attribute_mixed`.
add_sem_material_grid_test(material_by_attribute_test)

# The attribute mask, at the rank counts that made it disagree with itself.
# A DOF on both an attribute boundary and a partition boundary was decided
# from one rank's elements only.
add_executable(attribute_mask_mpi_test attribute_mask_mpi_test.cpp)
target_link_libraries(attribute_mask_mpi_test PRIVATE sem_material sem_config)
target_include_directories(attribute_mask_mpi_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(attribute_mask_mpi_test PRIVATE cxx_std_17)
foreach(np 1 2 4)
    add_test(NAME attribute_mask_mpi_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:attribute_mask_mpi_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# boundary.dirichlet on a rank that touches the boundary in one vertex.
add_executable(boundary_vdofs_mpi_test boundary_vdofs_mpi_test.cpp)
target_include_directories(boundary_vdofs_mpi_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(boundary_vdofs_mpi_test PRIVATE sem)
target_compile_features(boundary_vdofs_mpi_test PRIVATE cxx_std_17)
foreach(np 1 2)
    add_test(NAME boundary_vdofs_mpi_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:boundary_vdofs_mpi_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# The time loop's parallel assembly, against MFEM's P P^T.
add_executable(shared_dof_sum_mpi_test shared_dof_sum_mpi_test.cpp)
target_link_libraries(shared_dof_sum_mpi_test PRIVATE sem)
target_compile_features(shared_dof_sum_mpi_test PRIVATE cxx_std_17)
foreach(np 1 2 4)
    add_test(NAME shared_dof_sum_mpi_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:shared_dof_sum_mpi_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# Registered unconditionally: CrossCorrelation falls back to its direct O(n²)
# reference when built without FFTW, so the test is meaningful in both builds
# (and covers the fallback itself).
add_sem_unit_test(cross_correlation_test)
add_sem_unit_test(observed_resampler_test)
add_sem_unit_test(observed_resampler_alias_test)
add_sem_unit_test(hdf5_reader_catalog_test)
add_sem_unit_test(hdf5_reader_hyperslab_test)
add_sem_unit_test(hdf5_reader_compression_test)
add_sem_unit_test(hdf5_srcrecv_reader_basic_test)
add_sem_unit_test(h5_link_name_test)
add_sem_unit_test(stf_external_dt_test)
add_sem_unit_test(hdf5_srcrecv_reader_sources_test)

# The same bundle read on rank 0 only, at the rank counts that share it.
add_executable(hdf5_srcrecv_reader_root_test hdf5_srcrecv_reader_root_test.cpp)
target_link_libraries(hdf5_srcrecv_reader_root_test PRIVATE sem_config)
target_include_directories(hdf5_srcrecv_reader_root_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(hdf5_srcrecv_reader_root_test PRIVATE cxx_std_17)
foreach(np 1 2 4)
    add_test(NAME hdf5_srcrecv_reader_root_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:hdf5_srcrecv_reader_root_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# The .bp field writer, which had no test and could truncate a 3D field to a
# fifth of itself and return 0.
add_executable(adios2_field_shape_test adios2_field_shape_test.cpp)
target_link_libraries(adios2_field_shape_test PRIVATE sem_io sem_material)
target_include_directories(adios2_field_shape_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(adios2_field_shape_test PRIVATE cxx_std_17)
add_sem_test(adios2_field_shape_test)

# The .bp field reader across the two precisions. `InquireVariable` is typed,
# so a double build asking for its own `real_t` on a single-precision file got
# an empty handle and reported it as the variable being absent -- which is
# every model carried back from the Earth Simulator. The fixture is written by
# hand through the ADIOS2 API, because `SaveFieldBP` can only write `real_t`.
add_executable(adios2_field_precision_test adios2_field_precision_test.cpp)
target_link_libraries(adios2_field_precision_test PRIVATE sem_io sem_material)
target_include_directories(adios2_field_precision_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(adios2_field_precision_test PRIVATE cxx_std_17)
add_sem_test(adios2_field_precision_test)

# cerjan_box_guard_test — the box sponge refuses a boundary that is not a face
# of the bounding box it measures from.
add_executable(cerjan_box_guard_test cerjan_box_guard_test.cpp)
target_include_directories(cerjan_box_guard_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(cerjan_box_guard_test PRIVATE sem)
target_compile_features(cerjan_box_guard_test PRIVATE cxx_std_17)
add_sem_test(cerjan_box_guard_test)

# The step time is t0 + (k + 1) dt from the step index, not a running sum.
add_executable(runner_step_time_test runner_step_time_test.cpp)
target_include_directories(runner_step_time_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(runner_step_time_test PRIVATE sem)
target_compile_features(runner_step_time_test PRIVATE cxx_std_17)
add_sem_test(runner_step_time_test)

# adjoint_source_operator_test — exercises AdjointSource::ApplyTimeOperator.
# Needs the whole runtime-linked chain (receivers + util + operator etc.).
add_executable(adjoint_source_operator_test adjoint_source_operator_test.cpp)
target_include_directories(adjoint_source_operator_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(adjoint_source_operator_test PRIVATE sem)
target_compile_features(adjoint_source_operator_test PRIVATE cxx_std_17)
add_sem_test(adjoint_source_operator_test)

# dU/d(1/Q): the term the published Q kernel omits. Links sem_integ for the
# Emmerich & Korn fit; no FWI symbols needed.
add_executable(attenuation_dU_dqinv_test attenuation_dU_dqinv_test.cpp)
target_include_directories(attenuation_dU_dqinv_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(attenuation_dU_dqinv_test PRIVATE sem_integ sem_config)
target_compile_features(attenuation_dU_dqinv_test PRIVATE cxx_std_17)
add_sem_test(attenuation_dU_dqinv_test)

# A space's geometry shared between its stiffness integrator and the FWI
# kernels while the integrator lives.
add_executable(shared_geometry_test shared_geometry_test.cpp)
target_link_libraries(shared_geometry_test PRIVATE sem_integ)
target_compile_features(shared_geometry_test PRIVATE cxx_std_17)
add_sem_test(shared_geometry_test)

# The attenuation memory's one state buffer, its views, and the swap the
# adjoint sweep trades forward and adjoint memory with.
add_executable(attenuation_state_swap_test attenuation_state_swap_test.cpp)
target_link_libraries(attenuation_state_swap_test PRIVATE sem_integ)
target_compile_features(attenuation_state_swap_test PRIVATE cxx_std_17)
add_sem_test(attenuation_state_swap_test)

# lambda must be re-formed from the corrected kappa/mu, not left at its user
# value. Mesh-free: the material is built from dimensions and SetConstant.
add_executable(attenuation_moduli_consistency_test attenuation_moduli_consistency_test.cpp)
target_include_directories(attenuation_moduli_consistency_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(attenuation_moduli_consistency_test PRIVATE sem_material sem_integ sem_config)
target_compile_features(attenuation_moduli_consistency_test PRIVATE cxx_std_17)
add_sem_test(attenuation_moduli_consistency_test)

# dof_ordering_offset_test — a vector gather map is the x map plus a fixed
# component offset, under byNODES and byVDIM.
add_executable(dof_ordering_offset_test dof_ordering_offset_test.cpp)
target_include_directories(dof_ordering_offset_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(dof_ordering_offset_test PRIVATE sem_integ)
target_compile_features(dof_ordering_offset_test PRIVATE cxx_std_17)
add_sem_test(dof_ordering_offset_test)

# The defining property of the adjoint kernel, which no FD test can see: the
# untransposed version agrees to O((omega dt)^2). Needs a real ParMesh/FE space.
add_executable(visco_adjoint_transpose_test visco_adjoint_transpose_test.cpp)
target_include_directories(visco_adjoint_transpose_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(visco_adjoint_transpose_test PRIVATE sem_integ sem_config)
target_compile_features(visco_adjoint_transpose_test PRIVATE cxx_std_17)
add_sem_test(visco_adjoint_transpose_test)

# The smoother's preconditioner choice. Pins that the answer does not
# depend on it, which is what lets the cheap one be used in 3D.
add_sem_fwi_test(helmholtz_precond_test)

# Kernels written, reset and used again, also under MFEM's debug device, which
# faults on a host access a device vector was not told of.
add_sem_fwi_test(kernel_save_reset_test)
add_test(NAME kernel_save_reset_test_debug_device
         COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1 ${MPIEXEC_PREFLAGS}
                 $<TARGET_FILE:kernel_save_reset_test> ${MPIEXEC_POSTFLAGS})
set_tests_properties(kernel_save_reset_test_debug_device PROPERTIES
                     ENVIRONMENT "SEMSWS_TEST_DEVICE=debug")

# Whether a boundary element may sit on an interior face, and survive
# partitioning. The interface design rests on both.
add_executable(interior_boundary_test interior_boundary_test.cpp)
target_link_libraries(interior_boundary_test PRIVATE sem_util sem_config)
target_include_directories(interior_boundary_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(interior_boundary_test PRIVATE cxx_std_17)
add_sem_test(interior_boundary_test)

# PointFinder is registered per rank count for the same reason as the surface
# projector below: a query point sits in one rank's element and in no other's,
# and the result is agreed in a collective.
add_executable(point_finder_faces_test point_finder_faces_test.cpp)
target_link_libraries(point_finder_faces_test PRIVATE sem_util sem_config)
target_include_directories(point_finder_faces_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(point_finder_faces_test PRIVATE cxx_std_17)
foreach(np 1 2 4)
    add_test(NAME point_finder_faces_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:point_finder_faces_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# The surface projector is collective -- a station sits on one rank's piece of
# the boundary and on no other's -- so it is registered per rank count.
add_executable(surface_projector_test surface_projector_test.cpp)
target_link_libraries(surface_projector_test PRIVATE sem_util sem_config)
target_include_directories(surface_projector_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(surface_projector_test PRIVATE cxx_std_17)
foreach(np 1 2 4)
    add_test(NAME surface_projector_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:surface_projector_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# The ocean load is a surface integral assembled per rank and reduced, and a
# partition of a ball that holds none of the surface is ordinary, so this one
# is registered per rank count too.
add_executable(ocean_load_test ocean_load_test.cpp)
target_link_libraries(ocean_load_test PRIVATE sem)
target_include_directories(ocean_load_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(ocean_load_test PRIVATE cxx_std_17)

# MPI test — built like the others but registered once per rank count so
# `ctest` exercises nprocs=1,2,4 without relying on a particular launcher.
add_executable(hdf5_reader_mpi_test hdf5_reader_mpi_test.cpp)
target_link_libraries(hdf5_reader_mpi_test PRIVATE sem_srcrecv sem_config)
target_include_directories(hdf5_reader_mpi_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(hdf5_reader_mpi_test PRIVATE cxx_std_17)
# CCObservedData's row fetch resolves ownership through a real ReceiverArray,
# and Load() broadcasts, so this is an MPI test on the full `sem` chain.
add_executable(cc_observed_reader_test cc_observed_reader_test.cpp)
target_link_libraries(cc_observed_reader_test PRIVATE sem)
target_include_directories(cc_observed_reader_test PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR} ${HDF5_INCLUDE_DIRS})
target_compile_features(cc_observed_reader_test PRIVATE cxx_std_17)
foreach(np 1 2)
    add_test(NAME cc_observed_reader_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:cc_observed_reader_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# cc_pair gradient gate: g == dJ/du by central differences on the traces.
add_executable(cc_gradient_fd_test cc_gradient_fd_test.cpp)
target_link_libraries(cc_gradient_fd_test PRIVATE sem)
target_include_directories(cc_gradient_fd_test PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR} ${HDF5_INCLUDE_DIRS})
target_compile_features(cc_gradient_fd_test PRIVATE cxx_std_17)
foreach(np 1 2)
    add_test(NAME cc_gradient_fd_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:cc_gradient_fd_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# The observed traces on the simulation's time axis, the bundle's @t0 against
# simulation.t0 included.
add_executable(observed_align_test observed_align_test.cpp)
target_link_libraries(observed_align_test PRIVATE sem)
target_include_directories(observed_align_test PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR} ${HDF5_INCLUDE_DIRS})
target_compile_features(observed_align_test PRIVATE cxx_std_17)
add_sem_test(observed_align_test)

# normalized_correlation's adjoint source of a near-silent synthetic: finite,
# and scaling as 1/a (the single-precision NaN of the jpower line).
add_executable(nc_adjoint_scale_test nc_adjoint_scale_test.cpp)
target_link_libraries(nc_adjoint_scale_test PRIVATE sem)
target_include_directories(nc_adjoint_scale_test PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR} ${HDF5_INCLUDE_DIRS})
target_compile_features(nc_adjoint_scale_test PRIVATE cxx_std_17)
foreach(np 1 2)
    add_test(NAME nc_adjoint_scale_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:nc_adjoint_scale_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# inversion.energy_floor_rel: a near-silent trace left out of the
# energy-normalised misfits, nothing else changed.
add_executable(energy_floor_test energy_floor_test.cpp)
target_link_libraries(energy_floor_test PRIVATE sem)
target_include_directories(energy_floor_test PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR} ${HDF5_INCLUDE_DIRS})
target_compile_features(energy_floor_test PRIVATE cxx_std_17)
foreach(np 1 2)
    add_test(NAME energy_floor_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:energy_floor_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# Gauss-Newton data term: the linearised residual's adjoint source is
# J_d^T H_d du for l2_waveform and cc_pair (linearisation, symmetry, scale).
add_executable(gn_linearized_residual_test gn_linearized_residual_test.cpp)
target_link_libraries(gn_linearized_residual_test PRIVATE sem)
target_include_directories(gn_linearized_residual_test PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR} ${HDF5_INCLUDE_DIRS})
target_compile_features(gn_linearized_residual_test PRIVATE cxx_std_17)
foreach(np 1 2)
    add_test(NAME gn_linearized_residual_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:gn_linearized_residual_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# cc_pair adjoint sources: g_A / g_B against the defining integrals.
add_executable(cc_adjoint_source_test cc_adjoint_source_test.cpp)
target_link_libraries(cc_adjoint_source_test PRIVATE sem)
target_include_directories(cc_adjoint_source_test PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR} ${HDF5_INCLUDE_DIRS})
target_compile_features(cc_adjoint_source_test PRIVATE cxx_std_17)
foreach(np 1 2)
    add_test(NAME cc_adjoint_source_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:cc_adjoint_source_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# cc_pair misfit: degenerate check plus a closed-form residual comparison.
add_executable(cc_misfit_test cc_misfit_test.cpp)
target_link_libraries(cc_misfit_test PRIVATE sem)
target_include_directories(cc_misfit_test PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR} ${HDF5_INCLUDE_DIRS})
target_compile_features(cc_misfit_test PRIVATE cxx_std_17)
foreach(np 1 2)
    add_test(NAME cc_misfit_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:cc_misfit_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# AllgatherTraces needs a real ParMesh + point locator, so this one links the
# full `sem` chain rather than sem_srcrecv alone.
add_executable(trace_bundle_mpi_test trace_bundle_mpi_test.cpp)
target_link_libraries(trace_bundle_mpi_test PRIVATE sem)
target_include_directories(trace_bundle_mpi_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(trace_bundle_mpi_test PRIVATE cxx_std_17)
foreach(np 1 2 4)
    add_test(NAME trace_bundle_mpi_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:trace_bundle_mpi_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# The fluid-solid interface path on meshes built in C++. Everything under
# test/coupling/ that drives Gamma_fs directly needs the gmsh python module and
# skips without it, so this is the only coverage of Setup() that runs here.
# Registered at np=2 and 4 as well because the partitioning is chosen to put
# every interface face across a rank boundary.
add_executable(coupled_multi_attribute_test coupled_multi_attribute_test.cpp)
target_include_directories(coupled_multi_attribute_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(coupled_multi_attribute_test PRIVATE sem)
target_compile_features(coupled_multi_attribute_test PRIVATE cxx_std_17)
foreach(np 1 2 4)
    add_test(NAME coupled_multi_attribute_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:coupled_multi_attribute_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# A fluid layer has two boundaries, and they face opposite ways. Registered at
# several rank counts because the normal is computed per quadrature point on
# whichever rank owns the face.
add_executable(coupled_two_interfaces_test coupled_two_interfaces_test.cpp)
target_include_directories(coupled_two_interfaces_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(coupled_two_interfaces_test PRIVATE sem)
target_compile_features(coupled_two_interfaces_test PRIVATE cxx_std_17)
foreach(np 1 2)
    add_test(NAME coupled_two_interfaces_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:coupled_two_interfaces_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

foreach(np 1 2 4)
    add_test(NAME ocean_load_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:ocean_load_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# PercentileOfAbs is a collective; checked on several rank counts.
add_executable(field_percentile_test field_percentile_test.cpp)
target_link_libraries(field_percentile_test PRIVATE sem)
target_include_directories(field_percentile_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_features(field_percentile_test PRIVATE cxx_std_17)
foreach(np 1 3 4)
    add_test(NAME field_percentile_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:field_percentile_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

foreach(np 1 2 4)
    add_test(NAME hdf5_reader_mpi_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:hdf5_reader_mpi_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# The tests that read SEMSWS_TEST_DEVICE and run a forall are compiled as
# CUDA, like the tools
# in src/CMakeLists.txt, and for the same reason.
#
# mfem::forall runs its body on the device only in a translation unit the
# device compiler produced. In one the host compiler produced it falls back to
# a host loop, silently -- and then Vector::Read, which returns a device
# pointer for a vector that takes part in device memory, hands that loop
# addresses the host may not touch. A test segfaulted there: not in
# the kernel, in the host loop standing in for it. Either half alone is
# consistent; it is the pair that is not, and the pair is what a test of a
# device kernel has to have.
if(SEM_USE_CUDA)
    set_source_files_properties(
        attenuation_state_swap_test.cpp
        PROPERTIES LANGUAGE CUDA)
endif()

# The tests are installed as well as built. Some of them read
# SEMSWS_TEST_DEVICE and run the same assertions on a device (see
# attenuation_state_swap_test), and the machine with the
# device is not the machine that built: on the Earth Simulator the GPU nodes
# are a separate queue, and Spack's build tree lives in a node-local /tmp that
# is gone by the time the job starts. ctest needs a build tree; an installed
# binary needs nothing, so the device runs go through these.
get_property(_sem_unit_test_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
install(TARGETS ${_sem_unit_test_targets}
        RUNTIME DESTINATION libexec/semsws/test)

# div_curl_test — the node-averaged divergence and curl a P/S split is drawn
# from: continuous across element faces, accurate there, and separating.
add_executable(div_curl_test div_curl_test.cpp)
target_include_directories(div_curl_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(div_curl_test PRIVATE sem)
target_compile_features(div_curl_test PRIVATE cxx_std_17)
add_sem_test(div_curl_test)

# aniso_parameterization_test — the maps from thomsen / azimuthal parameters
# to the Voigt moduli (Montagner & Nataf's forms, SPECFEM's frame) and their
# hand-written Jacobians against central differences.
add_executable(aniso_parameterization_test aniso_parameterization_test.cpp)
target_include_directories(aniso_parameterization_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(aniso_parameterization_test PRIVATE sem)
target_compile_features(aniso_parameterization_test PRIVATE cxx_std_17)
add_sem_test(aniso_parameterization_test)

# aniso_local_frame_test — an anisotropic solid on a globe: parameters in each
# point's (east, north, up), moduli turned into xyz, and the Jacobian with it.
add_executable(aniso_local_frame_test aniso_local_frame_test.cpp)
target_include_directories(aniso_local_frame_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(aniso_local_frame_test PRIVATE sem)
target_compile_features(aniso_local_frame_test PRIVATE cxx_std_17)
add_sem_test(aniso_local_frame_test)

# kelvin_form_test — the anisotropic solid's nearest isotropic medium and its
# phase-velocity bounds, against velocities sampled over directions.
add_executable(kelvin_form_test kelvin_form_test.cpp)
target_include_directories(kelvin_form_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(kelvin_form_test PRIVATE sem)
target_compile_features(kelvin_form_test PRIVATE cxx_std_17)
add_sem_test(kelvin_form_test)

# isotropic_chain_rule_test — the isotropic media's ChainToParameters against
# central differences, and its pseudo-Hessian form.
add_executable(isotropic_chain_rule_test isotropic_chain_rule_test.cpp)
target_include_directories(isotropic_chain_rule_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(isotropic_chain_rule_test PRIVATE sem)
target_compile_features(isotropic_chain_rule_test PRIVATE cxx_std_17)
add_sem_test(isotropic_chain_rule_test)

# flush_to_zero_test — every simulation facade, the coupled one included,
# leaves FTZ/DAZ set; a subnormal field slowed a coupled run sevenfold.
add_executable(flush_to_zero_test flush_to_zero_test.cpp)
target_include_directories(flush_to_zero_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(flush_to_zero_test PRIVATE sem)
target_compile_features(flush_to_zero_test PRIVATE cxx_std_17)
add_sem_test(flush_to_zero_test)

# scales_test — the units of simulation.scaling: auto are powers of two taken
# from the mesh, the materials and the sources.
add_executable(scales_test scales_test.cpp)
target_include_directories(scales_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(scales_test PRIVATE sem)
target_compile_features(scales_test PRIVATE cxx_std_17)
add_sem_test(scales_test)

# operator_scaling_test — an operator built with mass and stiffness units
# gives the SI acceleration times T^2, bit for bit, ocean load included.
add_executable(operator_scaling_test operator_scaling_test.cpp)
target_include_directories(operator_scaling_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(operator_scaling_test PRIVATE sem)
target_compile_features(operator_scaling_test PRIVATE cxx_std_17)
add_sem_test(operator_scaling_test)

# surface_projector_globe_test — every station on a surface at Earth radius is
# placed, seams included; single precision once refused one on the 25 s mesh.
add_executable(surface_projector_globe_test surface_projector_globe_test.cpp)
target_include_directories(surface_projector_globe_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(surface_projector_globe_test PRIVATE sem)
target_compile_features(surface_projector_globe_test PRIVATE cxx_std_17)
add_sem_test(surface_projector_globe_test)

# receiver_record_mpi_test — Record stores exactly the per-receiver
# interpolation at the step it is given: from a non-zero step, with a flush in
# the middle, out of order, with a buffer that holds every step and one that
# wraps. On the host, and on mfem's debug device, which takes the device path.
add_executable(receiver_record_mpi_test receiver_record_mpi_test.cpp)
target_include_directories(receiver_record_mpi_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(receiver_record_mpi_test PRIVATE sem)
target_compile_features(receiver_record_mpi_test PRIVATE cxx_std_17)
foreach(dev cpu debug)
    foreach(np 1 2)
        add_test(NAME receiver_record_mpi_test_${dev}_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE}
                         ${MPIEXEC_NUMPROC_FLAG} ${np}
                         ${MPIEXEC_PREFLAGS}
                         $<TARGET_FILE:receiver_record_mpi_test>
                         ${MPIEXEC_POSTFLAGS})
        set_tests_properties(receiver_record_mpi_test_${dev}_np${np}
                             PROPERTIES ENVIRONMENT "SEMSWS_TEST_DEVICE=${dev}")
    endforeach()
endforeach()

# das_record_mpi_test -- a DAS channel records its operator applied to the
# field, sum_m w_m . u(x_m): long oblique gauges through large elements and
# across ranks, curved elements, a strain contrast at a face, the velocity for
# the rate, a gauge leaving the mesh, and the gauge read back from HDF5.
add_executable(das_record_mpi_test das_record_mpi_test.cpp)
target_include_directories(das_record_mpi_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(das_record_mpi_test PRIVATE sem)
target_compile_features(das_record_mpi_test PRIVATE cxx_std_17)
foreach(dev cpu debug)
    foreach(np 1 2 4)
        add_test(NAME das_record_mpi_test_${dev}_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE}
                         ${MPIEXEC_NUMPROC_FLAG} ${np}
                         ${MPIEXEC_PREFLAGS}
                         $<TARGET_FILE:das_record_mpi_test>
                         ${MPIEXEC_POSTFLAGS})
        set_tests_properties(das_record_mpi_test_${dev}_np${np}
                             PROPERTIES ENVIRONMENT "SEMSWS_TEST_DEVICE=${dev}")
    endforeach()
endforeach()

# source_inject_mpi_test — PointSourceCollection::Assemble adds exactly the
# per-source, per-component injection terms: several sources in one element,
# STFs of different lengths and with zeros, the active-source filter, and the
# pack following SetSTF and ScaleAmplitude made after an Assemble. On the host,
# and on mfem's debug device, which takes the device path.
add_executable(source_inject_mpi_test source_inject_mpi_test.cpp)
target_include_directories(source_inject_mpi_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(source_inject_mpi_test PRIVATE sem)
target_compile_features(source_inject_mpi_test PRIVATE cxx_std_17)
foreach(dev cpu debug)
    foreach(np 1 2)
        add_test(NAME source_inject_mpi_test_${dev}_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE}
                         ${MPIEXEC_NUMPROC_FLAG} ${np}
                         ${MPIEXEC_PREFLAGS}
                         $<TARGET_FILE:source_inject_mpi_test>
                         ${MPIEXEC_POSTFLAGS})
        set_tests_properties(source_inject_mpi_test_${dev}_np${np}
                             PROPERTIES ENVIRONMENT "SEMSWS_TEST_DEVICE=${dev}")
    endforeach()
endforeach()

# source_mass_scaled_mpi_test — PointSourceCollection::InternalAcceleration
# subtracts M^-1 F at the acoustic sources' dofs and their copies across a
# partition seam, as the assembly's P^T and P sum them, and leaves every other
# entry bit for bit. Up to four ranks, so that sources sit on seams.
add_executable(source_mass_scaled_mpi_test source_mass_scaled_mpi_test.cpp)
target_include_directories(source_mass_scaled_mpi_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(source_mass_scaled_mpi_test PRIVATE sem)
target_compile_features(source_mass_scaled_mpi_test PRIVATE cxx_std_17)
foreach(dev cpu debug)
    foreach(np 1 2 3 4)
        add_test(NAME source_mass_scaled_mpi_test_${dev}_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE}
                         ${MPIEXEC_NUMPROC_FLAG} ${np}
                         ${MPIEXEC_PREFLAGS}
                         $<TARGET_FILE:source_mass_scaled_mpi_test>
                         ${MPIEXEC_POSTFLAGS})
        set_tests_properties(source_mass_scaled_mpi_test_${dev}_np${np}
                             PROPERTIES ENVIRONMENT "SEMSWS_TEST_DEVICE=${dev}")
    endforeach()
endforeach()

# adjoint_transpose_mpi_test — the adjoint sources inject the transpose of what
# the receivers record: stations inside elements, on faces, edges and corners,
# on curved elements, and outside the mesh by less than the receivers' pull.
add_executable(adjoint_transpose_mpi_test adjoint_transpose_mpi_test.cpp)
target_include_directories(adjoint_transpose_mpi_test PRIVATE
                           ${CMAKE_CURRENT_SOURCE_DIR} ${HDF5_INCLUDE_DIRS})
target_link_libraries(adjoint_transpose_mpi_test PRIVATE sem)
target_compile_features(adjoint_transpose_mpi_test PRIVATE cxx_std_17)
foreach(dev cpu debug)
    foreach(np 1 2 4)
        add_test(NAME adjoint_transpose_mpi_test_${dev}_np${np}
                 COMMAND ${MPIEXEC_EXECUTABLE}
                         ${MPIEXEC_NUMPROC_FLAG} ${np}
                         ${MPIEXEC_PREFLAGS}
                         $<TARGET_FILE:adjoint_transpose_mpi_test>
                         ${MPIEXEC_POSTFLAGS})
        set_tests_properties(adjoint_transpose_mpi_test_${dev}_np${np}
                             PROPERTIES ENVIRONMENT "SEMSWS_TEST_DEVICE=${dev}")
    endforeach()
endforeach()

# receiver_zne_hdf5_test — frame: zne reaches HDF5: the traces are the recorded
# vectors on each station's up/north/east, equal to the ASCII ones, with @frame
# saying so. Over 1, 2 and 4 ranks so the gather to the HDF5 writer is in it.
add_executable(receiver_zne_hdf5_test receiver_zne_hdf5_test.cpp)
target_include_directories(receiver_zne_hdf5_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(receiver_zne_hdf5_test PRIVATE sem)
target_compile_features(receiver_zne_hdf5_test PRIVATE cxx_std_17)
foreach(np 1 2 4)
    add_test(NAME receiver_zne_hdf5_test_np${np}
             COMMAND ${MPIEXEC_EXECUTABLE}
                     ${MPIEXEC_NUMPROC_FLAG} ${np}
                     ${MPIEXEC_PREFLAGS}
                     $<TARGET_FILE:receiver_zne_hdf5_test>
                     ${MPIEXEC_POSTFLAGS})
endforeach()

# checkpoint_sweep_test — the adjoint's checkpoint sweep against the optimum
# of a dynamic program, and with tens of thousands of slots.
add_executable(checkpoint_sweep_test checkpoint_sweep_test.cpp)
target_link_libraries(checkpoint_sweep_test PRIVATE sem_checkpoint)
target_compile_features(checkpoint_sweep_test PRIVATE cxx_std_17)
add_sem_test(checkpoint_sweep_test)

# profiler_regions_test — two PROFILE_REGIONs in one scope with profiling on.
add_executable(profiler_regions_test profiler_regions_test.cpp)
target_link_libraries(profiler_regions_test PRIVATE sem)
target_compile_features(profiler_regions_test PRIVATE cxx_std_17)
add_sem_test(profiler_regions_test)

# anisotropic_parameter_names_match_driver — the forward driver keeps its own
# copy of AnisotropicParameterNames (core/preflight.py), the fields an
# anisotropic model is exported in; the solver prints its lists and the script
# compares them with the driver's. Header-only: nothing to link.
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_executable(anisotropic_parameter_names_dump anisotropic_parameter_names_dump.cpp)
    target_include_directories(anisotropic_parameter_names_dump
                               PRIVATE ${PROJECT_SOURCE_DIR}/include)
    target_compile_features(anisotropic_parameter_names_dump PRIVATE cxx_std_17)
    add_test(NAME anisotropic_parameter_names_match_driver
             COMMAND ${Python3_EXECUTABLE}
                     ${CMAKE_CURRENT_SOURCE_DIR}/anisotropic_parameter_names_match_driver.py
                     $<TARGET_FILE:anisotropic_parameter_names_dump> ${PROJECT_SOURCE_DIR})
endif()
