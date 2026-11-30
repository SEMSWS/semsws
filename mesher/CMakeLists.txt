# SPDX-License-Identifier: GPL-3.0-or-later
# =============================================================================
# mesher -- the two mesh generators
#
#   box/     Cartesian, layered, with doubling and surface relief (box_mesh).
#            A separate target on top of MFEM sharing none of the sem_* libs.
#   sphere/  cubed-sphere chunks and whole Earths (sphere_mesh). Its library,
#            sem_sphere_mesher, is a solver layer and is defined in
#            src/CMakeLists.txt; its program is src/tools/sphere_mesh.cpp.
#
#   common/  what the two share (sem_mesher_common), on MFEM alone.
#
# The two coexist for now; one mesher covering both is the plan.
# =============================================================================
add_subdirectory(common)
add_subdirectory(box)
