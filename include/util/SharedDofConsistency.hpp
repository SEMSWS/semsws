// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SharedDofConsistency.hpp
 * @brief Refuse a parallel FE space whose ranks disagree about which DOF is
 *        which.
 *
 * A DOF on a partition seam is held by every rank that touches it, and the
 * group communicator pairs those copies by their position in the shared-entity
 * lists. If two ranks list the entities of one group in different orders, the
 * pairing is wrong: the space still has the right number of DOFs and every
 * operation on it runs, but values are exchanged between different points, and
 * the answer depends on how many ranks the run used.
 *
 * MFEM's ParSubMesh does exactly that when the parent ParMesh numbers its
 * communication groups differently on different ranks, which it does when the
 * parent comes from MeshPartitioner / MeshPart -- the route LoadParMesh takes.
 * The coupled fluid-solid solver is built on ParSubMesh (MFEM issue/PR #5639).
 *
 * The test: project each coordinate onto the space,
 * go to true DOFs and back. A consistent space returns the field unchanged, to
 * the last bit, because every copy of a DOF receives its owner's value and the
 * owner's value is the same point's coordinate. A mispaired DOF receives
 * another point's coordinate and differs by the distance between them.
 *
 * semsws works around the MFEM bug by renumbering partition groups in
 * PrintMeshPartWithSets. Once MFEM fixes #5639 that workaround can be removed;
 * this check should stay, since it costs one projection per axis and is what
 * catches the next way a parallel space comes out inconsistent.
 */

#ifndef SEM_UTIL_SHARED_DOF_CONSISTENCY_HPP
#define SEM_UTIL_SHARED_DOF_CONSISTENCY_HPP

#include <mfem.hpp>

#include <algorithm>
#include <cmath>
#include <string>

namespace SEM {

/// Abort, on every rank, if `fes`'s shared DOFs are paired inconsistently.
/// Collective over the space's communicator.
inline void VerifySharedDofConsistency(mfem::ParFiniteElementSpace& fes,
                                       const std::string& what) {
    mfem::ParMesh& pmesh = *fes.GetParMesh();
    const int sdim = pmesh.SpaceDimension();

    // Scalar space on the same mesh and collection: the vector space shares
    // its scalar numbering, and coordinates are scalar fields.
    mfem::ParFiniteElementSpace sfes(&pmesh, fes.FEColl());
    mfem::ParGridFunction x(&sfes), back(&sfes);
    mfem::Vector tdofs(sfes.GetTrueVSize());

    mfem::Vector bbmin, bbmax;
    pmesh.GetBoundingBox(bbmin, bbmax);
    double extent = 0.0;
    for (int d = 0; d < sdim; d++) {
        extent = std::max(extent, static_cast<double>(bbmax(d) - bbmin(d)));
    }

    double worst = 0.0;
    for (int d = 0; d < sdim; d++) {
        mfem::FunctionCoefficient coord(
            [d](const mfem::Vector& p) { return p(d); });
        x.ProjectCoefficient(coord);
        x.GetTrueDofs(tdofs);
        back.SetFromTrueDofs(tdofs);
        const mfem::real_t* a = x.HostRead();
        const mfem::real_t* b = back.HostRead();
        for (int i = 0; i < x.Size(); i++) {
            worst = std::max(worst, std::abs(static_cast<double>(a[i] - b[i])));
        }
    }

    double global_worst = 0.0;
    MPI_Allreduce(&worst, &global_worst, 1, MPI_DOUBLE, MPI_MAX,
                  pmesh.GetComm());
    double global_extent = 0.0;
    MPI_Allreduce(&extent, &global_extent, 1, MPI_DOUBLE, MPI_MAX,
                  pmesh.GetComm());

    // A projection reproduces a coordinate to rounding; a mispaired DOF is
    // off by an element's width or more.
    const double tol = 1e-6 * std::max(global_extent, 1.0);
    MFEM_VERIFY(global_worst <= tol,
        what << ": the ranks of this parallel mesh pair their shared DOFs "
        "inconsistently -- a coordinate taken to true DOFs and back moves by "
        << global_worst << " (domain extent " << global_extent << "), so "
        "values would be exchanged between different points and the result "
        "would depend on the number of ranks. This is MFEM's ParSubMesh "
        "ordering its shared entities by the parent's rank-local group "
        "numbers (mfem/mfem#5639). semsws renumbers the groups when it "
        "writes a partition, so a mesh partitioned by this version is fine: "
        "if the mesh came from a partition directory, re-run partition_mesh "
        "(and refine_mesh, if it was refined) to regenerate it.");
}

}  // namespace SEM

#endif  // SEM_UTIL_SHARED_DOF_CONSISTENCY_HPP
