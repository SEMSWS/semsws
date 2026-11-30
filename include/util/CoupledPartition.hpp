// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CoupledPartition.hpp
 * @brief Partition a fluid-solid mesh with both phases balanced and the
 *        elements across the interface kept together
 *
 * MFEM's METIS partition balances elements, and a coupled step is two solves:
 * a rank with its share of elements but none of the water waits through the
 * fluid half of every step. It also cuts the interface wherever a cut is
 * cheap, and a face whose two elements are on different ranks is exchanged
 * every step through the slower of the interface's two routes.
 *
 * This is `mesh.partition_method: metis_coupled` and
 * `partition_mesh --method metis_coupled`.
 */

#ifndef SEM_UTIL_COUPLED_PARTITION_HPP
#define SEM_UTIL_COUPLED_PARTITION_HPP

#include <mfem.hpp>

#include <set>
#include <string>
#include <vector>

namespace SEM {

/// What a partition of a fluid-solid mesh costs. Any partition, whoever made it.
struct PartitionStats {
    int parts = 0;
    long long fluid = 0, solid = 0;      ///< elements of each phase
    int interface_faces = 0;             ///< faces between a fluid and a solid element
    int split_faces = 0;                 ///< those whose two elements are on two parts
    long long edge_cut = 0;              ///< interior faces whose elements are on two parts
    int max_fluid = 0, max_solid = 0;    ///< the busiest part, per phase
    int no_fluid = 0, no_solid = 0;      ///< parts with none of a phase
    int empty = 0;                       ///< parts with no element

    /// The busiest part over the average one, 1 being perfect.
    double FluidImbalance() const { return fluid ? double(max_fluid) * parts / fluid : 1.0; }
    double SolidImbalance() const { return solid ? double(max_solid) * parts / solid : 1.0; }
    std::string ToString() const;
};

/// Measure @a part, one part number per element of @a mesh.
PartitionStats MeasurePartition(const mfem::Mesh& mesh, const int* part, int nparts,
                                const std::set<int>& fluid_attributes);

struct CoupledPartition {
    /// One part number per element. Empty when no partition was made, and then
    /// `reason` says why and the caller takes MFEM's own.
    std::vector<int> part;
    std::string reason;

    PartitionStats stats;
    int largest_group = 0;   ///< most elements kept together as one
    int loose_faces = 0;     ///< interface faces the cap did not tie together
    int repaired = 0;        ///< groups moved to a part that lacked a phase

    /// What the person should hear, "" when nothing: that MFEM's METIS was used
    /// instead and why, a part without a phase, an interface face left split.
    std::string Warning() const;
};

/**
 * @brief Partition @a mesh into @a nparts for a coupled run.
 *
 * The graph is the mesh's: an element a vertex, an interior face an edge. The
 * two elements across an interface face become one vertex, so no cut can come
 * between them, and each vertex weighs its fluid elements and its solid ones
 * separately, so METIS balances the two phases and not their sum.
 *
 * Where the interface has steps an element has several interface faces and the
 * vertices chain together, along a whole slope in the worst case. A vertex is
 * indivisible and the balance cannot be finer than the largest one, so a group
 * stops growing at an eighth of a part's average of either phase (two elements
 * at least): a group then costs the balance no more than about the 5% METIS is
 * allowed and twice that. A face that would take it past the cap is left loose
 * -- METIS may cut there, at ten times the price of another face -- and the
 * ones it did cut are stats.split_faces.
 *
 * A part that METIS leaves without a phase is given a group from one that has
 * more than one. It stays without only when the mesh has fewer elements of
 * that phase than there are parts; the caller is told (stats.no_fluid /
 * no_solid), and METIS balances all elements then, there being no balance of a
 * phase to have. With nearly as many parts as elements no pair is kept.
 *
 * Serial and deterministic: every program that loads the mesh of one config
 * on as many ranks gets the same partition.
 *
 * @throws std::invalid_argument when this build has no METIS 5 to call
 */
CoupledPartition PartitionCoupled(const mfem::Mesh& mesh, int nparts,
                                  const std::set<int>& fluid_attributes);

}  // namespace SEM

#endif  // SEM_UTIL_COUPLED_PARTITION_HPP
