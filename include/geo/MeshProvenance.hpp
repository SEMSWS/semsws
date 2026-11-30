// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file MeshProvenance.hpp
 * @brief What a mesh was built from, written beside it and read back by the run
 *
 * A mesh file says where its nodes are and nothing about the decisions that put
 * them there. Two of those decisions have to be repeated in the solver's config
 * and cannot be recovered from the mesh:
 *
 *   - whether the mesh was stretched onto the spheroid. A station placed on the
 *     sphere when the mesh is a spheroid is out by up to 14 km, which is more
 *     than a crustal element is thick, so it lands in the wrong layer and
 *     nothing complains.
 *   - which 1D model the radii were cut against. `material.format: radial_1d`
 *     evaluates a model at the quadrature points, and if it is not the model the
 *     bands were cut from, the discontinuities fall inside elements.
 *
 * Both are silent when wrong. Neither is checkable today: the mesh plan records
 * what the mesh was built to *resolve* -- frequency, points per wavelength,
 * element counts -- and says nothing about how it was built.
 *
 * This is that second record. It is appended to the same plan file, so a mesh
 * still travels with exactly one companion, and it is read back at the start of
 * a run so a mismatch stops the job instead of biasing it.
 *
 * `recorded` separates "built without ellipticity" from "built before this
 * block existed". The reader must not guess: a plan with no record is not
 * evidence of a sphere.
 */

#ifndef SEM_GEO_MESH_PROVENANCE_HPP
#define SEM_GEO_MESH_PROVENANCE_HPP

#include <iosfwd>
#include <string>
#include <vector>

namespace SEM {

/**
 * @brief How a mesh was built, as opposed to what it was built to resolve.
 *
 * Every field is what the tool was asked for, not what it achieved: the
 * achieved side is the plan's own profile and the mesh's own report.
 */
struct MeshProvenance {
    /// False when the plan carried no record -- an older file, or none at all.
    /// Not a statement about the mesh; a statement about the evidence.
    bool recorded = false;

    /// The 1D model, as named on the command line: a built-in name such as
    /// `prem`, or the path to a layer file.
    std::string model;

    /// The mesh was stretched onto the spheroid.
    bool ellipticity = true;

    /// SEM order the resolution rule was applied at. Does not appear in the
    /// mesh; a run at a different order resolves something else than intended.
    int order = 4;

    /// Degree the element shape is written in. This one does appear in the
    /// mesh and can be read back off it, so the record is a convenience rather
    /// than the only source.
    int geometry_order = 2;

    /// `ball` or `chunk`.
    std::string domain;

    /// Elevation grid the surface was fitted to; empty when the surface is a
    /// sphere.
    std::string topography;

    /// CRUST1.0 directory the resolution was planned against; empty when the
    /// crust came from the 1D model.
    std::string crust1;

    /**
     * @brief Which of the model's layers each element attribute is, in order.
     *
     * Attribute `i + 1` is `layer_of_attribute[i]`, the layer's name in the
     * model's own table -- so a chunk 400 km deep records `built_layers
     * transition_400_220 lvz_220_80 lid_80_moho lower_crust upper_crust`.
     * The mesher's own table prints the same names and counts attributes from
     * one, which is the same statement read the way a config writer needs it.
     *
     * By name rather than by position, because the material may name a model
     * the mesh was not cut from. A position means a different layer in another
     * model's table, or none at all, and neither announces itself; a name that
     * the material's model does not have stops the run.
     *
     * A material that evaluates a 1D model has to know which of its layers a
     * point belongs to before it can pick a polynomial, and the answer is not
     * the radius: the mesh decides where the bands are, the model decides where
     * the layers are, and they agree only because the mesher cut them to. Nor
     * is it the attribute number: what attribute 1 lands on is whatever layer
     * the mesh's floor falls in, and that moves with the depth -- 150 km down
     * it is `lvz_220_80`, 600 km `transition_600_400`, 1200 km `lower_mantle`.
     *
     * Deriving it from a radius is what the mesher already did, once, with the
     * layering in front of it. Doing it again later from an element's centre is
     * a guess, and a guess that changes with the element -- so two elements of
     * one band can land on different layers, and in parallel two ranks can
     * disagree about the same band.
     *
     * Empty when the plan predates this, or when the mesh has no such mapping.
     */
    std::vector<std::string> layer_of_attribute;
};

/// Whether a mesh built for @a domain and a sponge written for @a spherical
/// describe the same shape.
///
/// `boundary.absorbing.geometry` decides which distance the Cerjan taper
/// measures, and the two readings are not approximations of each other: a
/// chunk's lateral faces are planes through the origin and its inner boundary
/// is a sphere, so bounding-box distances describe none of them. The key
/// defaults to cartesian and nothing compared it with the mesh, so a spherical
/// run that omitted it got a taper that is smooth, bounded, plausible, and
/// absorbing in the wrong place.
inline bool SpongeGeometryMatchesDomain(const std::string& domain,
                                        bool spherical) {
    const bool round = (domain == "ball" || domain == "chunk");
    return round == spherical;
}


/// Append the record to an open plan file.
void WriteMeshProvenance(std::ostream& out, const MeshProvenance& p);

/**
 * @brief Read the record back from a plan file.
 *
 * A file that exists but carries no record returns `recorded = false` with
 * every other field left at its default, which the caller must treat as
 * "unknown" rather than as the defaults themselves. A file that cannot be
 * opened throws.
 */
MeshProvenance ReadMeshProvenance(const std::string& path);

/**
 * @brief The plan file that belongs to a mesh file.
 *
 * `earth.mesh` -> `earth.mesh.plan`, which is where sphere_mesh writes it.
 */
std::string PlanPathForMesh(const std::string& mesh_path);

/**
 * @brief Carry the record onto a mesh derived from another one.
 *
 * Partitioning, refining and recombining all produce a mesh that was built
 * from the same model, at the same ellipticity, in the same shape, so the
 * record carries over (sphere_mesh, then partition_mesh, then the solver).
 *
 * Only the record moves. The rest of the plan says what the mesh was built to
 * *resolve* -- counts, the profile, the frequency it was sized for -- and a
 * tool that refines has changed the very counts that statement is about, so
 * copying it whole would carry a description that is no longer true.
 *
 * With no record to carry, a plan already beside @a to_mesh is removed: it
 * was left there by an earlier mesh, and the solver reads the plan beside the
 * mesh it is given as that mesh's.
 *
 * @param from_mesh      the mesh that was read; empty for one that has no
 *                       file (`mesh.type: internal`)
 * @param to_mesh        the mesh that was written; its plan path is derived
 * @param what_happened  one line, recorded so the chain can be read back
 * @return false when the source has no plan, or none with a record in it.
 *         Not an error: a mesh from Gmsh has neither. Something the caller
 *         should say rather than pass over in silence.
 */
bool CarryMeshProvenance(const std::string& from_mesh,
                         const std::string& to_mesh,
                         const std::string& what_happened);

/**
 * @brief Where a run's own settings disagree with the mesh it is about to use.
 *
 * Compares only what both sides state. `built_domain` and `built_topography`
 * have no counterpart in a run's config and are recorded for a reader, not for
 * this; `built_geometry_order` is in the mesh file itself and can be read back
 * from there rather than trusted here.
 *
 * Each entry is one line naming the field, what the mesh has and what the run
 * asked for, because "they disagree" is not a diagnosis -- the thing a user
 * needs is which of the two to change.
 *
 * @param built  read from the mesh's plan
 * @param wanted filled from the run's config; `recorded` is ignored
 * @return one line per disagreement, empty when the two can be used together
 */
/**
 * @brief Whether two directory strings name the same directory.
 *
 * The provenance check is right to be strict -- a mesh planned against one
 * CRUST1.0 and a run pointing at another really is a different mesh -- but
 * the recorded strings are how each run was *written*, not what they name.
 * `data/crust1.0` and the same directory written absolutely were judged
 * different meshes, and the run refused.
 *
 * Resolved through the filesystem, which normalises `.`, `..`, a trailing
 * slash and a relative prefix. When either side cannot be resolved -- a plan
 * carried to a machine where the directory does not exist -- there is nothing
 * to resolve against, and the literal comparison is all there is.
 */
bool SameDirectory(const std::string& a, const std::string& b);

std::vector<std::string> MeshProvenanceMismatch(const MeshProvenance& built,
                                                const MeshProvenance& wanted);

/**
 * @brief The one disagreement that is reported rather than refused.
 *
 * `MeshProvenanceMismatch` leaves the order out: a mesh run at another order
 * than it was planned for is the same mesh resolving a different frequency,
 * which a convergence study does on purpose.
 *
 * @return a line in the same form as the mismatches, or empty when they agree
 */
std::string MeshOrderMismatch(const MeshProvenance& built,
                              const MeshProvenance& wanted);

}  // namespace SEM

#endif  // SEM_GEO_MESH_PROVENANCE_HPP
