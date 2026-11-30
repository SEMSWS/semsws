// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ConfigLoaders.hpp
 * @brief Functions to load simulation components from YamlConfig
 *
 * This file provides loader functions that bridge YAML configuration
 * to SEM component objects (sources, receivers, materials, mesh).
 *
 * Supported file formats:
 * - Sources: Inline YAML or external YAML file (shot_list.yaml format)
 * - Receivers: Inline YAML, external text file, or receiver grid
 * - Material: Constant, HDF5, or ASCII formats
 * - Mesh: Internal Cartesian or external MFEM/Gmsh formats
 */

#ifndef SEM_CONFIG_LOADERS_HPP
#define SEM_CONFIG_LOADERS_HPP

#include "config/YamlConfig.hpp"
#include "config/ConfigTypes.hpp"

#include <memory>
#include <string>
#include "common/BoundaryUtils.hpp"
#include <mfem.hpp>

namespace SEM {

// =============================================================================
// Configuration Reading (Pure data extraction, no object creation)
// =============================================================================

/**
 * @brief Load material configuration from YAML
 *
 * Extracts material parameters from YAML config into a MaterialConfig struct.
 * Does NOT create material objects - use Material::FromConfig() for that.
 *
 * @param config YAML configuration
 * @return MaterialConfig with extracted values
 */
MaterialConfig LoadMaterialConfig(const YamlConfig& config);

/**
 * @brief Load fluid-solid coupled material configuration from YAML.
 *
 * Requires `material.type: coupled`. Extracts the nested `material.fluid.*`
 * and `material.solid.*` blocks into a CoupledMaterialConfig. The interface
 * boundary attribute is NOT read from YAML — it is auto-detected at run
 * time in FluidSolidInterface::Setup() via set-difference on ParSubMesh
 * bdr_attributes.
 *
 * @param config YAML configuration (must have IsCoupledMaterial()==true)
 * @return CoupledMaterialConfig with fluid+solid sub-configs and attributes
 */
CoupledMaterialConfig LoadCoupledMaterialConfig(const YamlConfig& config);

/**
 * @brief Load mixed attribute material entries from external YAML file
 *
 * Reads the external YAML file specified in by_attribute_file and populates
 * the attribute_entries vector in MaterialConfig. Used for format="by_attribute_mixed".
 *
 * @param yaml_path Path to the external YAML file (e.g., materials/mixed.yaml)
 * @param entries Output vector of AttributeMaterialEntry
 *
 * Expected YAML format:
 *   attributes:
 *     1:
 *       mode: constant
 *       vp: 3000.0
 *       vs: 1732.0
 *       rho: 2500.0
 *     2:
 *       mode: grid
 *       file: materials/hetero.txt  # Relative to this YAML file
 */
void LoadAttributeMixedFromYaml(
    const std::string& yaml_path,
    std::vector<AttributeMaterialEntry>& entries);

/**
 * @brief Load 2D source configuration from YAML
 *
 * Extracts source parameters from YAML config into a SourceConfig::Config2D struct.
 * Does NOT create source objects - use PointSourceCollection::FromConfig() for that.
 *
 * @param config YAML configuration
 * @return SourceConfig::Config2D with extracted values
 */
SourceConfig::Config2D LoadSourceConfig2D(const YamlConfig& config);

/**
 * @brief Load 3D source configuration from YAML
 *
 * Extracts source parameters from YAML config into a SourceConfig::Config3D struct.
 * Does NOT create source objects - use PointSourceCollection::FromConfig() for that.
 *
 * @param config YAML configuration
 * @return SourceConfig::Config3D with extracted values
 */
SourceConfig::Config3D LoadSourceConfig3D(const YamlConfig& config);


// =============================================================================
// Mesh Loading
// =============================================================================

/**
 * @brief Create mesh from YAML configuration
 * @param config YAML configuration
 * @return Pointer to serial mesh (caller owns memory)
 *
 * Supports:
 * - type: internal - Creates Cartesian mesh from origin/size/elements
 * - type: external - Loads from file (mfem, gmsh, vtk, exodus)
 */
mfem::Mesh* LoadMesh(const YamlConfig& config);

/**
 * @brief The Cartesian mesh `mesh.type: internal` describes
 *
 * `elements` quadrilaterals or hexahedra over `size`, shifted to start at
 * `origin`; only the first @a dim entries of each are read. LoadMesh builds
 * an internal mesh through this, and so does `partition_mesh --internal`, so
 * the mesh a run would build and the one it is handed pre-partitioned are the
 * same mesh.
 *
 * @return a serial mesh the caller owns
 */
mfem::Mesh* MakeInternalMesh(int dim, const mfem::real_t origin[3],
                             const mfem::real_t size[3], const int elements[3]);

/**
 * @brief Create parallel mesh from YAML configuration
 * @param config YAML configuration
 * @param comm MPI communicator
 * @return Pointer to parallel mesh (caller owns memory)
 *
 * Supports two modes:
 * - type: internal/external: Rank 0 loads mesh, partitions, and distributes via MPI
 * - type: prepart_mfem: Each rank loads its own partition file (most memory efficient)
 */
mfem::ParMesh* LoadParMesh(const YamlConfig& config, MPI_Comm comm);

/**
 * @brief Give a mesh the geometry the solver computes with: its own.
 *
 * A mesh that arrives curved was written at the degree its author chose -- a
 * regional box with relief needs 2, a straight-sided one needs 1 -- and
 * re-projecting it onto the simulation order helps nothing: below that order
 * it flattens the shape, and above it inflates the nodal space without adding
 * a single piece of information about it. Geometry order and field order
 * differ as a matter of course; that is what subparametric means.
 *
 * A mesh with no nodes of its own still needs some, since the geometric
 * factors are computed through them, and gets straight sides.
 *
 * The run, the coupled run's submeshes and every tool that reads a field
 * (LoadSemSpace) go through this, so `w detJ` and the positions of the GLL
 * points are the same numbers in all of them.
 */
void UseMeshGeometry(mfem::Mesh& mesh);

/**
 * @brief Load parallel mesh from pre-partitioned files
 * @param config YAML configuration with mesh.type="prepart_mfem"
 * @param comm MPI communicator
 * @return Pointer to parallel mesh (caller owns memory)
 *
 * Each MPI rank reads ONLY its own partition file. This is the most
 * memory-efficient loading method for large-scale simulations.
 *
 * Required config:
 *   mesh.type: prepart_mfem
 *   mesh.prepart_mfem.directory: path to partition files
 *   mesh.prepart_mfem.n_parts: number of partitions (must equal nprocs)
 *
 * File naming: {directory}/mesh.mesh.NNNNNN, six digits per rank, as
 * partition_mesh writes them
 */
mfem::ParMesh* LoadParMeshFromPartition(const YamlConfig& config, MPI_Comm comm);

/// The same, for a tool without a config: the @a nparts parts in
/// @a directory, which must be as many as the ranks of @a comm.
mfem::ParMesh* LoadParMeshFromPartition(const std::string& directory, int nparts,
                                        MPI_Comm comm);

/**
 * @brief The mesh, collection and space a field on this config lives on.
 *
 * Every CLI tool that reads a `.bp` field needs the same six lines before it
 * can do anything: the order and the dimension, the mesh, the geometry it is
 * measured with, the collection and the space.
 *
 * The geometry is the load-bearing part: it is the run's (UseMeshGeometry),
 * the mesh's own nodes, whatever the simulation order. The GLL points the
 * field's values belong to are those of the H1 space on that geometry, which
 * is where the run samples its material; a tool that measured on another
 * geometry would pair the same file with other weights without saying so.
 *
 * Validation stays with the caller. `precondition_gradient` wants a config
 * error to abort and the rest want it to return 1, and that is a decision
 * about the tool rather than about the space.
 */
struct SemSpace {
    std::unique_ptr<mfem::ParMesh>               mesh;
    std::unique_ptr<mfem::H1_FECollection>       fec;
    std::unique_ptr<mfem::ParFiniteElementSpace> fes;
    int order = 0;   ///< simulation.order
    int dim   = 0;   ///< simulation.dimension
};

/**
 * @brief Build the SemSpace for a validated config.
 * @param config  A config that has already passed IsValid().
 * @param comm    MPI communicator.
 * @param vdim    Components per node; 1 for the scalar fields the tools read.
 */
SemSpace LoadSemSpace(const YamlConfig& config, MPI_Comm comm, int vdim = 1);


// =============================================================================
// Utility Functions
// =============================================================================

// ParseBoundarySide is in common/BoundaryUtils.hpp

/**
 * @brief Resolve one boundary name: the mesh's own sets, then the six side
 *        names, then -- when allowed -- a bare attribute number.
 *
 * Shared with the boundary conditions: placing a station relative to a surface
 * has to name the same surfaces, in
 * the same words, and resolve them the same way.
 *
 * A name that resolves to nothing is refused (std::invalid_argument), naming
 * the sets the mesh does carry.
 *
 * @return how many attributes were appended to @a out
 */
int ResolveBoundaryName(const std::string& name, const mfem::Mesh& mesh,
                        int dim, bool allow_integer, mfem::Array<int>& out);

/**
 * @brief Get list of boundary attributes from ABC config
 * @param abc ABC configuration
 * @param dim Dimension
 * @return Array of boundary attributes
 */
mfem::Array<int> GetABCBoundaryAttributes(const ABCConfig& abc, int dim,
                                          const mfem::Mesh& mesh);

/**
 * @brief Refuse a sponge whose geometry disagrees with the mesh under it.
 *
 * `boundary.absorbing.geometry` decides which distance the Cerjan taper
 * measures, and the two are not approximations of each other: a chunk's
 * lateral faces are planes through the origin and its inner boundary is a
 * sphere, so bounding-box distances describe none of them. The key defaults to
 * cartesian, nothing compared it with the mesh, and a spherical run that omits
 * it gets a taper that is smooth, bounded and plausible and absorbs in the
 * wrong place -- part of the inner shell undamped, part of the interior damped.
 *
 * Only decidable when the mesh carries its plan; a mesh from elsewhere says
 * nothing about itself and is left alone.
 */
void VerifySpongeGeometry(const YamlConfig& config, const ABCConfig& abc);

/// One entry of boundary.dirichlet and the boundary attributes it stands for.
struct DirichletEntry {
    std::string name;
    mfem::Array<int> attrs;
};

/**
 * @brief boundary.dirichlet resolved against a mesh, entry by entry
 *
 * The sides where a fluid's pressure is zero, its free surface. It is a
 * condition on the fluid: an elastic run naming one is refused at validation,
 * and a coupled run applies it to the fluid's part of the sides alone.
 *
 * An entry is a set the mesh carries ("outer"), a side ("top") or a bare
 * attribute ("5"); an attribute the mesh does not carry is refused.
 */
std::vector<DirichletEntry> GetDirichletEntries(const YamlConfig& config, int dim,
                                                const mfem::Mesh& mesh);

/// The boundary attributes of all of them.
mfem::Array<int> GetDirichletBoundaryAttributes(const YamlConfig& config, int dim,
                                                const mfem::Mesh& mesh);

/**
 * @brief This rank's vdofs on the boundary faces of `attrs`, the copies of
 *        shared ones included
 *
 * A rank whose elements touch the boundary in an edge or a vertex only has
 * copies of its DOFs and no face of it, and need not own any of them: the
 * local list is empty or not on each rank apart, and what uses it must not
 * ask a rank's own DOFs whether there is a boundary. Collective.
 */
mfem::Array<int> GetBoundaryVDofs(mfem::ParFiniteElementSpace& fes,
                                  const mfem::Array<int>& attrs);

// =============================================================================
// Note: Material I/O functions are in material/isotropic/IsotropicIO.hpp
// =============================================================================

/**
 * @brief Refuse a datum on a position that cannot say what it is measured from.
 *
 * A config's vertical coordinate *is* the offset; a bundle's position is where
 * a run put the station. The two are the same kind of number, so a config
 * entry records its offset as it is read and a bundle records it when it is
 * written -- and a missing record then means exactly one thing. Three routes
 * reach this: `sources.file`, the receivers that come with it, and an
 * inversion's observed data.
 *
 * Lives here rather than beside `PlaceOnDatum` because `sem_config` is below
 * `sem_srcrecv` and both sides need it.
 *
 * @param has   whether the entry carries a recorded offset
 * @param key   the config key that asked for the datum, e.g. "receivers"
 * @param who   the thing being placed, e.g. "station 'R01'" or "source 3"
 */
void VerifyBundleStatesHeight(bool has, const char* key,
                              const std::string& who);

/**
 * @brief `receivers.depth_below` applied to one station's offset.
 *
 * The station sits `depth` below its datum whatever offset it stated: a
 * config's vertical coordinate, a geographic depth, a bundle's
 * `@height_above_boundary`, or none at all -- a bundle written without a datum
 * gets the offset it lacked, instead of being refused for lacking it. Every
 * route that places a station applies it, so a forward run and an inversion
 * of the same stations place them identically.
 *
 * Returns whether the station had stated an offset of its own that differs,
 * for the one warning that counts them.
 */
bool TakeDepthBelow(mfem::real_t depth, mfem::real_t& height, bool& has);

}  // namespace SEM

#endif  // SEM_CONFIG_LOADERS_HPP
