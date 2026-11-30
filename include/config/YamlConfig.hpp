// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file YamlConfig.hpp
 * @brief YAML configuration file parser for SEMSWS
 *
 * Provides parsing of YAML configuration files; every key is described in
 * the config reference of manual/semsws_manual_{EN,JA}.pdf.
 *
 * What a config may say -- keys, types, allowed values, defaults -- is
 * ConfigSchema(); this class reads a config that has passed it. A getter of one
 * value is one line here, its default the schema's.
 */

#ifndef SEM_YAML_CONFIG_HPP
#define SEM_YAML_CONFIG_HPP

#include "geo/GeoConstants.hpp"
#include "geo/GeoTransform.hpp"

#include <memory>
#include <optional>
#include <set>
#include <mfem.hpp>
#include <string>
#include <vector>
#include "common/Types.hpp"
#include "config/ConfigTypes.hpp"
#include "common/BoundaryUtils.hpp"
#include "geo/MeshProvenance.hpp"
#include <yaml-cpp/yaml.h>

namespace SEM {

struct HDF5SourceCatalog;

using mfem::real_t;

// =============================================================================
// Configuration Structures
// =============================================================================

/**
 * @brief Absorbing boundary condition configuration
 */
struct ABCConfig {
    std::vector<std::string> sides;      // ["left", "right", "bottom", ...]; empty = disabled
    real_t thickness;                    // Sponge layer thickness (m)
    real_t alpha;                        // Damping coefficient

    /// Measure sponge distances in chunk coordinates rather than against the
    /// mesh's bounding box. Required on a spherical chunk, where the lateral
    /// faces are planes through the origin and the inner boundary is a sphere,
    /// so no box face describes any of them. YAML: `geometry: spherical`.
    bool spherical_chunk;

    /// Let a source or receiver sit where the sponge damps. Off by default:
    /// a station there records a field the taper has reduced, and a source
    /// there radiates into it, neither of which is the medium being modelled.
    /// YAML: `allow_points_inside: true`.
    bool allow_points_inside;

    ABCConfig() : thickness(0.0), alpha(0.0), spherical_chunk(false),
                  allow_points_inside(false) {}
};

/**
 * @brief The water column carried on the free surface (YAML `boundary.ocean_load`).
 *
 * Not a mesh region: the water is a weight on the surface, added to the
 * diagonal mass. See operator/OceanLoad.hpp for why, and for what the
 * approximation gives up.
 */
struct OceanLoadConfig {
    bool enabled = false;

    /// "mesh" | "grid" | "constant". Default takes the depth from the mesh's
    /// own bathymetry, which cannot disagree with the surface the waves
    /// reflect off.
    std::string source = "mesh";

    /// Bathymetry grid, for source = "grid".
    std::string grid_file;

    /// Uniform thickness [m], for source = "constant".
    real_t thickness = 3000.0;

    /// Water density [kg/m^3]; zero takes it from the 1D model, which is what
    /// lets a model other than PREM state its own.
    real_t density = 0.0;

    /// Water shallower than this is ignored [m].
    real_t min_depth = 50.0;

    /**
     * @brief Boundary attribute of the free surface; zero takes the mesh's.
     *
     * Not something a user can know or should have to: the mesher chose the
     * number, and a partitioned mesh has lost the named attribute sets that
     * would otherwise say which one it is. It is recorded in <mesh>.plan
     * instead. Stating it here overrides the record, which is for a mesh from
     * somewhere else.
     */
    int surface_attribute = 0;
};

/// A source as the config lists it or a bundle holds it. `location` and
/// `direction` have three entries whatever the dimension.
struct SourceDef : Placed {
    int id = 0;                          // Optional in YAML — auto-assigned i+1 if omitted
    std::string name;                    // Optional in YAML — diagnostic only ("source_<id>" default)
    std::string type = "force";          // "force" | "moment_tensor" | "pressure"
    std::vector<real_t> direction = {0.0, 1.0, 0.0};   // unit vector (for force)
    SourceConfig::WaveletConfig wavelet;
    real_t M[6] = {};                    // Mxx, Myy, Mzz, Mxy, Mxz, Myz (for moment_tensor)
};

/// A receiver as the config lists it or a bundle holds it; `location` has
/// three entries whatever the dimension.
using ReceiverDef = ReceiverConfig::SingleReceiver;

// =============================================================================
// YamlConfig Class
// =============================================================================

/**
 * @brief YAML configuration file parser
 *
 * Parses YAML configuration files (config reference: the manual). Provides
 * simple accessor methods for all configuration
 * parameters.
 *
 * Example usage:
 * @code
 *   SEM::YamlConfig config("simulation.yaml");
 *   if (!config.IsValid()) {
 *       std::cerr << config.GetValidationError() << std::endl;
 *       return 1;
 *   }
 *   std::string mat_type = config.GetMaterialType();
 *   int order = config.GetOrder();
 * @endcode
 */
class YamlConfig {
public:
    /**
     * @brief How much of a config file has to be there.
     *
     * A mesher and a solver read the same file format and need different
     * parts of it. `Mesh` stops after the two sections a mesh is built from,
     * so `sphere_mesh` takes a file holding only those -- and, since the keys are
     * the same ones, a full run config as well.
     *
     * There is no separate mesher format. A mesh config is a run config with
     * the sections a mesh does not need left out, which is what lets one file
     * still drive both when that is what a user wants.
     */
    enum class Scope {
        Run,    ///< everything: simulation, mesh, material, boundary, sources...
        Mesh    ///< simulation and mesh only
    };

    /**
     * @brief Construct from YAML file
     * @param filepath Path to YAML configuration file
     * @param scope    which sections must be present
     */
    explicit YamlConfig(const std::string& filepath, Scope scope = Scope::Run);

    /**
     * @brief Default constructor (creates invalid config)
     */
    YamlConfig();

    // =========================================================================
    // Validation
    // =========================================================================

    /** @brief Check if configuration is valid */
    bool IsValid() const { return valid_; }

    /** @brief Get validation error message */
    std::string GetValidationError() const { return error_msg_; }


    // =========================================================================
    // Simulation Section
    // =========================================================================

    /** @brief Get simulation name/identifier */
    std::string GetName() const { return Get<std::string>("name"); }

    /** @brief Get spatial dimension: 2 or 3 */
    int GetDimension() const { return Get<int>("simulation.dimension"); }

    /** @brief Get polynomial order */
    int GetOrder() const { return Get<int>("simulation.order"); }

    /**
     * @brief Get number of time steps.
     *
     * With an observation file (sources.file, format 4.x) the file sets the
     * window: it starts at the file's t0 and runs the steps of dt that fit in
     * its record, and simulation.steps / simulation.t0 are refused beside it.
     */
    int GetNumSteps() const;

    /** @brief Get time step (s) */
    real_t GetDt() const { return Get<real_t>("simulation.dt"); }

    /** @brief Get simulation start time t0 (s), default 0.0; see GetNumSteps */
    real_t GetT0() const;

    /** @brief Get CFL safety factor */
    real_t GetCflFactor() const { return Get<real_t>("simulation.cfl_factor"); }

    /** @brief Get output directory */
    std::string GetOutputDirectory() const { return Get<std::string>("simulation.directory"); }

    /** @brief Check if wavefield output is enabled */
    bool IsWavefieldOutputEnabled() const { return Get<bool>("vis.wavefield.enabled"); }

    /** @brief Get wavefield output interval (steps) */
    int GetWavefieldInterval() const { return Get<int>("vis.wavefield.interval"); }

    /**
     * @brief The `vis.wavefield` / `vis.material` block, or one side of it.
     *
     * A coupled run may state a block per domain (`vis.wavefield.fluid`,
     * `.solid`): every key set there overrides the top-level one, the rest are
     * inherited, so a run that only wants sparser solid snapshots writes just
     * `solid: {interval: 2000}`. `side` "" is the block itself.
     */
    WavefieldOutputConfig GetWavefieldOutputConfig(const std::string& side = "") const;
    MaterialOutputConfig GetMaterialOutputConfig(const std::string& side = "") const;

    /** @brief Strain DFT output (top-level `dft:`), see StrainDftConfig */
    StrainDftConfig GetStrainDftConfig() const;

    /** @brief Check if mesh saving is enabled (vis.mesh true / {enabled: true}) */
    bool GetMeshSave() const { return Get<bool>("vis.mesh.enabled"); }

    /** @brief Visualization output directory (vis.directory or
     *         <output.directory>/vis fallback). */
    std::string GetVisDirectory() const {
        return Has("vis.directory") ? Get<std::string>("vis.directory")
                                    : GetOutputDirectory() + "/vis";
    }

    /** @brief Get log output interval (steps) */
    int GetLogInterval() const { return Get<int>("simulation.log_interval"); }

    /** @brief Get summary file path (empty if not specified) */
    std::string GetSummaryFile() const { return Get<std::string>("simulation.summary_file"); }

    // =========================================================================
    // Mesh Section
    // =========================================================================

    /** @brief Get maximum frequency for mesh evaluation (mesh.max_freq, required) */
    real_t GetMaxFreq() const { return Get<real_t>("mesh.max_freq"); }

    /** @brief Get required PPW for mesh evaluation (mesh.ppw, required) */
    real_t GetPPW() const { return Get<real_t>("mesh.ppw"); }

    /** @brief Get mesh type: "external" | "internal" */
    std::string GetMeshType() const { return Get<std::string>("mesh.type"); }

    /** @brief Get external mesh file path */
    std::string GetMeshFile() const { return Get<std::string>("mesh.file"); }

    /**
     * @brief Get internal mesh origin
     * @param origin Array to fill [x, y] (2D) or [x, y, z] (3D)
     */
    void GetMeshOrigin(real_t* origin) const;

    /**
     * @brief Get internal mesh size
     * @param size Array to fill [lx, ly] (2D) or [lx, ly, lz] (3D)
     */
    void GetMeshSize(real_t* size) const;

    /**
     * @brief Get internal mesh element counts
     * @param nel Array to fill [nx, ny] (2D) or [nx, ny, nz] (3D)
     */
    void GetMeshElements(int* nel) const;

    /** @brief Get mesh partitioning method: "metis" | "cartesian" | "metis_coupled" */
    std::string GetMeshPartitionMethod() const {
        return Get<std::string>("mesh.partition_method");
    }

    /// The element attributes of material.fluid, for a coupled material.
    std::set<int> GetFluidAttributes() const;

    /** @brief Get partition grid for Cartesian partitioning */
    void GetPartitionGrid(int* nxyz) const;

    // -------------------------------------------------------------------------
    // Partitioned Mesh (pre-partitioned files for memory-efficient loading)
    // -------------------------------------------------------------------------

    /** @brief Check if using pre-partitioned mesh files (mesh.type == "prepart_mfem") */
    bool UsePartitionedMesh() const { return GetMeshType() == "prepart_mfem"; }

    /** @brief Get directory containing partition files */
    std::string GetPartitionDirectory() const {
        return Get<std::string>("mesh.prepart_mfem.directory");
    }

    /** @brief Get number of partitions (must equal nprocs at runtime) */
    int GetPartitionCount() const { return Get<int>("mesh.prepart_mfem.n_parts"); }

    // =========================================================================
    // Material Section
    // =========================================================================

    /** @brief Get material type: "isotropic" | "vti" | "tti" */
    std::string GetMaterialType() const { return Get<std::string>("material.type"); }

    /** @brief Get material format: "constant" | "grid" | "by_attribute" | "by_attribute_mixed" | "radial_1d" | "geographic_grid" | "adios2" */
    std::string GetMaterialFormat() const { return Get<std::string>("material.format"); }

    /**
     * @brief Whether this YAML has `material.type: coupled` (fluid-solid).
     *
     * When true, the flat material getters (GetMaterialFormat, vp/rho etc.)
     * must NOT be called; use GetCoupledMaterialConfig() instead.
     */
    bool IsCoupledMaterial() const {
        return Get<std::string>("material.type", "") == "coupled";
    }

    /**
     * @brief Parse the nested fluid/solid sub-materials under `material:`.
     *
     * Expected structure:
     *   material:
     *     type: coupled
     *     fluid:
     *       attribute: <int>
     *       type: isotropic_acoustic
     *       format: constant | grid | ...
     *       ...                 # same keys as a flat acoustic material block
     *     solid:
     *       attribute: <int>
     *       type: isotropic_elastic | anisotropic_elastic
     *       ...
     *
     * The interface boundary attribute is NOT read here; it is detected at
     * run time in FluidSolidInterface::Setup() via set-difference on the
     * submesh bdr_attributes.
     */
    CoupledMaterialConfig GetCoupledMaterialConfig() const;

    /**
     * @brief The flat `material:` block, parsed by the same reader as each
     * side of a coupled one, so that a key means the same thing in both.
     *
     * What the mesh's record adds -- the ellipticity, the layer of each
     * attribute -- is not applied here; LoadMaterialConfig does that.
     * Requires IsCoupledMaterial() == false.
     */
    MaterialConfig GetMaterialConfig() const;

    /// material.parameterization of an anisotropic solid (default "voigt").
    std::string GetAnisotropicParameterization() const {
        return Get<std::string>("material.parameterization");
    }

    /** @brief Check if attenuation is enabled */
    bool IsAttenuationEnabled() const { return Get<bool>("material.attenuation.enabled"); }


    /**
     * @brief Get path to by_attribute material file
     *
     * Used when material.format is "by_attribute".
     * @return File path to attribute material file
     */
    std::string GetMaterialByAttributeFile() const {
        return Get<std::string>("material.file", "");
    }

    // =========================================================================
    // Boundary Section
    // =========================================================================

    /** @brief Get absorbing boundary configuration */
    ABCConfig GetABCConfig() const;

    /// The ocean load, disabled if `boundary.ocean_load` is absent.
    OceanLoadConfig GetOceanLoadConfig() const;

    /**
     * @brief The spherical frame from `mesh:`, or null when there is none.
     *
     * Carries the 1D model and the spheroid, which is what anything measuring
     * a radius needs: sea level is the model's surface radius, and on a
     * spheroidal mesh that is a sphere only once the stretch is undone.
     */
    const Geo::GeoTransform* GeoTransformOrNull() const;

    /**
     * @brief A geographic point as a YAML entry of this run would be read:
     *        latitude and longitude, depth below `datum` (positive down; the
     *        free surface when the word is "surface"), placed afterwards by
     *        PlaceOnDatum along a radial ray with its height.
     *
     * For make_observation, so a point described in an observation file
     * lands where the same point written in the YAML would.
     */
    Placed GeographicPoint(double latitude, double longitude, double depth,
                           bool geocentric, const std::string& datum) const;

    /// `relative_to` / `depth_below` of @a section beside an observation file
    /// (whose positions are placed) are refused: they would apply to nothing.
    void RefuseDatumBesideObservationFile(const char* section, const std::string& file) const;

    /** @brief boundary.dirichlet: the sides (named, or integers) where a fluid's p = 0 */
    std::vector<std::string> GetDirichletAttributes() const;

    // =========================================================================
    // Sources Section
    // =========================================================================

    /** @brief Get HDF5 bundle path (empty when sources are inline) */
    std::string GetSourceFile() const { return Get<std::string>("sources.file", ""); }

    /** @brief HDF5 shot index (only meaningful when sources.file is set).
     *         Default 0. */
    int GetSourceShotId() const;
    /// `sources.phi_integrate`: 1 or 0 when given, -1 when left to the mode
    /// (see PhiIntegratesPressureSources).
    int GetSourcePhiIntegrate() const;

    /// Whether the STFs of acoustic pressure sources are phi-integrated
    /// (\int\int (-stf) dt dt): `sources.phi_integrate` when given, otherwise
    /// in the modes that run the adjoint, whose STF the FWI driver hands over
    /// as a plain pressure wavelet. One rule for a single-domain acoustic run
    /// and for the fluid of a coupled one.
    bool PhiIntegratesPressureSources() const;

    /** @brief Get all source definitions */
    const std::vector<SourceDef>& GetAllSources() const;

    // =========================================================================
    // Receivers Section
    // =========================================================================

    /** @brief Check if receivers section exists */
    bool HasReceivers() const { return Has("receivers"); }

    /** @brief Get all receiver definitions */
    const std::vector<ReceiverDef>& GetAllReceivers() const;

    /**
     * @brief `receivers.das`: the fibres, with every path vertex and channel
     *        position stated against the section's datum, and
     *        `receivers.depth_below` applied to them as to the stations.
     */
    std::vector<ReceiverConfig::DasFibreDef> GetDasFibres() const;

    /** @brief Get receiver output formats (one or more of: "hdf5", "ascii", "su") */
    std::vector<std::string> GetReceiverOutputFormats() const {
        return Get<std::vector<std::string>>("receivers.output.formats");
    }

    /**
     * @brief Whether traces are written as vertical/north/east.
     *
     * `receivers.output.frame: zne`, against the default `cartesian`. Only
     * meaningful for three-dimensional vector traces; a scalar has no
     * orientation and a two-dimensional run has no north.
     */
    bool GetReceiverOutputZNE() const {
        return Get<std::string>("receivers.output.frame") == "zne";
    }

    /**
     * @brief material.model for format='geographic_grid', as a path.
     *
     * The same key `radial_1d` reads a model's name from, and deliberately:
     * `model` names a format's data, and what that is depends on the format
     * -- a built-in name for `radial_1d`, a file for this one.
     *
     * Resolved against the directory of the config file itself, not the
     * working directory, so that a run YAML and the model beside it can be
     * launched from anywhere. That is what the mixed YAML has always done for
     * its entries and what `material.file` does not do for `format: grid` --
     * a divergence on purpose, since the alternative is the surprise that
     * `cd` changes which model a config means.
     *
     * Empty when `material.model` is absent, which Validate() has already
     * refused for this format; a caller reaching here on an invalid config
     * gets the empty string rather than a throw, as the other getters do.
     *
     * Three things are refused before this is ever called, and refused rather
     * than aborted so that a person hears all of them from a config they can
     * still see: `material.model` absent; the path it names not being there,
     * quoted as resolved so that a wrong relative path is a wrong path and not
     * a mystery; and the format asked for in two dimensions, where a latitude
     * means nothing. The same three apply under `material.fluid` and
     * `material.solid`, because a coupled whole Earth is the run this format
     * was written for and a format that works on one side of it and not the
     * other is worse than one that does not exist.
     *
     * What is *not* refused here is anything that needs the file opened --
     * whether it has the columns the band's physics wants, whether it reaches
     * as deep as the band does. Those name a band, this layer has none, and
     * Validate() reading 117 MB to answer them would be the wrong place twice
     * over. They are Geo::GeographicGrid::CheckBand's, at the builder.
     */
    std::string GetGeographicModelFile() const;


    /**
     * @brief The mesh path the build record sits beside, or empty.
     *
     * `<mesh>.plan` normally. A pre-partitioned mesh has no single file --
     * `partition_mesh` writes `<directory>/mesh.mesh.NNNNNN` and carries the
     * record to `<directory>/mesh.mesh.plan` -- so the stem is rebuilt here.
     * Without this the route to a large run, which is the one that partitions,
     * is the one that loses the record.
     */
    std::string MeshRecordPath() const;

    /// Whether `simulation.mode` runs the adjoint machinery: inversion,
    /// misfit_only, gn_hvp or linearized_residual. The one list the dispatch,
    /// the validation and the setup share.
    bool RunsAdjoint() const;

    /// The record at `<MeshRecordPath()>.plan`, or empty when there is none.
    /// Read on first use and kept: setup asks for it from several places.
    const std::optional<MeshProvenance>& MeshRecord() const;

    /// Whether `mesh.model` is stated. Absent means "whatever the mesh says".
    bool HasMeshModel() const { return Has("mesh.model"); }
    /// Whether `mesh.ellipticity` is stated.
    bool HasMeshEllipticity() const { return Has("mesh.ellipticity"); }
    /// Whether `material.ellipticity` is stated.
    bool HasRadialEllipticity() const { return Has("material.ellipticity"); }

    /**
     * @brief Refuse a stated ellipticity that disagrees with the mesh's.
     *
     * The mesh is the authority; a config may still say what it expects, and
     * saying something different is a mistake rather than a preference.
     *
     * @throws std::invalid_argument naming the key that disagrees
     */
    /// Refuse a stated ellipticity that disagrees with the mesh's own
    /// record. A no-op when there is no record: `MeshProvenance`'s default
    /// spheroid is not a fact about the mesh.
    void VerifyStatedEllipticity(const MeshProvenance& built) const;

    /**
     * @brief material.crust1 for format='radial_1d'; disabled when absent.
     *
     * Replaces everything above the Moho with CRUST1.0 and leaves the mantle
     * to the 1D model. The crust is where a 1D model is furthest from the
     * Earth -- 7 km thick under the oceans against 70 under Tibet -- and on
     * regional and global paths alike it is the largest single term in the
     * misfit against recorded waveforms.
     */
    Geo::Crust1Settings GetCrust1Config() const;

    /**
     * @brief The `mesh.cubed_sphere` block, defaults where it is silent.
     *
     * Only the geometry: the order, the model, the ellipticity, the frequency
     * and CRUST1.0 all live elsewhere in the same file and are read from there,
     * so nothing here can disagree with the run that uses the mesh.
     */
    CubedSphereConfig GetCubedSphereConfig() const;

    /// `mesh.model`; "prem" when the section is silent about it.
    std::string GetMeshModel() const { return Get<std::string>("mesh.model"); }

    /**
     * @brief `mesh.ellipticity`, which has no default and must be stated.
     *
     * Refuses (std::invalid_argument) when absent rather than guessing. A mesh
     * file does not record whether it was stretched onto the spheroid, so a
     * wrong guess here puts
     * every station up to 14 km from where it belongs and nothing complains.
     */
    bool GetMeshEllipticity() const;

    /** @brief Get receiver output filename */
    std::string GetReceiverOutputFilename() const {
        return Get<std::string>("receivers.output.filename");
    }

    // =========================================================================
    // Device Section (replaces Parallel Section)
    // =========================================================================

    /** @brief Get device type: "cpu" | "cuda" | "hip" */
    std::string GetDevice() const { return Get<std::string>("device.type"); }

    /** @brief Receiver record buffer steps (GPU only; 0 = flush at end). */
    int GetReceiverBufferSteps() const;

    // =========================================================================
    // Simulation Mode
    // =========================================================================

    /** @brief simulation.mode as written ("forward" when absent), for messages */
    std::string GetSimulationMode() const { return Get<std::string>("simulation.mode"); }

    /// simulation.mode, parsed once by Validate. Decide on this, not on the
    /// text: one parse, and a misspelt comparison cannot compile.
    SimulationMode Mode() const { return mode_; }

    /** @brief Get simulation.scaling: "auto" (default) | "off" */
    std::string GetScaling() const { return Get<std::string>("simulation.scaling"); }

    /** @brief Get simulation.time_scheme, one of TimeSchemeNames() (default its first) */
    std::string GetTimeScheme() const { return Get<std::string>("simulation.time_scheme"); }

    // =========================================================================
    // Inversion Parameters (simulation direct, used when mode == "inversion")
    // =========================================================================

    /** @brief Get misfit type: "l2_waveform" (default),
     *         "normalized_correlation", "cc_pair", "vanrossum" or "envelope". */
    std::string GetMisfitType() const { return Get<std::string>("inversion.misfit_type"); }

    /// `inversion.vanrossum_tau`: the exponential kernel's time constant of
    /// misfit_type vanrossum, in seconds (default 1.0), and
    /// `inversion.vanrossum_polarity_split` (default true): smooth the
    /// positive and negative parts separately. See srcrecv/VanRossumMisfit.hpp.
    real_t GetVanRossumTau() const { return Get<real_t>("inversion.vanrossum_tau"); }
    /// `inversion.envelope_normalize` (default false): misfit_type envelope
    /// on envelopes divided by their norms. See srcrecv/EnvelopeMisfit.hpp.
    bool GetEnvelopeNormalize() const { return Get<bool>("inversion.envelope_normalize"); }
    bool GetVanRossumPolaritySplit() const {
        return Get<bool>("inversion.vanrossum_polarity_split");
    }
    /// `inversion.vanrossum_normalization: self` -- the synthetic divided by
    /// its own norm (amplitude-blind); default `observed`.
    bool GetVanRossumSelfNormalized() const {
        return Get<std::string>("inversion.vanrossum_normalization") == "self";
    }
    /// `inversion.vanrossum_normalize_unit: window` -- normalise each window
    /// (run of positive weight) on its own; default `trace`.
    bool GetVanRossumPerWindow() const {
        return Get<std::string>("inversion.vanrossum_normalize_unit") == "window";
    }
    /// `inversion.vanrossum_amplitude_weight`, lambda of the ln(|s|/|d|)^2
    /// term of the self-normalised misfit; default 0.
    real_t GetVanRossumAmplitudeWeight() const {
        return Get<real_t>("inversion.vanrossum_amplitude_weight");
    }

    /// `inversion.cc_pair_normalize` (default false): each cc_pair pair's
    /// correlations divided by their own weighted norms, so J = 1/2 sum
    /// |C_syn/|C_syn| - C_obs/|C_obs||^2 compares shapes alone. See
    /// srcrecv/CCUnitCorrelation.hpp.
    bool GetCCPairNormalize() const { return Get<bool>("inversion.cc_pair_normalize"); }

    /// `inversion.energy_floor_rel`: traces whose weighted observed energy is
    /// below this share of the shot's largest are left out of
    /// normalized_correlation and vanrossum. Default 1e-4 for vanrossum
    /// (each component is divided by its own energy),
    /// 0 (off) otherwise; an explicit 0 turns it off. See
    /// AdjointSource::SetEnergyFloor.
    real_t GetEnergyFloorRel() const;

    /// `inversion.misfit_scale` (default 1): a constant J, every adjoint
    /// source and every Gauss-Newton product are multiplied by, so that a
    /// misfit with physical units gives kernels a float can hold. The driver
    /// sets it from the observed data. See AdjointSource::SetMisfitScale.
    double GetMisfitScale() const { return Get<double>("inversion.misfit_scale"); }

    /// `inversion.data_weighting`: `none` (default) or `observed_energy` --
    /// each data type (PS, DISP, VEL, ACC) divided by the energy of its own
    /// observed traces, eq. 13 of Cao et al. 2022 generalised to one weight
    /// per type. Of most use to a coupled inversion, which mixes pressure and
    /// particle motion.
    std::string GetDataWeighting() const {
        return Get<std::string>("inversion.data_weighting");
    }

    /// `inversion.pseudo_hessian`: `source` (default) -- the diagonal
    /// pseudo-Hessian from the forward field, the source side's illumination
    /// -- or `source_receiver`, that times the same quantity from the adjoint
    /// field, the receivers' illumination. The second also evens out the
    /// near-field of a receiver injected as a point force (an OBS geophone).
    /// Coupled inversion only so far. `none`: no pseudo-Hessian is kept or
    /// written -- its arrays are freed and the adjoint steps skip it -- for
    /// a run whose gradient is not preconditioned by it. A Gauss-Newton product
    /// has none (GnHvpProductOnly): its diagonal would be the background's,
    /// which the gradient's own run wrote.
    std::string GetPseudoHessian() const {
        return GnHvpProductOnly() ? "none" : Get<std::string>("inversion.pseudo_hessian");
    }
    /// simulation.mode: gn_hvp, and `inversion.gn_hvp_diagnostics` (default
    /// false) not asked for: the run writes the product H v and its misfit, and
    /// neither a pseudo-Hessian nor the background and Born traces.
    bool GnHvpProductOnly() const {
        return Mode() == SimulationMode::GnHvp
            && !Get<bool>("inversion.gn_hvp_diagnostics");
    }
    /// `born.dvp` / `dvs` / `drho`: the .bp perturbation fields of
    /// simulation.mode: born or gn_hvp; empty when absent.
    std::string GetBornPerturbation(const std::string& field) const {
        return Get<std::string>("born." + field, "");
    }
    /// `linearized.<key>` (background, perturbation, output) of
    /// simulation.mode: linearized_residual; empty when absent.
    std::string GetLinearizedPath(const std::string& key) const {
        return Get<std::string>("linearized." + key, "");
    }
    /// `born.method`: `exact` (the default; dvp/dvs/drho, BornSource) or
    /// `finite_difference` (J v = (u(m + epsilon v) - u(m)) / epsilon, with
    /// m + epsilon v given whole in `born.model` and epsilon in `born.epsilon`).
    std::string GetBornMethod() const { return Get<std::string>("born.method"); }
    real_t GetBornEpsilon() const { return Get<real_t>("born.epsilon"); }
    /// `born.model.<field>`: the perturbed model's .bp file; empty when absent.
    std::string GetBornModel(const std::string& field) const {
        return Get<std::string>("born.model." + field, "");
    }

    /**
     * @brief `receivers.relative_to`, as the section states it.
     *
     * Every other route reaches this through a `ReceiverDef`. An inversion has
     * no defs to reach it through -- its stations come from the observed
     * bundle, not from the config -- so the section's own answer is read
     * directly, and says what the positions in that bundle are measured from.
     *
     * Absent by default, which means they are coordinates.
     * With `depth_below` on a globe and no `relative_to`, the mesh's surface.
     */
    VerticalReference GetReceiverDatum() const;

    /**
     * @brief `receivers.depth_below`: every station of the run this far
     * [m, >= 0] below its datum, overriding the offset it states itself.
     *
     * Applied to the defs by GetAllReceivers and, in an inversion, to the
     * observed stations by their `PlaceOn`, so both are placed alike. Empty
     * when the key is absent.
     */
    std::optional<real_t> GetReceiverDepthBelow() const;

    /** @brief Whether to cosine-taper the ends of the adjoint source (default
     *         true). The taper keeps the injected STF from starting abruptly,
     *         but it is not reflected in J, so the computed gradient is the
     *         gradient of a slightly different functional. Turn it off when the
     *         data weights already vanish at the record ends, or for a
     *         finite-difference gradient check. */
    bool GetAdjointTaperEnabled() const { return Get<bool>("inversion.adjoint_taper.enabled"); }

    /** @brief Adjoint-source taper length as a fraction of the record, applied
     *         at each end (default 0.05). Must be in [0, 0.5). */
    real_t GetAdjointTaperFraction() const {
        return Get<real_t>("inversion.adjoint_taper.fraction");
    }

    /// `inversion.checkpoints.memory_mb`: the checkpoint budget per rank, which
    /// sets the count to what fits (up to one per step); 0 when absent.
    double GetCheckpointMemoryMB() const {
        return Get<double>("inversion.checkpoints.memory_mb");
    }
    /// `inversion.checkpoints.device: host`: the slots live in host memory
    /// (pinned on a GPU run) instead of with the run's fields; false for
    /// `auto` or when absent.
    bool GetCheckpointsOnHost() const {
        return Get<std::string>("inversion.checkpoints.device") == "host";
    }
    int GetNumCheckpoints() const { return Get<int>("inversion.checkpoints.n_checkpoints"); }

    /** @brief Get kernel output directory */
    std::string GetKernelOutputDir() const {
        return Has("inversion.kernel_directory") ? Get<std::string>("inversion.kernel_directory")
                                                 : GetOutputDirectory() + "/kernels";
    }

    /**
     * @brief Whether the sensitivity kernel should build the Q kernel.
     *
     * Reads `inversion.sensitivity_q_kernel`; true when absent.
     *
     * False leaves the Q kernels out, which is what a run that is not
     * inverting for Q wants: the Q kernel otherwise costs one least-squares
     * fit per quadrature point at setup (a Q field read from a grid gives the
     * fit cache a key per point) plus a term per adjoint step. The moduli
     * kernels do not change: their memory term is accumulated outside the
     * Q term, for every medium.
     */
    bool GetSensitivityQKernel() const { return Get<bool>("inversion.sensitivity_q_kernel"); }

private:
    /// The value at a dotted path, or its default; refused when it has none.
    YAML::Node Lookup(const std::string& path, const std::string* fallback = nullptr) const;
    template <typename T>
    T Get(const std::string& path) const { return Lookup(path).as<T>(); }
    /// With the default stated here, as YAML text: one that depends on others.
    template <typename T>
    T Get(const std::string& path, const std::string& fallback) const {
        return Lookup(path, &fallback).as<T>();
    }
    /// Whether the config itself states it.
    bool Has(const std::string& path) const;

    YAML::Node root_;                    // Root YAML node
    std::string filepath_;               // Path to config file
    /// Read once: the time loops ask for these every step, and a YAML lookup
    /// walks the node tree each time. -1 until first asked.
    mutable int receiver_buffer_steps_ = -1;
    mutable int source_shot_id_ = -1;
    /// MeshRecord(), once read; the outer optional says whether it has been.
    mutable std::optional<std::optional<MeshProvenance>> mesh_record_;
    bool valid_;                         // Validation status
    SimulationMode mode_ = SimulationMode::Forward;  // set by Validate
    std::string error_msg_;              // Error message if invalid

    // Cache for parsed sources/receivers (computed once)
    /// Built lazily from the `mesh:` section (falling back to the mesh's own
    /// recorded provenance); null when absent, which is what keeps every
    /// Cartesian config working untouched.
    mutable std::unique_ptr<Geo::GeoTransform> geo_transform_;
    mutable bool geo_transform_built_ = false;

    mutable std::vector<SourceDef> sources_cache_;
    mutable std::vector<ReceiverDef> receivers_cache_;
    /// The window an observation file sets: read once, empty without one.
    struct Window { bool read = false, from_file = false; real_t t0 = 0; int steps = 0; };
    mutable Window window_;
    const Window& ObservationWindow() const;
    mutable bool sources_parsed_;
    mutable bool receivers_parsed_;

    /** @brief Check root_ against ConfigSchema() */
    void Validate();

    /// What this file was required to hold. Sections outside the scope are
    /// neither required nor validated.
    Scope scope_ = Scope::Run;

    /** @brief Parse sources from YAML */
    void ParseSources() const;
    /// Warns on rank 0 when a bundle's STF does not cover the simulation's
    /// time window and is not zero at the end it is cut at.
    void WarnCutSTF(const std::string& path, const HDF5SourceCatalog& cat) const;

    /** @brief Parse receivers from YAML */
    void ParseReceivers() const;
};

}  // namespace SEM

#endif  // SEM_YAML_CONFIG_HPP
