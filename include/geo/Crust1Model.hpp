// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Crust1Model.hpp
 * @brief CRUST1.0 — a laterally varying crust, read from the published tables
 *
 * A 1D model gives the crust one profile for the whole Earth. The real crust
 * runs from about 7 km under the oceans to 70 under Tibet, and its velocities
 * vary as much laterally as they do with depth. On the paths a regional or
 * global run cares about, that difference is the largest single term in the
 * misfit between synthetic and recorded waveforms — larger than the mantle
 * structure most inversions go looking for.
 *
 * CRUST1.0 (Laske, Masters, Ma & Pasyanos 2013) publishes it as four plain
 * tables of 64800 lines, one per one-degree cell, latitude running north to
 * south and longitude west to east. Each line holds nine numbers:
 *
 *     0 water   1 ice   2,3,4 sediments   5,6,7 crust   8 mantle
 *
 * In `crust1.bnds` those are the *elevations* of the top of each layer in
 * kilometres, positive above sea level, with the ninth being the Moho. In
 * `crust1.vp`, `.vs` and `.rho` they are the properties of each layer, the
 * ninth being the mantle immediately below the Moho. A layer of zero thickness
 * is written as two equal boundaries, and its properties are then meaningless
 * -- often exactly zero -- so thickness has to be checked before a value is
 * read, not after.
 *
 * What this class does not do is decide how the crust maps onto a mesh. That
 * is the caller's problem, and there is more than one right answer; see
 * Crust1Coefficient.
 */

#ifndef SEM_GEO_CRUST1_MODEL_HPP
#define SEM_GEO_CRUST1_MODEL_HPP

#include "geo/GeoConstants.hpp"
#include <memory>
#include <string>

namespace SEM {
namespace Geo {

/// The nine entries of a CRUST1.0 line, in the order the files use.
enum Crust1Layer {
    kCrust1Water = 0,
    kCrust1Ice = 1,
    kCrust1UpperSediment = 2,
    kCrust1MiddleSediment = 3,
    kCrust1LowerSediment = 4,
    kCrust1UpperCrust = 5,
    kCrust1MiddleCrust = 6,
    kCrust1LowerCrust = 7,
    kCrust1Mantle = 8,
    kCrust1Entries = 9
};

/// One cell's worth of CRUST1.0, in SI units.
struct Crust1Cell {
    /// Elevation of the top of each layer [m], positive above sea level.
    /// Entry 8 is the Moho.
    double top[kCrust1Entries];
    double vp[kCrust1Entries];    ///< [m/s]
    double vs[kCrust1Entries];    ///< [m/s]
    double rho[kCrust1Entries];   ///< [kg/m^3]
};

/// Which properties a lookup found, and whether it found any.
struct Crust1Sample {
    double vp = 0.0;
    double vs = 0.0;
    double rho = 0.0;
    int layer = -1;      ///< the Crust1Layer it came from, or -1
    bool found = false;  ///< false above the surface or below the Moho
};

struct Crust1ModelOptions {
    /**
     * @brief Sediment thinner than this is given the basement's properties [m].
     *
     * CRUST1.0 describes unconsolidated marine sediment honestly, and it is
     * very slow: 60 m/s in shear, in a third of all cells, under layers a few
     * tens of metres thick. Honest and unusable -- an element kilometres
     * across cannot represent a 60 m veneer, so the only thing that reaches
     * the simulation is its velocity, and that sets the time step for every
     * element on Earth.
     *
     * Below the threshold the three sediment layers take the upper crust's
     * properties: the mesh cannot resolve the veneer, so it models the
     * basement it lies on rather than inventing a floor velocity that appears
     * in no table. Two kilometres is the same threshold SPECFEM settles on.
     *
     * Zero keeps CRUST1.0 exactly as published, which is right for reading the
     * model and wrong for running it.
     */
    double min_sediment_thickness = kDefaultCrust1MinSediment;
};

/**
 * @brief How a run lays CRUST1.0 over its mesh; an empty directory is off.
 *
 * The one copy of these settings: the flat `material.crust1` block, the same
 * block on a coupled side, a `mode: crust1` band of a mixed-attribute file and
 * the material builders all carry this struct. See material/Crust1Coefficient
 * for how the mesh's crust and CRUST1.0's are reconciled when their
 * thicknesses disagree, which is almost everywhere.
 */
struct Crust1Settings {
    /// Directory holding crust1.bnds, crust1.vp, crust1.vs and crust1.rho.
    std::string directory;

    /// Map the mesh's crust onto CRUST1.0's rather than reading depth
    /// directly. Turn it off only when the mesh's Moho was fitted to the same
    /// crustal model, where the two agree and the stretch is the identity.
    bool stretch = true;

    /// Radii [m] of the Moho and free surface the mesher used; zero takes
    /// them from the 1D model.
    double moho_radius = 0.0;
    double surface_radius = 0.0;

    /// Sediment thinner than this takes the basement's properties [m]; see
    /// Crust1ModelOptions::min_sediment_thickness.
    double min_sediment_thickness = kDefaultCrust1MinSediment;

    bool Enabled() const { return !directory.empty(); }
};

/**
 * @class Crust1Model
 * @brief The CRUST1.0 tables, with geographic lookup.
 *
 * Reading is eager: 64800 cells of 36 numbers, 18.7 MB in memory, parsed
 * from 14.8 MB of text. A run reads it once and shares it: the material's
 * GeographicModelCache reads it on one rank and every rank of a node looks it
 * up in one copy of the cells (the cells constructor). Lookups are const and
 * thread-safe.
 */
class Crust1Model {
public:
    /**
     * @brief Read the four tables from a directory.
     *
     * @param directory holding crust1.bnds, crust1.vp, crust1.vs, crust1.rho
     * @throws std::runtime_error if a file is missing, short, or malformed
     */
    explicit Crust1Model(const std::string& directory,
                         const Crust1ModelOptions& options =
                             Crust1ModelOptions());

    /**
     * @brief A model over cells another reader already made.
     *
     * What a rank builds over cells it did not read: `kNumLat * kNumLon` of
     * them, those of `Cells()` on the reading side, thinning included, so
     * every lookup answers bit for bit as the reader's own model does. The
     * cells are not copied; @a keep holds whatever owns them for as long as
     * the model lives.
     */
    Crust1Model(const Crust1Cell* cells, std::shared_ptr<const void> keep,
                std::string directory);

    /**
     * @brief The cell at a geographic point, bilinearly interpolated.
     *
     * Interpolating the boundaries and the properties separately, rather than
     * the finished profile, is what keeps a layer that thins to nothing from
     * pulling its neighbours' velocities across the cell with it: the boundary
     * closes smoothly and the layer simply stops being sampled.
     *
     * Longitude wraps; latitude is clamped at the poles, where the tables stop
     * half a degree short.
     */
    Crust1Cell CellAt(double lat_deg, double lon_deg) const;

    /// The one-degree lattice of cell centres, south to north then west to
    /// east: half a degree in from the edges.
    static constexpr int kNumLat = 180;
    static constexpr int kNumLon = 360;

    /// The four cells around a point, as indices into the lattice, and what
    /// each of them counts for: the interpolation of every table on the
    /// lattice. Longitude wraps; latitude is clamped at the poles.
    struct Corners {
        std::size_t cell[4];
        double weight[4];
    };
    static Corners CornersAt(double lat_deg, double lon_deg);

    /**
     * @brief Properties at a depth, expressed as an elevation above sea level.
     *
     * @param elevation  metres above sea level; negative below
     *
     * Returns `found = false` above the top of the solid column or below the
     * Moho — the caller decides what to do there, because only the caller
     * knows whether the point is ocean, air, or mantle.
     *
     * Water is never returned: the solver does not mesh it (see OceanLoad),
     * so a point inside the water column belongs to whatever is beneath it.
     * Ice is returned, being solid and up to four kilometres of it.
     */
    Crust1Sample At(double lat_deg, double lon_deg, double elevation) const;

    /// Elevation of the Moho [m], negative below sea level.
    double MohoElevation(double lat_deg, double lon_deg) const;

    /// Elevation of the top of the solid column [m]: ground, ice or seafloor.
    double SolidSurfaceElevation(double lat_deg, double lon_deg) const;

    const std::string& Directory() const { return directory_; }

    /// The `kNumLat * kNumLon` cells, south to north, then west to east: what
    /// a reader hands on.
    const Crust1Cell* Cells() const { return cells_; }

private:
    const Crust1Cell* cells_ = nullptr;   ///< south to north, then west to east
    std::shared_ptr<const void> keep_;    ///< what owns cells_
    std::string directory_;
};

}  // namespace Geo
}  // namespace SEM

#endif  // SEM_GEO_CRUST1_MODEL_HPP
