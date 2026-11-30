// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file BoxRules.hpp
 * @brief What a box's description may not say, whoever reads it
 *
 * `mesh.box` is read twice: by box_mesh, which builds the mesh, and by the
 * solver's config, which refuses a description the mesher would. The two share
 * no library -- the mesher meets the solver at a mesh file -- so what they have
 * in common is here, on the standard library alone: the names of the keys, and
 * the rules that are about several of them. Each key's own type and range is a
 * row of the solver's schema (src/config/ConfigSchema.cpp) and a read in
 * mesher/box/src/BoxConfig.cpp; test/unit/box_config_schema_test.cpp holds the
 * two to the same keys and the same verdicts.
 */
#ifndef SEM_MESHER_BOX_RULES_HPP
#define SEM_MESHER_BOX_RULES_HPP

#include <sstream>
#include <string>
#include <vector>

namespace mesher::box {

/// The keys of `mesh.box`, of an entry of its `bands`, of a band's `dry`, and
/// of an entry of its `surfaces`.
inline const std::vector<std::string>& BoxKeys() {
    static const std::vector<std::string> keys = {
        "origin", "size", "elements", "geometry_order", "topography_nodes", "bands", "surfaces"};
    return keys;
}
inline const std::vector<std::string>& BandKeys() {
    static const std::vector<std::string> keys = {
        "name", "thickness", "elements", "attribute", "fluid", "double_below", "dry"};
    return keys;
}
inline const std::vector<std::string>& DryKeys() {
    static const std::vector<std::string> keys = {"attribute", "min_thickness"};
    return keys;
}
inline const std::vector<std::string>& SurfaceKeys() {
    static const std::vector<std::string> keys = {
        "name", "at", "file", "taper_depth", "taper_above"};
    return keys;
}

/// One band, as far as the rules look at it.
struct BandShape {
    std::string name;
    double thickness = 0.0;
    int elements = 1;
    int attribute = 1;
    bool fluid = false;
    bool double_below = false;
    bool dry = false;
    int dry_attribute = 0;
};

/// A box, as far as the rules look at it.
struct BoxShape {
    int dim = 2;
    std::vector<int> elements;     ///< lateral, at the top
    std::vector<BandShape> bands;  ///< top-down
};

/// How many times coarser than the top each band is laterally, per direction.
inline std::vector<int> BandUnits(const std::vector<BandShape>& bands) {
    std::vector<int> unit(bands.size(), 1);
    for (std::size_t i = 1; i < bands.size(); ++i) {
        unit[i] = unit[i - 1] * (bands[i - 1].double_below ? 2 : 1);
    }
    return unit;
}

/// Element rows a doubling takes out of its band: the 3D block is the taller
/// shape because it refines both lateral directions at once.
constexpr int SlabRows(int dim) { return dim == 2 ? 2 : 4; }

/// What is wrong with the bands taken together, "" when nothing is.
inline std::string CheckBoxShape(const BoxShape& box) {
    std::ostringstream err;

    // Doubling. The transition consumes coarse cells in pairs -- one block
    // spans two of them and produces four fine cells -- so the fine-side count
    // has to be a multiple of four. Odd or merely-even counts have no
    // conforming filling at all, and a mesher that rounded them would be
    // silently building a different mesh than the one asked for.
    const std::vector<int> unit = BandUnits(box.bands);
    for (std::size_t i = 0; i < box.bands.size(); ++i) {
        if (!box.bands[i].double_below) { continue; }
        if (box.bands[i].elements < SlabRows(box.dim)) {
            err << "band " << i << " carries a doubling, which costs " << SlabRows(box.dim)
                << " element rows, but has " << box.bands[i].elements;
            return err.str();
        }
        // In 2D one block spans a *pair* of coarse cells and makes four fine
        // ones, so the fine side must be a multiple of four. Six is even and
        // still has no conforming filling.
        //
        // In 3D a block sits on a single coarse cell and makes a 2x2 patch, so
        // any coarse count tiles -- an odd patch closes, which was checked by
        // tiling one rather than assumed. semsws-GR does require an even count,
        // but that is a cubed-sphere constraint: at the twelve seams of the
        // cube the cut patterns have to agree, and a flat box has no seams.
        const int step = (box.dim == 2) ? 4 : 2;
        for (std::size_t d = 0; d < box.elements.size(); ++d) {
            const int n_top = box.elements[d];
            const int fine = n_top / unit[i];
            if (fine * unit[i] != n_top) {
                err << (d == 0 ? "nx = " : "ny = ") << n_top
                    << " is not divisible by the lateral coarsening " << unit[i]
                    << " that band " << i << " sits at";
                return err.str();
            }
            if (fine % step != 0) {
                err << "band " << i << " carries a doubling with " << fine
                    << " elements on its fine side in " << (d == 0 ? "x" : "y")
                    << "; the transition needs a multiple of " << step;
                return err.str();
            }
        }
    }

    // A band that runs dry. The rules are the ones that make "dry" mean a
    // coast: the sea is the top band, the land it gives way to is rock that is
    // already in the box, and a column is either one or the other.
    for (std::size_t i = 0; i < box.bands.size(); ++i) {
        const BandShape& b = box.bands[i];
        if (!b.dry) { continue; }
        if (box.dim != 2) {
            err << "band " << i << " runs dry, which is implemented in 2D only";
            return err.str();
        }
        if (i != 0 || !b.fluid) {
            err << "band " << i << " runs dry, but only the top band can, and only if it is a"
                   " fluid: a coast is where the sea meets the free surface";
            return err.str();
        }
        if (b.double_below) {
            err << "band " << i << " runs dry and carries a doubling; put the doubling in a"
                   " band below it";
            return err.str();
        }
        bool solid = false;
        for (const BandShape& other : box.bands) {
            solid = solid || (!other.fluid && other.attribute == b.dry_attribute);
        }
        if (!solid) {
            err << "band " << i << " runs dry into attribute " << b.dry_attribute
                << ", which is not the attribute of any solid band";
            return err.str();
        }
    }

    // Two bands may share an attribute -- a repeated lithology is one material
    // in two places -- but then they must agree on being fluid, or the coupled
    // split would put the same attribute on both sides.
    for (const BandShape& b : box.bands) {
        for (const BandShape& other : box.bands) {
            if (other.attribute == b.attribute && other.fluid != b.fluid) {
                err << "attribute " << b.attribute << " is used by both a fluid and a solid band";
                return err.str();
            }
        }
    }
    return {};
}

/// What is wrong with a surface's `at:`, "" when it is `top` or a band.
///
/// Those are the only levels a surface can sit at, because they are the only
/// ones with a sheet of nodes across them. A level given as a number would name
/// a height inside a band, where either nothing is there to move or what is
/// there is an element boundary and not an interface -- and the interfaces are
/// already fixed by the bands' thicknesses, so a number would be saying the
/// same thing twice and could disagree.
///
/// The base of a band and not its top, because the bands are listed downward
/// and every interface is the base of exactly one of them. Taking the top as
/// well would give the same interface two spellings -- `base of water` and
/// `top of crust` are one surface -- and a config with two names for one thing
/// is a config where the two can be given different relief.
inline std::string CheckSurfaceAt(const std::string& at, const std::vector<BandShape>& bands) {
    if (at == "top") { return {}; }
    std::string names;
    for (const BandShape& b : bands) {
        if (b.name == at) { return {}; }
        names += " " + b.name;
    }
    return "`at: " + at + "` names neither `top` nor any band; the bands are" + names;
}

/// What is wrong with a band's `dry:` -- `min_thickness` inside the band, and a
/// surface at its base for the coastline to be read from.
inline std::string CheckDry(const BandShape& band, double min_thickness,
                            const std::vector<std::string>& surfaces_at) {
    if (!(min_thickness > 0.0 && min_thickness < band.thickness)) {
        return "band `" + band.name + "`: dry.min_thickness must lie strictly between 0 and the"
               " band thickness";
    }
    for (const std::string& at : surfaces_at) {
        if (at == band.name) { return {}; }
    }
    return "band `" + band.name + "` runs dry, but nothing in `surfaces` has `at: " + band.name
         + "`; the coastline is read from the relief at the band's base";
}

}  // namespace mesher::box

#endif  // SEM_MESHER_BOX_RULES_HPP
