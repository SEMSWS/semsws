// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file BoxConfig.hpp
 * @brief Read a box's description from YAML
 *
 * The description is `mesh.box` of the run's own config, next to the mesh type
 * and the file the mesh goes to, and it holds geometry only: the dimension is
 * simulation.dimension, which the solver reads too. A file of its own with a
 * top-level `box:` and its dimension inside is also read.
 */
#ifndef SEM_MESHER_BOX_CONFIG_HPP
#define SEM_MESHER_BOX_CONFIG_HPP

#include "mesher/box/BandedBox.hpp"

#include <yaml-cpp/yaml.h>

#include <string>
#include <vector>

namespace mesher::box {

/// Relief on one level of the box.
struct BoxSurface {
    std::string name = "surface";
    std::string at;              ///< `top`, or the band whose base it is
    std::string file;            ///< elevations, as offsets from the level
    real_t level = 0.0;          ///< where `at` is
    real_t taper_depth = 0.0;
    real_t taper_above = 0.0;
};

struct BoxConfig {
    /// A band that runs dry has all its columns wet here: which are land is in
    /// the relief at its base, which reading the description does not open.
    BoxSpec spec;
    /// Per band, the least water it keeps; 0 for one that does not run dry.
    std::vector<real_t> dry_min;
    std::vector<BoxSurface> surfaces;
    /// Geometry nodes the shortest surviving relief feature spans.
    real_t topography_nodes = 5.0;
    /// Where the mesh goes, mesh.file; empty for a description of its own.
    std::string mesh_file;
    std::vector<std::string> warnings;
};

/// Read and check a config. Returns what is wrong with it, naming the key, or
/// "" and the box in @a out.
std::string ReadBoxConfig(const YAML::Node& root, BoxConfig& out);

}  // namespace mesher::box

#endif  // SEM_MESHER_BOX_CONFIG_HPP
