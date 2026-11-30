// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file InterfaceMarking.cpp
 * @brief Marking and naming band interfaces — see header for why.
 */

#include "mesher/sphere/InterfaceMarking.hpp"

#include "mesher/common/InterfaceMarking.hpp"

#include <vector>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

int MarkBandInterfaces(mfem::Mesh& mesh, const RadialLayering& layering) {
    // Bands ascend with radius and so do their attributes; the shared rule
    // reads them from the surface down.
    const std::vector<RadialBand>& bands = layering.Bands();
    std::vector<mesher::common::InterfaceLayer> top_down;
    top_down.reserve(bands.size());
    for (auto it = bands.rbegin(); it != bands.rend(); ++it) {
        top_down.push_back({it->attribute, it->name, it->is_fluid});
    }
    return mesher::common::MarkLayerInterfaces(mesh, top_down);
}

}  // namespace mesher::sphere
