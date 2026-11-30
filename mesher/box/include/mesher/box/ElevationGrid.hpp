// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ElevationGrid.hpp
 * @brief The elevation grid, under the box mesher's names
 *
 * The class itself is mesher/common/ElevationGrid.hpp, shared with
 * smooth_kernel; the box mesher and its tests use it as mesher::box.
 */

#ifndef SEM_MESHER_TOPOGRAPHY_GRID_HPP
#define SEM_MESHER_TOPOGRAPHY_GRID_HPP

#include "mesher/common/ElevationGrid.hpp"

namespace mesher::box {

using mfem::real_t;
using mesher::common::ElevationGrid;

}  // namespace mesher::box

#endif  // SEM_MESHER_TOPOGRAPHY_GRID_HPP
