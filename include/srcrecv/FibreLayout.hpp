// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file FibreLayout.hpp
 * @brief Laying DAS fibres on a mesh: the one placement a run's
 *        `receivers.das` and make_observation both use.
 *
 * A fibre is given as points, each with the datum its vertical coordinate is
 * measured from; a height above the surface, the ground or the seafloor is
 * in the air or the water, and is refused. A segment whose two ends have the same projected
 * datum follows that boundary: it is drawn in plan view with FibreStep chords,
 * every drawn point is placed, and a chord further from the boundary than a
 * hundredth of the fibre's gauge is halved until none is. The gauge points
 * that fall between two drawn points -- a gauge's ends, the shifts of a
 * response -- are then moved across the fibre, in its vertical plane, to the
 * same height above the boundary as the chord's ends, so that no point the
 * channel samples is in the air above a hollow. Any other segment is a straight line between
 * its placed ends (a well, the step from the ground into a wellhead). With an
 * origin, the points are offsets from the placed origin, so a well hangs from
 * a wellhead that sits on the ground whatever mesh it is.
 *
 * The channels are then laid along the placed curve: at
 * first_channel_at + k * channel_spacing (a path), or each at its own given
 * point (channels), each with its gauge (DasFibre.hpp).
 */

#ifndef SEM_SRCRECV_FIBRE_LAYOUT_HPP
#define SEM_SRCRECV_FIBRE_LAYOUT_HPP

#include <mfem.hpp>

#include "common/Types.hpp"
#include "config/ConfigTypes.hpp"
#include "srcrecv/DasFibre.hpp"
#include "util/SurfaceProjector.hpp"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace SEM {

/// One fibre to lay.
struct FibreGeometry {
    std::string name;
    std::vector<Placed> points;     ///< path vertices, or each channel's position
    bool channels_at_points = false;
    double channel_spacing = 0.0;   ///< a path's
    int n_channels = -1;            ///< a path's; -1: as many as fit
    double first_channel_at = 0.0;  ///< a path's, along the placed fibre
    double gauge_length = 0.0;
    GaugeAnchor anchor = GaugeAnchor::Center;
    DasResponse response;           ///< pulse and moving average on top of the gauge
    bool has_origin = false;        ///< points are offsets from the placed origin
    Placed origin;
};

/**
 * @brief The step a placed fibre is first drawn with: the node spacing of the
 *        element shape on the smallest element, h_min / geometry order, over
 *        every rank.
 *
 * A fibre laid on a datum follows the mesh's surface, a polynomial of the
 * geometry order across each face, so a chord this short sees every bend of
 * it. LayFibres then halves a chord until it is no further from the surface
 * than a hundredth of the gauge: the step is where the drawing starts, the
 * gauge is what decides where it stops.
 */
double FibreStep(mfem::ParMesh& mesh, MPI_Comm comm);

/**
 * @brief Each fibre's channels, in fibre order. Collective on `names_on`:
 *        every rank passes the same fibres.
 *
 * Aborts, naming the fibre, when a path's n_channels do not fit on it (with
 * how many do), and when a fibre given by its channels has a channel with no
 * gauge on it.
 */
std::vector<std::vector<DasChannel>> LayFibres(
    const std::vector<FibreGeometry>& fibres, int dim, double step,
    mfem::ParMesh& names_on,
    std::map<std::string, std::unique_ptr<SurfaceProjector>>& projectors, Ray ray);

}  // namespace SEM

#endif  // SEM_SRCRECV_FIBRE_LAYOUT_HPP
