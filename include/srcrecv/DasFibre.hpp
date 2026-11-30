// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file DasFibre.hpp
 * @brief DAS channels: where a fibre's channels are, and the linear map from
 *        the displacement to what each one records.
 *
 * A channel records the axial strain averaged over its gauge, a stretch of
 * fibre of arc length l (Noe et al. 2026, GJI 244, ggaf406):
 *
 *     eps(s_c) = (1/l) int_gauge e(s)^T eps(x(s)) e(s) ds,   e = unit tangent.
 *
 * Along a straight piece of fibre with constant tangent e, e^T eps e =
 * e . du/ds, so that piece's integral is e . (u(b) - u(a)) exactly. The gauge
 * on the placed fibre is a polyline -- straight pieces k from a_k to b_k --
 * and the channel is
 *
 *     eps = (1/l) sum_k e_k . (u(b_k) - u(a_k)),   l = sum_k |b_k - a_k|,
 *
 * which needs the displacement at the piece ends only, interpolated as a
 * station interpolates it. It is exact within the discretisation whatever the
 * element size and however the gauge crosses elements: no strain is formed and
 * no quadrature rule is chosen. The strain rate is the same with the velocity.
 *
 * Written as a sum over the distinct end points m, eps = sum_m w_m . u(x_m),
 * with w_m = (e_{k-1} - e_k) / l at an interior vertex, -e_0 / l at the start
 * and e_{n-1} / l at the end. That list of (point, weight vector) pairs is the
 * whole operator: recording applies it, and its transpose -- point forces w_m
 * at x_m -- is the adjoint source of the channel.
 *
 * The gauge is split only at the vertices of the placed fibre that fall in
 * it; a straight gauge is its two ends. A path laid on a datum (relative_to,
 * depth_below) is drawn with chords that start at the node spacing of the
 * element shape and are halved until none is further from the surface than a
 * hundredth of the gauge, every point placed, so its arc length and tangents
 * include the slope (FibreLayout.hpp). The chord sum differs from the
 * integral along a curve of radius R by O((chord / R)^2) of the strain
 * (das_fibre_test: 5e-6 with 2.2 m chords on R = 400 m). A path not laid on a
 * datum is the polyline its vertices give.
 *
 * Precision: a channel is a difference of displacements a gauge apart, which
 * keeps about log10(eps^-1 * 2 pi l / lambda) digits; in single precision a
 * gauge under lambda / 1000 keeps fewer than four, and the run says so.
 *
 * Nothing here knows a mesh: the fibre is placed and located by the loader
 * (srcrecv/SrcRecvLoaders.cpp) and recorded by ReceiverArray.
 */

#ifndef SEM_SRCRECV_DAS_FIBRE_HPP
#define SEM_SRCRECV_DAS_FIBRE_HPP

#include <mfem.hpp>
#include <hdf5.h>
#include <mpi.h>

#include <memory>
#include <map>
#include <string>
#include <vector>

namespace SEM {

using mfem::real_t;

/// Where a channel's position sits on its gauge.
enum class GaugeAnchor {
    Center,   ///< the gauge is [s - l/2, s + l/2]
    Start,    ///< the gauge is [s, s + l], for interrogators that mark its start
};

const char* GaugeAnchorName(GaugeAnchor a);
/// "center" or "start"; anything else aborts.
GaugeAnchor ParseGaugeAnchor(const std::string& s);

/**
 * @brief What an interrogator does to the strain along the fibre on top of
 *        the gauge's difference: linear, along the fibre, centred on the
 *        channel.
 *
 * pulse_length: the light pulse, a box of that arc length.
 * average_points: a moving average over that many channels average_spacing
 * apart (centred: k - (n-1)/2 ... k + (n-1)/2).
 * The channel is then the gauge strain averaged over the shifts of the gauge
 * these give (the average's exactly, the pulse's box by the midpoint rule on
 * shifts no longer than gauge_length / 16), averaged over the shifts whose
 * channel position is on the fibre, each one's gauge cut to the fibre as a
 * channel's is: at a fibre end the average is over the part that is there. One operator still, so recording, its transpose and
 * every product built on them take it whole. A median filter is not linear
 * and has no place here.
 */
struct DasResponse {
    double pulse_length = 0.0;     ///< [m] 0: none
    int average_points = 1;        ///< 1: none
    double average_spacing = 0.0;  ///< [m] between the averaged channels

    bool Plain() const { return pulse_length <= 0.0 && average_points <= 1; }
};

/// One channel: what it is, and the operator that records it.
struct DasChannel {
    std::string name;                   ///< the receiver's name: <fibre>_<NNNN>
    std::string fibre;                  ///< the fibre it belongs to
    std::vector<real_t> position;       ///< [dim] the channel's point on the fibre
    std::vector<real_t> direction;      ///< [dim] unit tangent at the position
    double arc_length = 0.0;            ///< position along the placed fibre from its start
    double gauge_length_nominal = 0.0;  ///< what was asked for
    double gauge_length = 0.0;          ///< what is averaged over: shorter at a fibre end
    double gauge_offset = 0.0;          ///< arc length from the position to the gauge's start
    GaugeAnchor anchor = GaugeAnchor::Center;
    /// The operator: value = sum_m weights[m] . u(points[m]), n points of dim.
    std::vector<real_t> points;
    std::vector<real_t> weights;

    int NumPoints(int dim) const { return static_cast<int>(points.size()) / dim; }
    bool Shortened() const { return gauge_length < gauge_length_nominal * (1.0 - 1e-9); }
};

/// A polyline in dim dimensions, with the arc length at each vertex. Held in
/// double: arc lengths are differences of coordinates.
struct Polyline {
    int dim = 0;
    std::vector<double> x;   ///< [n * dim]
    std::vector<double> s;   ///< [n] arc length at each vertex, s[0] = 0

    int Size() const { return static_cast<int>(s.size()); }
    double Length() const { return s.empty() ? 0.0 : s.back(); }
    /// The point at arc length @a t (clamped to the line), and the segment it
    /// is on: the last one whose start is at or before it.
    int PointAt(double t, double* out) const;
    /// The unit tangent of segment @a k.
    void Tangent(int k, double* out) const;
};

/// The polyline through @a x (n * dim), its repeated points dropped.
Polyline MakePolyline(const std::vector<double>& x, int dim);

/**
 * @brief @a x with points added so that no segment is longer than @a step.
 *
 * Each segment is cut into the fewest equal pieces that are not longer than
 * the step. Every coordinate is interpolated, the vertical one too, so a
 * vertical coordinate that is a height above a datum is interpolated as one;
 * @a carried, one value per point when given, is interpolated alongside and
 * replaced by the values at the new points.
 */
std::vector<double> Densify(const std::vector<double>& x, int dim, double step,
                            std::vector<double>* carried = nullptr);

/**
 * @brief The operator of the gauge [a, b] (arc length) of @a line.
 *
 * The pieces are the line's segments cut at a and b; their ends are the
 * points, and the weights are those of the file comment, l = b - a. Pieces of
 * zero length are skipped, and so is a vertex where the line does not turn
 * (its weight is zero): a straight gauge is its two ends. Fills points,
 * weights and gauge_length.
 */
void GaugeOperator(const Polyline& line, double a, double b, DasChannel& ch);

/**
 * @brief The channels along a placed fibre.
 *
 * Channel c sits at arc length s_c = c * spacing, c = 0, 1, ..., while s_c is
 * on the fibre. Its gauge is [s_c - l/2, s_c + l/2] (center) or [s_c, s_c + l]
 * (start), cut to the fibre: at an end the channel averages over the part that
 * exists, and records the length it used (gauge_length < gauge_length_nominal).
 * A channel left with no gauge at all -- a start-anchored one at the far end
 * -- is not made. The direction is the tangent at the position: the chords'
 * directions, taken at their middles, interpolated to it. It describes the
 * channel; the operator uses each chord's own.
 */
std::vector<DasChannel> LayoutChannels(const Polyline& line, const std::string& fibre,
                                       double spacing, double gauge_length,
                                       GaugeAnchor anchor, const DasResponse& response = {});

/**
 * @brief The channels at the arc lengths @a at along a placed fibre, each
 *        gauged as LayoutChannels gauges its own: the fibre given by its
 *        channels' positions, which need not be evenly spaced. With a
 *        @a response that is not plain, each channel's operator is its
 *        gauge's under that response (DasResponse).
 */
std::vector<DasChannel> ChannelsAt(const Polyline& line, const std::string& fibre,
                                   const std::vector<double>& at, double gauge_length,
                                   GaugeAnchor anchor, const DasResponse& response = {});

/**
 * @brief One channel given by its position and direction: a straight gauge
 *        along the unit @a tangent, [-l/2, l/2] or [0, l] about @a position.
 */
DasChannel StraightChannel(const std::string& fibre, int index,
                           const std::vector<double>& position,
                           const std::vector<double>& tangent,
                           double gauge_length, GaugeAnchor anchor);

/// "<fibre>_<NNNN>", 1-based: the receiver name of channel @a index.
std::string DasChannelName(const std::string& fibre, int index);

/**
 * @brief The channels a run wrote to an HDF5 file, read back as they were.
 *
 * Every receiver of the file's first shot that carries a gauge (`@gauge_points`)
 * becomes one channel, with its recorded position, direction, gauge and
 * operator -- the explicit form of the fibre that made it, so the channels are
 * the same ones whatever mesh they are located on next. @a fibre names them.
 */
std::vector<DasChannel> ReadDasChannels(const std::string& path, int dim,
                                        const std::string& fibre);


/**
 * @brief The DAS channels of an observation file (format 4.x), by their row in
 *        its /receivers table: placed, gauged, as make_observation wrote them.
 *        Each is named "<fibre>:<k>", k counting from 1 along the fibre.
 */
std::map<long long, DasChannel> ReadObservationDas(hid_t file, int dim);

/**
 * @brief Rank 0's channels to every rank, entries left null where rank 0's
 *        are (a station's). Collective; for a catalog that rank 0 read, whose
 *        channels every rank locates.
 */
void BroadcastDasChannels(std::vector<std::shared_ptr<const DasChannel>>& channels,
                          int dim, MPI_Comm comm);

}  // namespace SEM

#endif  // SEM_SRCRECV_DAS_FIBRE_HPP
