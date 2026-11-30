// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file RadialLayering.cpp
 * @brief Implementation of the radial element structure
 */

#include "mesher/sphere/RadialLayering.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>
#include <stdexcept>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

namespace {

/// Radii closer together than this are the same interface.
constexpr double kInterfaceTolerance = 1.0e-6;  // [m]

[[noreturn]] void Invalid(const std::string& message) {
    throw std::invalid_argument("RadialLayering: " + message);
}

}  // namespace

double ElementSizeForResolution(double v_min, double max_freq, double ppw,
                                int order) {
    if (v_min <= 0.0) { Invalid("velocity must be positive"); }
    if (max_freq <= 0.0) { Invalid("max_freq must be positive"); }
    if (ppw <= 0.0) { Invalid("ppw must be positive"); }
    if (order < 1) { Invalid("order must be at least 1"); }

    return (order + 1) * v_min / (max_freq * ppw);
}

// =============================================================================
// Construction
// =============================================================================

RadialLayering RadialLayering::FromModel(const Geo::RadialModel1D& model,
                                         double r_bottom, double r_top,
                                         const ResolutionTarget& target) {
    if (r_top <= r_bottom) { Invalid("r_top must exceed r_bottom"); }
    if (r_bottom < 0.0) { Invalid("r_bottom must not be negative"); }

    // Interfaces: the ends, plus every model discontinuity strictly between
    // them. Discontinuities within a tolerance of an end are dropped rather
    // than producing a band of zero thickness.
    std::vector<double> interfaces;
    interfaces.push_back(r_bottom);
    for (double r : model.Discontinuities()) {
        if (r > r_bottom + kInterfaceTolerance &&
            r < r_top - kInterfaceTolerance) {
            interfaces.push_back(r);
        }
    }
    interfaces.push_back(r_top);

    // Size each band against the slowest velocity inside it.
    std::vector<int> counts;
    counts.reserve(interfaces.size() - 1);
    for (std::size_t i = 0; i + 1 < interfaces.size(); i++) {
        const double lo = interfaces[i];
        const double hi = interfaces[i + 1];

        // Sample strictly inside the band: the endpoints belong to the
        // discontinuities and would pick up the neighbouring layer's values.
        const double inset = 1.0e-3 * (hi - lo);
        const double v_min = model.MinimumVelocity(lo + inset, hi - inset);

        const double h =
            ElementSizeForResolution(v_min, target.max_freq, target.ppw,
                                     target.order);
        // Up, not to nearest. `h` is the size at which the band exactly meets
        // the target, so an element taller than `h` scores below `ppw`, and
        // rounding a ratio of 1.0 to 1.5 down to one element meshes the band up
        // to half again too coarse -- a 130 km band against an h of 90 km came
        // out at 3.46 points per wavelength where 5 were asked for. Nothing
        // downstream says so: the mesh is valid, the interfaces are exact, and
        // the element count looks sensible.
        //
        // Rounding up is also what the standing ruling requires. Element counts
        // are decided by the resolution rule and by nothing else -- surfaces are
        // matched by smoothing, or refused -- so a count that does not meet the
        // rule is not a cheaper mesh, it is the rule not being applied.
        const double ratio = (hi - lo) / h;
        const int n = std::max(1, static_cast<int>(std::ceil(ratio - 1.0e-9)));
        counts.push_back(n);
    }

    return FromInterfaces(interfaces, counts, &model);
}

RadialLayering RadialLayering::FromInterfaces(
    const std::vector<double>& interfaces,
    const std::vector<int>& n_elements,
    const Geo::RadialModel1D* model) {
    if (interfaces.size() < 2) { Invalid("need at least two interfaces"); }
    if (n_elements.size() + 1 != interfaces.size()) {
        std::ostringstream oss;
        oss << "got " << interfaces.size() << " interfaces but "
            << n_elements.size() << " element counts; expected "
            << (interfaces.size() - 1);
        Invalid(oss.str());
    }

    RadialLayering layering;
    layering.bands_.reserve(n_elements.size());

    for (std::size_t i = 0; i < n_elements.size(); i++) {
        if (interfaces[i + 1] <= interfaces[i]) {
            std::ostringstream oss;
            oss << "interfaces must strictly ascend, but interface " << i
                << " = " << interfaces[i] << " m is not below interface "
                << (i + 1) << " = " << interfaces[i + 1] << " m";
            Invalid(oss.str());
        }
        if (n_elements[i] < 1) {
            std::ostringstream oss;
            oss << "band " << i << " asks for " << n_elements[i]
                << " elements; every band needs at least one";
            Invalid(oss.str());
        }

        RadialBand band;
        band.r_bottom = interfaces[i];
        band.r_top = interfaces[i + 1];
        band.n_elements = n_elements[i];
        band.attribute = static_cast<int>(i) + 1;

        if (model != nullptr) {
            const double mid = 0.5 * (band.r_bottom + band.r_top);
            const Geo::RadialLayer& layer =
                model->Layers()[model->LayerIndex(mid)];
            band.name = layer.name;
            band.is_fluid = layer.IsFluid();
        }

        layering.bands_.push_back(band);
    }

    layering.BuildOffsets();
    return layering;
}

void RadialLayering::BuildOffsets() {
    first_element_.clear();
    first_element_.reserve(bands_.size() + 1);

    int total = 0;
    for (const RadialBand& band : bands_) {
        first_element_.push_back(total);
        total += band.n_elements;
    }
    first_element_.push_back(total);
}

// =============================================================================
// Queries
// =============================================================================

RadialLayering RadialLayering::WithCubicElements(
    double angular_width_xi, double angular_width_eta,
    int surface_lateral_xi, int surface_lateral_eta,
    const std::vector<double>& doubling_radii) const {
    if (bands_.empty()) { return *this; }
    if (surface_lateral_xi < 1 || surface_lateral_eta < 1 ||
        angular_width_xi <= 0.0 || angular_width_eta <= 0.0) {
        Invalid("WithCubicElements needs positive widths and lateral counts");
    }

    // The counts in force at a radius are the surface counts halved once for
    // every doubling at or above it, since a doubling leaves them alone
    // outside itself and halves them inside.
    //
    // The binding lateral extent at a radius, in radians of arc divided by the
    // count: the larger of the two axes, since that is what sets both the
    // element's shape and the width a transition block wants.
    auto CellAt = [&](double r) {
        int lat_xi = surface_lateral_xi, lat_eta = surface_lateral_eta;
        for (double r_db : doubling_radii) {
            if (r_db < r) { continue; }
            lat_xi = std::max(1, lat_xi / 2);
            lat_eta = std::max(1, lat_eta / 2);
        }
        return std::max(angular_width_xi / lat_xi, angular_width_eta / lat_eta);
    };

    RadialLayering out;
    for (const RadialBand& band : bands_) {
        // Where a doubling transition will sit, and how much radius it wants.
        // The template is one coarse cell per half-slab, so it reaches half of
        // that either side of the radius asked for. Cut as a single element of
        // exactly that height it comes out at its ideal shape, which is
        // something only this path can do -- sizing from the resolution target
        // alone leaves the transition to be assembled from whatever elements
        // happen to be there, and it takes the shape they add up to.
        std::vector<std::pair<double, double>> windows;
        for (double r_db : doubling_radii) {
            // Only the band the doubling actually lands in. A transition is
            // built from whole radial elements of one band -- PlanBoxLayers
            // stops growing at a material boundary -- so a window anywhere
            // else describes an element that will never carry a block, and
            // collapsing that band to one element for it is pure loss.
            //
            // It was pure loss on a scale that hid everything else: the window
            // is one coarse lateral cell either side, and a coarse cell deep
            // in the mesh is enormous. Two doublings on a ball at n=8 gave
            // half-widths of 2042 and 3299 km, so the second window ran from
            // 901 to 7499 km -- wider than the planet. Clipped into each band
            // it touched, it left eleven of the twelve bands with a single
            // radial element, including a 2258 km outer core and a 1970 km
            // lower mantle, and the block itself ended up in whichever of them
            // scored best rather than where it was asked for.
            if (r_db <= band.r_bottom || r_db >= band.r_top) { continue; }
            const double half = r_db * CellAt(r_db);
            const double lo = std::max(band.r_bottom, r_db - half);
            const double hi = std::min(band.r_top, r_db + half);
            if (hi > lo) { windows.push_back({lo, hi}); }
        }
        std::sort(windows.begin(), windows.end());
        // Two doublings close together give overlapping windows; merge them
        // into one rather than letting the second cut into the first.
        std::vector<std::pair<double, double>> merged;
        for (const auto& w : windows) {
            if (!merged.empty() && w.first <= merged.back().second) {
                merged.back().second = std::max(merged.back().second, w.second);
            } else {
                merged.push_back(w);
            }
        }

        // The band is then the windows, one element each, and the gaps between
        // them cut geometrically: asking for dr = r * angular_width / lateral
        // gives r_{k+1} = r_k (1 + angular_width / lateral), and every element
        // in the gap comes out at the same aspect ratio. Even spacing cannot,
        // because the lateral width of an element goes as the radius, so a gap
        // spanning a factor of two in radius has aspect ratios spanning one
        // too. That is what left a whole Earth at a mean aspect ratio of 7.2
        // where the geometry allows about 1.
        std::vector<double> bounds{band.r_bottom};
        auto CutGap = [&](double lo, double hi) {
            if (hi <= lo) { return; }
            const double ratio = 1.0 + CellAt(0.5 * (lo + hi));
            int n = 1;
            if (lo > 0.0 && ratio > 1.0) {
                n = static_cast<int>(
                    std::ceil(std::log(hi / lo) / std::log(ratio)));
            }
            n = std::max(1, std::min(n, 4096));
            const double step = std::pow(hi / lo, 1.0 / n);
            for (int k = 1; k < n; k++) {
                bounds.push_back(bounds.back() * step);
            }
            bounds.push_back(hi);
        };
        double at = band.r_bottom;
        for (const auto& w : merged) {
            CutGap(at, w.first);          // no-op when the window starts here
            if (w.second <= at) { continue; }
            bounds.push_back(w.second);   // the window, as one element
            at = w.second;
        }
        CutGap(at, band.r_top);
        if (bounds.back() < band.r_top) { bounds.push_back(band.r_top); }

        // Counts only rise, so this cannot cost accuracy -- but a window that
        // swallows most of a band can leave it below its resolution count, so
        // split the widest piece that is not a transition until it is back.
        auto InWindow = [&](double lo, double hi) {
            for (const auto& w : merged) {
                if (lo >= w.first - 1.0 && hi <= w.second + 1.0) { return true; }
            }
            return false;
        };
        while (static_cast<int>(bounds.size()) - 1 < band.n_elements) {
            int widest = -1;
            double widest_h = 0.0;
            for (size_t k = 0; k + 1 < bounds.size(); k++) {
                if (InWindow(bounds[k], bounds[k + 1])) { continue; }
                const double h = bounds[k + 1] - bounds[k];
                if (h > widest_h) { widest_h = h; widest = static_cast<int>(k); }
            }
            if (widest < 0) {
                // Every piece is a transition, which happens when the window
                // covers the band: `half` is one coarse lateral cell, about
                // 2000 km at a mid-mantle doubling, and a band can be thinner
                // than that. Breaking out here left the band as ONE element
                // where the resolution rule had asked for sixteen -- silently,
                // and in the one direction the standing ruling forbids, since
                // element counts are decided by that rule and by nothing else.
                //
                // So the window is split too. Keeping the transition to a
                // single element is an aspect-ratio optimisation; resolving
                // the wave is not optional, and a transition of two elements
                // is a worse aspect ratio, not a worse model.
                for (size_t k = 0; k + 1 < bounds.size(); k++) {
                    const double h = bounds[k + 1] - bounds[k];
                    if (h > widest_h) {
                        widest_h = h;
                        widest = static_cast<int>(k);
                    }
                }
            }
            if (widest < 0) { break; }
            bounds.insert(bounds.begin() + widest + 1,
                          std::sqrt(bounds[widest] * bounds[widest + 1]));
        }

        // One sub-band per element. They carry the band's own name, attribute
        // and fluid flag, so the mesh is the same material band cut unevenly
        // rather than several new ones.
        for (size_t k = 0; k + 1 < bounds.size(); k++) {
            RadialBand sub = band;
            sub.r_bottom = bounds[k];
            sub.r_top = bounds[k + 1];
            sub.n_elements = 1;
            out.bands_.push_back(sub);
        }
    }
    out.BuildOffsets();
    return out;
}

int RadialLayering::TotalElements() const {
    return first_element_.empty() ? 0 : first_element_.back();
}

double RadialLayering::RadiusBottom() const {
    return bands_.empty() ? 0.0 : bands_.front().r_bottom;
}

double RadialLayering::RadiusTop() const {
    return bands_.empty() ? 0.0 : bands_.back().r_top;
}

double RadialLayering::RadiusAt(double t) const {
    if (bands_.empty()) { return 0.0; }
    if (t <= 0.0) { return RadiusBottom(); }
    if (t >= 1.0) { return RadiusTop(); }

    // Work in element index, not in radius: that is what makes an integer
    // element boundary land exactly on an interface.
    const double s = t * TotalElements();

    // Last band whose first element index is <= s.
    const std::vector<int>::const_iterator it =
        std::upper_bound(first_element_.begin(), first_element_.end(),
                         static_cast<int>(std::floor(s)));
    int b = static_cast<int>(it - first_element_.begin()) - 1;
    if (b < 0) { b = 0; }
    if (b >= NumBands()) { b = NumBands() - 1; }

    const RadialBand& band = bands_[b];
    const double local = (s - first_element_[b]) / band.n_elements;
    return band.r_bottom + local * band.Thickness();
}

int RadialLayering::BandOfElement(int k) const {
    if (bands_.empty()) { return -1; }
    if (k < 0) { return 0; }
    if (k >= TotalElements()) { return NumBands() - 1; }

    const std::vector<int>::const_iterator it =
        std::upper_bound(first_element_.begin(), first_element_.end(), k);
    int b = static_cast<int>(it - first_element_.begin()) - 1;
    if (b < 0) { b = 0; }
    if (b >= NumBands()) { b = NumBands() - 1; }
    return b;
}

int RadialLayering::BandOfRadius(double r) const {
    if (bands_.empty()) { return -1; }
    for (int i = 0; i < NumBands(); i++) {
        if (r <= bands_[i].r_top) { return i; }
    }
    return NumBands() - 1;
}

bool RadialLayering::HasFluid() const {
    for (const RadialBand& band : bands_) {
        if (band.is_fluid) { return true; }
    }
    return false;
}

}  // namespace mesher::sphere
