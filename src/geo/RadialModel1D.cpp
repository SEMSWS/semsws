// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file RadialModel1D.cpp
 * @brief PREM and the machinery shared by every 1D reference model
 */

#include "geo/RadialModel1D.hpp"

#include "geo/GeoConstants.hpp"

#include <algorithm>
#include <cmath>

namespace SEM {
namespace Geo {

namespace {

/// Horner evaluation of a cubic in x.
double EvalCubic(const double c[4], double x) {
    return c[0] + x * (c[1] + x * (c[2] + x * c[3]));
}

/// PREM is published in km/s and g/cm^3; both become SI with the same factor.
constexpr double kKilo = 1000.0;

/// Scale a cubic's coefficients from PREM's units into SI.
void SetScaled(double dst[4], double c0, double c1, double c2, double c3) {
    dst[0] = c0 * kKilo;
    dst[1] = c1 * kKilo;
    dst[2] = c2 * kKilo;
    dst[3] = c3 * kKilo;
}

/// PREM's bulk quality factor is the same everywhere outside the inner core.
constexpr double kPremQkappaMantle = 57827.0;

}  // namespace

// =============================================================================
// RadialLayer
// =============================================================================

bool RadialLayer::IsFluid() const {
    return vs[0] == 0.0 && vs[1] == 0.0 && vs[2] == 0.0 && vs[3] == 0.0;
}

// =============================================================================
// RadialModel1D
// =============================================================================

int RadialModel1D::LayerIndex(double r) const {
    const std::vector<RadialLayer>& layers = Layers();
    const int n = static_cast<int>(layers.size());
    for (int i = 0; i < n; i++) {
        if (r <= layers[i].r_top) { return i; }
    }
    // Above the surface: topography and the ocean can put a query point there,
    // and the outermost layer is the right answer for both.
    return n - 1;
}

RadialProperties RadialModel1D::At(double r) const {
    return AtLayer(r, LayerIndex(r));
}

RadialProperties RadialModel1D::AtLayer(double r, int layer_index) const {
    const std::vector<RadialLayer>& layers = Layers();
    const int n = static_cast<int>(layers.size());
    const RadialLayer& layer =
        layers[std::min(std::max(layer_index, 0), n - 1)];

    // Each layer's polynomial was fitted on that layer's own interval, so a
    // radius outside it is an extrapolation. It happens: relief lifts the
    // free surface above the reference radius, and moving the Moho onto a
    // crustal model carries the elements next to it past their layer's edge.
    // Held at the edge instead, which is what the layer actually says.
    const double r_in = std::min(std::max(r, layer.r_bottom), layer.r_top);
    const double x = r_in / SurfaceRadius();

    RadialProperties p;
    p.rho = EvalCubic(layer.rho, x);
    p.vp = EvalCubic(layer.vp, x);
    p.vs = layer.IsFluid() ? 0.0 : EvalCubic(layer.vs, x);
    p.qkappa = layer.qkappa;
    p.qmu = layer.qmu;
    return p;
}

double RadialModel1D::Density(double r) const {
    const RadialLayer& layer = Layers()[LayerIndex(r)];
    return EvalCubic(layer.rho, r / SurfaceRadius());
}

std::vector<double> RadialModel1D::Discontinuities() const {
    const std::vector<RadialLayer>& layers = Layers();
    std::vector<double> radii;
    radii.reserve(layers.size());
    for (std::size_t i = 0; i + 1 < layers.size(); i++) {
        radii.push_back(layers[i].r_top);
    }
    return radii;
}

double RadialModel1D::MohoRadius() const {
    const double surface = SurfaceRadius();
    double moho = surface;
    for (const RadialLayer& layer : Layers()) {
        const double bottom = layer.r_bottom;
        if (bottom > surface - 80000.0 && bottom < surface && bottom < moho) {
            moho = bottom;
        }
    }
    // A model with no interface in the top 80 km has no crust to find, and
    // PREM's own crustal thickness is the least surprising thing to assume.
    return moho < surface ? moho : surface - 24400.0;
}

double RadialModel1D::MinimumVelocity(double r_min, double r_max,
                                      int samples) const {
    if (samples < 2) { samples = 2; }

    double min_vs = -1.0;
    double min_vp = -1.0;
    for (int i = 0; i < samples; i++) {
        const double t = static_cast<double>(i) / (samples - 1);
        const RadialProperties p = At(r_min + t * (r_max - r_min));
        if (p.vp > 0.0 && (min_vp < 0.0 || p.vp < min_vp)) { min_vp = p.vp; }
        if (p.vs > 0.0 && (min_vs < 0.0 || p.vs < min_vs)) { min_vs = p.vs; }
    }
    return min_vs > 0.0 ? min_vs : min_vp;
}

// =============================================================================
// PREM
// =============================================================================

PremModel::PremModel(const Options& options) {
    // Coefficients are Dziewonski & Anderson (1981), Table 1, in the published
    // units; SetScaled converts them. The polynomial variable is x = r/R.
    RadialLayer layer;

    // --- inner core ---------------------------------------------------------
    layer = RadialLayer{};
    layer.name = "inner_core";
    layer.r_bottom = 0.0;
    layer.r_top = kPremRICB;
    SetScaled(layer.rho, 13.0885, 0.0, -8.8381, 0.0);
    SetScaled(layer.vp, 11.2622, 0.0, -6.3640, 0.0);
    SetScaled(layer.vs, 3.6678, 0.0, -4.4475, 0.0);
    layer.qkappa = 1327.7;
    layer.qmu = 84.6;
    layers_.push_back(layer);

    // --- outer core (fluid) -------------------------------------------------
    layer = RadialLayer{};
    layer.name = "outer_core";
    layer.r_bottom = kPremRICB;
    layer.r_top = kPremRCMB;
    SetScaled(layer.rho, 12.5815, -1.2638, -3.6426, -5.5281);
    SetScaled(layer.vp, 11.0487, -4.0362, 4.8023, -13.5732);
    SetScaled(layer.vs, 0.0, 0.0, 0.0, 0.0);
    layer.qkappa = kPremQkappaMantle;
    layer.qmu = 0.0;
    layers_.push_back(layer);

    // --- D" -----------------------------------------------------------------
    layer = RadialLayer{};
    layer.name = "d_double_prime";
    layer.r_bottom = kPremRCMB;
    layer.r_top = kPremRTopDDoublePrime;
    SetScaled(layer.rho, 7.9565, -6.4761, 5.5283, -3.0807);
    SetScaled(layer.vp, 15.3891, -5.3181, 5.5242, -2.5514);
    SetScaled(layer.vs, 6.9254, 1.4672, -2.0834, 0.9783);
    layer.qkappa = kPremQkappaMantle;
    layer.qmu = 312.0;
    layers_.push_back(layer);

    // --- lower mantle, D" to 771 km ----------------------------------------
    layer = RadialLayer{};
    layer.name = "lower_mantle";
    layer.r_bottom = kPremRTopDDoublePrime;
    layer.r_top = kPremR771;
    SetScaled(layer.rho, 7.9565, -6.4761, 5.5283, -3.0807);
    SetScaled(layer.vp, 24.9520, -40.4673, 51.4832, -26.6419);
    SetScaled(layer.vs, 11.1671, -13.7818, 17.4575, -9.2777);
    layer.qkappa = kPremQkappaMantle;
    layer.qmu = 312.0;
    layers_.push_back(layer);

    // --- 771 km to 670 km ---------------------------------------------------
    layer = RadialLayer{};
    layer.name = "lower_mantle_771";
    layer.r_bottom = kPremR771;
    layer.r_top = kPremR670;
    SetScaled(layer.rho, 7.9565, -6.4761, 5.5283, -3.0807);
    SetScaled(layer.vp, 29.2766, -23.6027, 5.5242, -2.5514);
    SetScaled(layer.vs, 22.3459, -17.2473, -2.0834, 0.9783);
    layer.qkappa = kPremQkappaMantle;
    layer.qmu = 312.0;
    layers_.push_back(layer);

    // --- transition zone ----------------------------------------------------
    layer = RadialLayer{};
    layer.name = "transition_670_600";
    layer.r_bottom = kPremR670;
    layer.r_top = kPremR600;
    SetScaled(layer.rho, 5.3197, -1.4836, 0.0, 0.0);
    SetScaled(layer.vp, 19.0957, -9.8672, 0.0, 0.0);
    SetScaled(layer.vs, 9.9839, -4.9324, 0.0, 0.0);
    layer.qkappa = kPremQkappaMantle;
    layer.qmu = 143.0;
    layers_.push_back(layer);

    layer = RadialLayer{};
    layer.name = "transition_600_400";
    layer.r_bottom = kPremR600;
    layer.r_top = kPremR400;
    SetScaled(layer.rho, 11.2494, -8.0298, 0.0, 0.0);
    SetScaled(layer.vp, 39.7027, -32.6166, 0.0, 0.0);
    SetScaled(layer.vs, 22.3512, -18.5856, 0.0, 0.0);
    layer.qkappa = kPremQkappaMantle;
    layer.qmu = 143.0;
    layers_.push_back(layer);

    layer = RadialLayer{};
    layer.name = "transition_400_220";
    layer.r_bottom = kPremR400;
    layer.r_top = kPremR220;
    SetScaled(layer.rho, 7.1089, -3.8045, 0.0, 0.0);
    SetScaled(layer.vp, 20.3926, -12.2569, 0.0, 0.0);
    SetScaled(layer.vs, 8.9496, -4.4597, 0.0, 0.0);
    layer.qkappa = kPremQkappaMantle;
    layer.qmu = 143.0;
    layers_.push_back(layer);

    // --- 220 km to 80 km ----------------------------------------------------
    // PREM is transversely isotropic here; these are the equivalent isotropic
    // velocities. Qmu is markedly lower than anywhere else in the mantle.
    layer = RadialLayer{};
    layer.name = "lvz_220_80";
    layer.r_bottom = kPremR220;
    layer.r_top = kPremR80;
    SetScaled(layer.rho, 2.6910, 0.6924, 0.0, 0.0);
    SetScaled(layer.vp, 4.1875, 3.9382, 0.0, 0.0);
    SetScaled(layer.vs, 2.1519, 2.3481, 0.0, 0.0);
    layer.qkappa = kPremQkappaMantle;
    layer.qmu = 80.0;
    layers_.push_back(layer);

    // --- lid, 80 km to the Moho --------------------------------------------
    layer = RadialLayer{};
    layer.name = "lid_80_moho";
    layer.r_bottom = kPremR80;
    layer.r_top = kPremRMoho;
    SetScaled(layer.rho, 2.6910, 0.6924, 0.0, 0.0);
    SetScaled(layer.vp, 4.1875, 3.9382, 0.0, 0.0);
    SetScaled(layer.vs, 2.1519, 2.3481, 0.0, 0.0);
    layer.qkappa = kPremQkappaMantle;
    layer.qmu = 600.0;
    layers_.push_back(layer);

    // --- crust --------------------------------------------------------------
    const double r_crust_top = kPremRSurface;

    if (options.one_crust) {
        layer = RadialLayer{};
        layer.name = "crust";
        layer.r_bottom = kPremRMoho;
        layer.r_top = r_crust_top;
        SetScaled(layer.rho, 2.6, 0.0, 0.0, 0.0);
        SetScaled(layer.vp, 5.8, 0.0, 0.0, 0.0);
        SetScaled(layer.vs, 3.2, 0.0, 0.0, 0.0);
        layer.qkappa = kPremQkappaMantle;
        layer.qmu = 600.0;
        layers_.push_back(layer);
    } else {
        layer = RadialLayer{};
        layer.name = "lower_crust";
        layer.r_bottom = kPremRMoho;
        layer.r_top = kPremRMiddleCrust;
        SetScaled(layer.rho, 2.9, 0.0, 0.0, 0.0);
        SetScaled(layer.vp, 6.8, 0.0, 0.0, 0.0);
        SetScaled(layer.vs, 3.9, 0.0, 0.0, 0.0);
        layer.qkappa = kPremQkappaMantle;
        layer.qmu = 600.0;
        layers_.push_back(layer);

        layer = RadialLayer{};
        layer.name = "upper_crust";
        layer.r_bottom = kPremRMiddleCrust;
        layer.r_top = r_crust_top;
        SetScaled(layer.rho, 2.6, 0.0, 0.0, 0.0);
        SetScaled(layer.vp, 5.8, 0.0, 0.0, 0.0);
        SetScaled(layer.vs, 3.2, 0.0, 0.0, 0.0);
        layer.qkappa = kPremQkappaMantle;
        layer.qmu = 600.0;
        layers_.push_back(layer);
    }

}

double PremModel::SurfaceRadius() const {
    return kPremRSurface;
}

// =============================================================================
// Factory
// =============================================================================

std::unique_ptr<RadialModel1D> MakeRadialModel(const std::string& name) {
    if (name == "prem") {
        return std::unique_ptr<RadialModel1D>(new PremModel());
    }
    if (name == "prem_one_crust") {
        PremModel::Options options;
        options.one_crust = true;
        return std::unique_ptr<RadialModel1D>(new PremModel(options));
    }
    return nullptr;
}

}  // namespace Geo
}  // namespace SEM
