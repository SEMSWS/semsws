// SPDX-License-Identifier: GPL-3.0-or-later
// material_radial_coefficient_test — evaluating a 1D reference model on a mesh
// whose elements end exactly on its discontinuities.
//
// This is the whole difficulty. The mesher lands element boundaries on the
// inner core boundary and the core-mantle boundary on purpose, so at those
// radii a quadrature point sits exactly on a jump, and whether its computed
// radius falls a nanometre above or below is arbitrary — the ellipticity
// inversion alone moves it by that much. Asking the model point by point
// therefore gave the top quadrature layer of the inner core a shear velocity
// of zero, because the layer above it is the fluid outer core.
//
// Zero shear modulus in the outermost quadrature layer of the inner core is
// not a small error: it is a free surface where there should be none.

#include "geo/GeoConstants.hpp"
#include "geo/RadialModel1D.hpp"
#include "material/RadialModelCoefficient.hpp"
#include "mesher/sphere/GlobalMesh.hpp"
#include "mesher/sphere/RadialLayering.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <vector>

#include "Require.hpp"
using namespace SEM;
using namespace mesher::sphere;

namespace {

RadialLayering EarthLayering(const Geo::RadialModel1D& model) {
    return RadialLayering::FromInterfaces(
        {SuggestCubeRadius(model), Geo::kPremRICB, Geo::kPremRCMB,
         Geo::kPremRMoho, model.SurfaceRadius()},
        {2, 2, 3, 1}, &model);
}

/// The rule the material builder uses. It matters which one: Gauss-Legendre
/// points are interior, so they never land on an element boundary and never
/// see the difficulty this file is about. Gauss-Lobatto includes the endpoints,
/// which is exactly why the spectral element method uses it — and exactly why
/// the outermost quadrature layer of an element sits on a discontinuity.
IntegrationRule GLLRule(int order) {
    IntegrationRules gll(0, Quadrature1D::GaussLobatto);
    IntegrationRule ir_1d = gll.Get(Geometry::SEGMENT, 2 * order - 1);
    return IntegrationRule(ir_1d, ir_1d, ir_1d);
}

/// Every element of the mesh, with the shear velocity the coefficient reports
/// at each of its quadrature points and the radius of the element's centre.
void ForEachElement(Mesh& mesh, RadialModelCoefficient& vs_coef, int order,
                    const std::function<void(double, double)>& visit) {
    Vector p(3);
    const IntegrationRule rule = GLLRule(order);
    for (int e = 0; e < mesh.GetNE(); e++) {
        ElementTransformation* trans = mesh.GetElementTransformation(e);

        const IntegrationPoint& centre =
            Geometries.GetCenter(mesh.GetElementGeometry(e));
        trans->SetIntPoint(&centre);
        trans->Transform(centre, p);
        const double r_centre =
            std::sqrt(p(0) * p(0) + p(1) * p(1) + p(2) * p(2));

        for (int q = 0; q < rule.GetNPoints(); q++) {
            const IntegrationPoint& ip = rule.IntPoint(q);
            trans->SetIntPoint(&ip);
            visit(r_centre, vs_coef.Eval(*trans, ip));
        }
    }
}

/// The solid never loses its shear strength, and the fluid never gains any.
void TestShearAtTheCoreBoundaries() {
    const Geo::PremModel prem;
    const RadialLayering layering = EarthLayering(prem);

    GlobalMeshOptions options;
    options.n_lateral = 4;
    options.geometry_order = 4;

    for (const bool ellipticity : {false, true}) {
        std::unique_ptr<Geo::EllipticityModel> spheroid;
        if (ellipticity) {
            spheroid.reset(new Geo::EllipticityModel(prem));
        }
        Mesh mesh = BuildGlobalMesh(options, layering, spheroid.get());

        const RadialModelBundle bundle =
            RadialModelBundle::Make("prem", ellipticity);
        RadialModelCoefficient vs_coef(bundle.model, bundle.ellipticity,
                                       RadialField::Vs);

        int solid_points = 0;
        int fluid_points = 0;
        ForEachElement(mesh, vs_coef, options.geometry_order,
                       [&](double r_centre, double vs) {
            const bool in_outer_core = r_centre > Geo::kPremRICB &&
                                       r_centre < Geo::kPremRCMB;
            if (in_outer_core) {
                REQUIRE(vs == 0.0);
                fluid_points++;
            } else {
                REQUIRE(vs > 1000.0);
                solid_points++;
            }
        });
        REQUIRE(solid_points > 0);
        REQUIRE(fluid_points > 0);
    }
}

/// The element decides the layer, but the point still decides the value: the
/// model's gradient inside a layer must survive.
void TestGradientInsideALayerSurvives() {
    const Geo::PremModel prem;
    const RadialLayering layering = EarthLayering(prem);

    GlobalMeshOptions options;
    options.n_lateral = 4;
    options.geometry_order = 4;

    Mesh mesh = BuildGlobalMesh(options, layering);
    const RadialModelBundle bundle = RadialModelBundle::Make("prem", false);
    RadialModelCoefficient vp_coef(bundle.model, bundle.ellipticity,
                                   RadialField::Vp);

    // PREM's lower mantle runs from 13.7 to 11.1 km/s in P. Collapsing each
    // element to one value would be the thing this coefficient exists to
    // avoid, so check the spread is there.
    double vp_min = 1e30;
    double vp_max = 0.0;
    ForEachElement(mesh, vp_coef, options.geometry_order,
                   [&](double r_centre, double vp) {
        if (r_centre > Geo::kPremRCMB && r_centre < Geo::kPremRMoho) {
            vp_min = std::min(vp_min, vp);
            vp_max = std::max(vp_max, vp);
        }
    });
    REQUIRE(vp_max - vp_min > 2000.0);
}

/// Reading elements out of order must give the same answer as reading them in
/// order: the layer lookup caches, and a stale cache would be silent.
void TestElementCacheIsNotOrderDependent() {
    const Geo::PremModel prem;
    const RadialLayering layering = EarthLayering(prem);

    GlobalMeshOptions options;
    options.n_lateral = 4;
    options.geometry_order = 2;

    Mesh mesh = BuildGlobalMesh(options, layering);
    const RadialModelBundle bundle = RadialModelBundle::Make("prem", false);
    RadialModelCoefficient forward(bundle.model, bundle.ellipticity,
                                   RadialField::Vs);
    RadialModelCoefficient backward(bundle.model, bundle.ellipticity,
                                    RadialField::Vs);

    std::vector<double> in_order;
    for (int e = 0; e < mesh.GetNE(); e++) {
        ElementTransformation* trans = mesh.GetElementTransformation(e);
        const IntegrationPoint& centre =
            Geometries.GetCenter(mesh.GetElementGeometry(e));
        trans->SetIntPoint(&centre);
        in_order.push_back(forward.Eval(*trans, centre));
    }
    for (int e = mesh.GetNE() - 1; e >= 0; e--) {
        ElementTransformation* trans = mesh.GetElementTransformation(e);
        const IntegrationPoint& centre =
            Geometries.GetCenter(mesh.GetElementGeometry(e));
        trans->SetIntPoint(&centre);
        REQUIRE(backward.Eval(*trans, centre) == in_order[e]);
    }
}

}  // namespace

int main() {
    TestShearAtTheCoreBoundaries();
    TestGradientInsideALayerSurvives();
    TestElementCacheIsNotOrderDependent();
    return 0;
}
