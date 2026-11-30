// SPDX-License-Identifier: GPL-3.0-or-later
#include "mesher/sphere/GlobalMesh.hpp"

#include "mesher/sphere/InterfaceMarking.hpp"

#include "geo/GeoConstants.hpp"
#include "mesher/common/DoublingTemplate.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

namespace {

void Invalid(const std::string& what) {
    // Not "BuildGlobalMesh": most of these are raised by ValidateGlobalMesh,
    // which the plan stage calls before anything is built, and naming a
    // function that has not run is a small lie in the one message a user is
    // reading to find out what went wrong.
    throw std::invalid_argument("global mesh: " + what);
}

Array<int> MakeArray(std::initializer_list<int> values) {
    Array<int> array(static_cast<int>(values.size()));
    int i = 0;
    for (const int v : values) { array[i++] = v; }
    return array;
}

/**
 * @brief The gnomonic direction of a point of the reference cube.
 *
 * Equiangular rather than equidistant: a face coordinate `u` in [-1, 1] stands
 * for the angle `u * pi/4`, so the elements of a chunk subtend equal angles.
 * The face itself needs no special case, since `tan(pi/4) = 1` puts the point
 * exactly back on the cube.
 */
Geo::Point3 GnomonicDirection(double x1, double x2, double x3) {
    const double q = Geo::kPi / 4.0;
    const double a = std::tan(x1 * q);
    const double b = std::tan(x2 * q);
    const double c = std::tan(x3 * q);
    const double norm = std::sqrt(a * a + b * b + c * c);
    return Geo::Point3{a / norm, b / norm, c / norm};
}

Geo::Point3 Scaled(const Geo::Point3& p, double s) {
    return Geo::Point3{p.x * s, p.y * s, p.z * s};
}

Geo::Point3 Add(const Geo::Point3& a, const Geo::Point3& b) {
    return Geo::Point3{a.x + b.x, a.y + b.y, a.z + b.z};
}

/// Half the edge of the cube whose corners sit on the sphere of radius `r`.
double CubeHalfEdge(double r) { return r / std::sqrt(3.0); }

/**
 * @brief How round the central block already is at its own surface.
 *
 * Leaving the central block a perfect cube gives it perfect elements and makes
 * the shell above it do the whole cube-to-sphere step against a flat face,
 * which costs 44 degrees of skew there — and adding shells does not help,
 * because the flatness is the problem, not the rate. Rounding the block a
 * little shares the step out. Worst skew anywhere in a whole Earth at
 * n_lateral 8, against this fraction:
 *
 *     0.0  44.1     0.2  37.2     0.34  31.4     0.40  29.4     0.5  33.2
 *     0.1  40.9     0.3  33.2     0.38  29.6     0.44  29.7     1.0  62.5
 *
 * The floor is 29.4 degrees: that is what the gnomonic map alone costs at a
 * chunk corner, and no arrangement of blocks improves on it. Between 0.40 and
 * 0.42 the blend reaches it, which is to say it stops costing anything at all.
 */
constexpr double kCubeRoundness = 0.41;

/**
 * @brief Assembles the reference solid, welding vertices on an integer key.
 *
 * The key is a grid index of the cube [0, N]^3 plus a shell number. Every
 * point of the cubed sphere has exactly one such index whichever of the six
 * chunks reaches it, so a seam between two chunks — where the two sides
 * disagree about which lateral direction is which — closes without a tolerance.
 */
class BallAssembler {
public:
    BallAssembler(int n, int n_shells) : mesh_(3, 0, 0, 0, 3), n_(n) {
        (void)n_shells;
    }

    /**
     * @brief Vertex at grid index (a, b, c) on quarter-shell `level`.
     *
     * Indices are on the finest lateral grid the ball will carry, and levels
     * count quarter shells, so that a doubling -- which needs five heights
     * within one shell -- lands on integers like everything else. Keying on
     * integers is what welds the six chunks and the cube with no tolerance to
     * choose.
     */
    int Vertex(int a, int b, int c, int level) {
        const Key key{a, b, c, level};
        const std::map<Key, int>::const_iterator it = index_.find(key);
        if (it != index_.end()) { return it->second; }

        const double scale = 1.0 + level / static_cast<double>(common::kBlockLevels3D - 1);
        const double x1 = scale * (2.0 * a / n_ - 1.0);
        const double x2 = scale * (2.0 * b / n_ - 1.0);
        const double x3 = scale * (2.0 * c / n_ - 1.0);

        const int id = mesh_.AddVertex(static_cast<real_t>(x1),
                                       static_cast<real_t>(x2),
                                       static_cast<real_t>(x3));
        index_[key] = id;
        return id;
    }

    void AddHex(const int v[8], int attribute) { mesh_.AddHex(v, attribute); }

    Mesh& mesh() { return mesh_; }

private:
    struct Key {
        int a, b, c, level;
        bool operator<(const Key& o) const {
            if (a != o.a) { return a < o.a; }
            if (b != o.b) { return b < o.b; }
            if (c != o.c) { return c < o.c; }
            return level < o.level;
        }
    };

    Mesh mesh_;
    std::map<Key, int> index_;
    int n_;
};

/// One quadrilateral of the cube's surface, as four grid indices.
struct SurfaceQuad {
    std::array<int, 3> corner[4];
    int axis_u = 0;   ///< which axis the face's first in-plane direction is
    int axis_v = 1;   ///< and its second
    int fixed = 2;    ///< the axis the face is normal to
};

/**
 * @brief Every quadrilateral of the surface of the grid [0, N]^3, at a step.
 *
 * Ordered counter-clockwise seen from outside, so that stacking the same quad
 * at two shell levels — inner first — gives a hexahedron of positive volume.
 * The (u, v) basis of each face is chosen with `u x v` pointing outward, which
 * is what makes that true for all six at once.
 *
 * `step` is the cell size on the finest grid, so a shell carrying half the
 * lateral resolution asks for twice the step. The indices returned are always
 * on the finest grid, which is what lets a coarse shell and a fine one share
 * the vertices they have in common.
 */
std::vector<SurfaceQuad> CubeSurfaceQuads(int n, int step) {
    const int m = n / step;   // cells along one edge of a face at this step
    // axis fixed by the face, its value, and the two in-plane axes in order.
    struct Face { int fixed, value, u, v; };
    const Face faces[6] = {
        {2, 1, 0, 1},   // +z: u = x, v = y
        {2, 0, 1, 0},   // -z
        {0, 1, 1, 2},   // +x: u = y, v = z
        {0, 0, 2, 1},   // -x
        {1, 1, 2, 0},   // +y: u = z, v = x
        {1, 0, 0, 2}    // -y
    };

    std::vector<SurfaceQuad> quads;
    quads.reserve(6 * static_cast<std::size_t>(m) * m);

    for (const Face& f : faces) {
        for (int j = 0; j < m; j++) {
            for (int i = 0; i < m; i++) {
                const int du[4] = {0, 1, 1, 0};
                const int dv[4] = {0, 0, 1, 1};
                SurfaceQuad quad;
                for (int k = 0; k < 4; k++) {
                    std::array<int, 3> g{0, 0, 0};
                    g[f.fixed] = f.value * n;
                    g[f.u] = (i + du[k]) * step;
                    g[f.v] = (j + dv[k]) * step;
                    quad.corner[k] = g;
                }
                quad.axis_u = f.u;
                quad.axis_v = f.v;
                quad.fixed = f.fixed;
                quads.push_back(quad);
            }
        }
    }
    return quads;
}

/**
 * @brief Place one doubling block on a coarse surface quad.
 *
 * Which way the block is mirrored comes from the parity of the quad's own grid
 * indices, not from its position within a face. That distinction is what makes
 * the twelve seams of the cube close: two faces meeting along an edge index it
 * with different letters, but the grid coordinate running along it is the same
 * integer on both sides, so both pick the same mirror.
 */
void AddBlockOnQuad(BallAssembler& ball, const SurfaceQuad& quad, int step,
                    int base_level, int attribute) {
    const std::array<int, 3>& origin = quad.corner[0];
    const bool flip_u = ((origin[quad.axis_u] / step) % 2) != 0;
    const bool flip_v = ((origin[quad.axis_v] / step) % 2) != 0;
    const int half = step / 2;

    for (int k = 0; k < common::kBlockHexes3D; k++) {
        int v[8];
        for (int c = 0; c < 8; c++) {
            int bu, bv, level;
            common::BlockVertex3D(common::kDoublingBlock3D[k], c, flip_u, flip_v, bu, bv, level);
            std::array<int, 3> g = origin;
            g[quad.axis_u] = origin[quad.axis_u] + bu * half;
            g[quad.axis_v] = origin[quad.axis_v] + bv * half;
            v[c] = ball.Vertex(g[0], g[1], g[2], base_level + level);
        }
        ball.AddHex(v, attribute);
    }
}

/// The radial element whose middle is nearest a requested doubling radius.
int ShellOfRadius(const RadialLayering& layering, double radius) {
    const int n = layering.TotalElements();
    int best = 0;
    double best_gap = -1.0;
    for (int k = 0; k < n; k++) {
        const double mid = 0.5 * (layering.RadiusAt(double(k) / n) +
                                  layering.RadiusAt(double(k + 1) / n));
        const double gap = std::fabs(mid - radius);
        if (best_gap < 0.0 || gap < best_gap) { best_gap = gap; best = k; }
    }
    return best;
}

void ValidateImpl(const GlobalMeshOptions& options,
                  const RadialLayering& layering) {
    if (options.n_lateral < 2) {
        Invalid("n_lateral must be at least 2");
    }
    if (options.geometry_order < 1) {
        Invalid("geometry_order must be at least 1");
    }
    if (layering.RadiusBottom() <= 0.0) {
        Invalid("the layering must start at a positive radius — that radius is "
                "the top of the central cube");
    }
    if (layering.TotalElements() < 1) {
        Invalid("the layering has no radial elements");
    }

    // Everything about the doublings that can be known without building.
    const int n_shells = layering.TotalElements();
    std::vector<bool> doubles(n_shells, false);
    int n_doublings = 0;
    for (const double radius : options.doubling_radii) {
        if (radius <= layering.RadiusBottom() ||
            radius >= layering.RadiusTop()) {
            std::ostringstream oss;
            oss << "doubling radius " << radius / 1000.0
                << " km is outside the meshed range ["
                << layering.RadiusBottom() / 1000.0 << ", "
                << layering.RadiusTop() / 1000.0 << "] km";
            Invalid(oss.str());
        }
        const int shell = ShellOfRadius(layering, radius);
        if (doubles[shell]) {
            Invalid("two doublings landed on the same radial element; move "
                    "them apart or give the layering more elements there");
        }
        doubles[shell] = true;
        n_doublings++;
    }
    const int n = options.n_lateral;
    if ((n >> n_doublings) < 2 || ((n >> n_doublings) << n_doublings) != n) {
        std::ostringstream oss;
        oss << "n_lateral " << n << " does not divide by two " << n_doublings
            << " times with at least 2 left, which is what "
            << n_doublings << " doublings need";
        Invalid(oss.str());
    }
}

}  // namespace

int BlendShells(const RadialLayering& layering) {
    if (layering.Bands().empty()) { return 1; }
    const int inner_attribute = layering.Bands().front().attribute;
    int shells = 0;
    for (const RadialBand& band : layering.Bands()) {
        if (band.attribute != inner_attribute) { break; }
        shells += band.n_elements;
    }
    return std::max(1, shells);
}


double SuggestCubeRadius(const Geo::RadialModel1D& model) {
    // The innermost interface of the model, or the surface if it has none.
    double innermost = model.SurfaceRadius();
    for (const Geo::RadialLayer& layer : model.Layers()) {
        if (layer.r_top > 0.0 && layer.r_top < innermost) {
            innermost = layer.r_top;
        }
    }
    return 0.5 * innermost;
}

void ValidateGlobalMesh(const GlobalMeshOptions& options,
                        const RadialLayering& layering) {
    ValidateImpl(options, layering);
}

long long GlobalMeshElementCount(const GlobalMeshOptions& options,
                                 const RadialLayering& layering) {
    ValidateGlobalMesh(options, layering);
    const int n = options.n_lateral;
    const int n_shells = layering.TotalElements();

    std::vector<bool> doubles(n_shells, false);
    int n_doublings = 0;
    for (const double radius : options.doubling_radii) {
        doubles[ShellOfRadius(layering, radius)] = true;
        n_doublings++;
    }

    int step = 1 << n_doublings;
    const long long cube = static_cast<long long>(n / step);
    long long total = cube * cube * cube;

    for (int shell = 0; shell < n_shells; shell++) {
        const long long m = n / step;   // cells along one edge of a face
        const long long quads = 6 * m * m;
        if (doubles[shell]) {
            total += quads * common::kBlockHexes3D;
            step /= 2;
        } else {
            total += quads;
        }
    }
    return total;
}

Mesh BuildGlobalMesh(const GlobalMeshOptions& options,
                     const RadialLayering& layering,
                     const Geo::EllipticityModel* ellipticity) {
    ValidateGlobalMesh(options, layering);

    const int n = options.n_lateral;
    const int n_shells = layering.TotalElements();
    const int per_shell = common::kBlockLevels3D - 1;   // quarter shells

    // Which shells double, resolved from the requested radii. Going outward,
    // so the innermost lateral count is the surface one halved once per
    // doubling. Validated above.
    std::vector<bool> doubles(n_shells, false);
    int n_doublings = 0;
    for (const double radius : options.doubling_radii) {
        doubles[ShellOfRadius(layering, radius)] = true;
        n_doublings++;
    }

    BallAssembler ball(n, n_shells);

    // Cell size on the finest grid, at the innermost shell and at the cube.
    int step = 1 << n_doublings;

    // ---- the central cube -------------------------------------------------
    const int cube_attribute = layering.Bands().front().attribute;
    const int n_cube = n / step;
    for (int c = 0; c < n_cube; c++) {
        for (int b = 0; b < n_cube; b++) {
            for (int a = 0; a < n_cube; a++) {
                const int x0 = a * step, x1 = (a + 1) * step;
                const int y0 = b * step, y1 = (b + 1) * step;
                const int z0 = c * step, z1 = (c + 1) * step;
                const int v[8] = {
                    ball.Vertex(x0, y0, z0, 0), ball.Vertex(x1, y0, z0, 0),
                    ball.Vertex(x1, y1, z0, 0), ball.Vertex(x0, y1, z0, 0),
                    ball.Vertex(x0, y0, z1, 0), ball.Vertex(x1, y0, z1, 0),
                    ball.Vertex(x1, y1, z1, 0), ball.Vertex(x0, y1, z1, 0)
                };
                ball.AddHex(v, cube_attribute);
            }
        }
    }

    // ---- the six shells ---------------------------------------------------
    for (int shell = 0; shell < n_shells; shell++) {
        const int attribute =
            layering.Bands()[layering.BandOfElement(shell)].attribute;
        const std::vector<SurfaceQuad> quads = CubeSurfaceQuads(n, step);
        const int base = shell * per_shell;

        if (doubles[shell]) {
            for (const SurfaceQuad& quad : quads) {
                AddBlockOnQuad(ball, quad, step, base, attribute);
            }
            step /= 2;
        } else {
            for (const SurfaceQuad& quad : quads) {
                int v[8];
                for (int k = 0; k < 4; k++) {
                    const std::array<int, 3>& g = quad.corner[k];
                    v[k] = ball.Vertex(g[0], g[1], g[2], base);
                    v[k + 4] = ball.Vertex(g[0], g[1], g[2], base + per_shell);
                }
                ball.AddHex(v, attribute);
            }
        }
    }

    Mesh& mesh = ball.mesh();
    mesh.FinalizeTopology(/*generate_bdr=*/true);

    // Every face left exposed should be the free surface. A face generated
    // anywhere else means two blocks failed to weld, which on this mesh can
    // only be a chunk seam or the cube's edge with a shell.
    {
        Vector centre(3);
        const double m_surface = 1.0 + static_cast<double>(n_shells);
        for (int e = 0; e < mesh.GetNBE(); e++) {
            ElementTransformation* trans = mesh.GetBdrElementTransformation(e);
            trans->Transform(Geometries.GetCenter(trans->GetGeometryType()),
                             centre);
            const double m = std::max(std::fabs(centre(0)),
                                      std::max(std::fabs(centre(1)),
                                               std::fabs(centre(2))));
            if (m < m_surface - 1e-9) {
                std::ostringstream oss;
                oss << "a boundary face was generated inside the ball, at "
                    << "reference level " << m << " of " << m_surface
                    << " — the blocks did not weld";
                Invalid(oss.str());
            }
            mesh.SetBdrAttribute(e, kGlobalSurface);
        }
    }

    // ---- band interfaces --------------------------------------------------
    // After the free-surface loop, which refuses any boundary face it finds
    // inside the ball, and before the curvature. The Finalize below is the one
    // the marking needs anyway.
    MarkBandInterfaces(mesh, layering);

    mesh.Finalize(/*refine=*/false, /*fix_orientation=*/true);
    mesh.SetAttributes();

    // ---- curvature --------------------------------------------------------
    mesh.SetCurvature(options.geometry_order, /*discont=*/false, /*space_dim=*/3,
                      Ordering::byNODES);

    // ---- geometry ---------------------------------------------------------
    const double r_cube = layering.RadiusBottom();
    const RadialLayering* const layering_ptr = &layering;
    const double inv_shells = 1.0 / static_cast<double>(n_shells);

    const double inv_blend =
        1.0 / static_cast<double>(std::max(1, BlendShells(layering)));

    mesh.Transform([=](const Vector& in, Vector& out) {
        const double x1 = in(0);
        const double x2 = in(1);
        const double x3 = in(2);
        const double m = std::max(std::fabs(x1),
                                  std::max(std::fabs(x2), std::fabs(x3)));

        Geo::Point3 p{0.0, 0.0, 0.0};
        if (m > 0.0) {
            // One formula for the whole ball. Inside the central block the
            // radial scale is linear in m and the roundness fades to nothing,
            // so the middle of the block is an undistorted Cartesian grid;
            // outside it the layering sets the radius and the roundness
            // reaches one at the top of the innermost band.
            double r = 0.0;
            double beta = 0.0;
            if (m <= 1.0) {
                r = m * r_cube;
                beta = kCubeRoundness * m;
            } else {
                r = layering_ptr->RadiusAt((m - 1.0) * inv_shells);
                beta = kCubeRoundness +
                       (1.0 - kCubeRoundness) *
                           std::min(1.0, (m - 1.0) * inv_blend);
            }

            const Geo::Point3 y{x1 / m, x2 / m, x3 / m};
            p = Add(Scaled(y, (1.0 - beta) * CubeHalfEdge(r)),
                    Scaled(GnomonicDirection(y.x, y.y, y.z), beta * r));
        }
        if (ellipticity != nullptr) { p = ellipticity->Apply(p); }

        out(0) = static_cast<real_t>(p.x);
        out(1) = static_cast<real_t>(p.y);
        out(2) = static_cast<real_t>(p.z);
    });

    // ---- named attribute sets --------------------------------------------
    mesh.bdr_attribute_sets.SetAttributeSet("free_surface",
                                            MakeArray({kGlobalSurface}));
    {
        Array<int> fluid;
        Array<int> solid;
        for (const RadialBand& band : layering.Bands()) {
            (band.is_fluid ? fluid : solid).Append(band.attribute);
        }
        if (fluid.Size() > 0) {
            mesh.attribute_sets.SetAttributeSet("fluid", fluid);
        }
        if (solid.Size() > 0) {
            mesh.attribute_sets.SetAttributeSet("solid", solid);
        }
    }

    const int inverted = mesh.CheckElementOrientation(/*fix_it=*/false);
    if (inverted != 0) {
        std::ostringstream oss;
        oss << inverted << " elements came out inverted";
        Invalid(oss.str());
    }

    return std::move(mesh);
}

GlobalMeshQuality InspectGlobalMesh(Mesh& mesh, int n_cube_lateral) {
    GlobalMeshQuality quality;
    quality.n_elements = mesh.GetNE();
    quality.n_cube_elements = static_cast<long long>(n_cube_lateral) *
                              n_cube_lateral * n_cube_lateral;
    quality.min_element_size = std::numeric_limits<double>::max();
    quality.min_jacobian = std::numeric_limits<double>::max();

    DenseMatrix jacobian(3, 3);
    Vector aspect;
    Vector skew;
    Vector orientation;

    for (int e = 0; e < mesh.GetNE(); e++) {
        const double h = mesh.GetElementSize(e);
        quality.min_element_size = std::min(quality.min_element_size, h);
        quality.max_element_size = std::max(quality.max_element_size, h);

        ElementTransformation* trans = mesh.GetElementTransformation(e);
        const IntegrationRule& rule =
            IntRules.Get(mesh.GetElementGeometry(e),
                         2 * mesh.GetNodes()->FESpace()->GetOrder(e));

        for (int q = 0; q < rule.GetNPoints(); q++) {
            trans->SetIntPoint(&rule.IntPoint(q));
            quality.min_jacobian =
                std::min(quality.min_jacobian, static_cast<double>(trans->Weight()));

            jacobian = trans->Jacobian();
            // MFEM takes this by non-const reference, so it has to be real_t
            // rather than double or the call does not bind in a single build.
            real_t volume = 0.0;
            mesh.GetGeometricParametersFromJacobian(jacobian, volume, aspect,
                                                    skew, orientation);
            // skew(2) is an atan and wraps at +-pi/2; fold it into (0, pi) so
            // that the deviation from a right angle stays continuous.
            for (int i = 0; i < skew.Size(); i++) {
                double angle = skew(i);
                if (angle < 0.0) { angle += Geo::kPi; }
                quality.max_skew_deg =
                    std::max(quality.max_skew_deg,
                             std::fabs(angle - Geo::kPiOverTwo) /
                                 Geo::kDegToRad);
            }
        }
    }

    // On a spherical mesh the free surface is one radius; the spread over it
    // is what a wrong map or a failed weld shows up as. On an elliptical mesh
    // the spread is the flattening and is meant to be there.
    //
    // The free surface only. Band interfaces carry boundary elements too, and
    // they sit at their own radii -- measured over all of them this would
    // report the depth of the inner core and call it a surface error.
    {
        Vector point(3);
        double r_min = std::numeric_limits<double>::max();
        double r_max = 0.0;
        for (int b = 0; b < mesh.GetNBE(); b++) {
            if (mesh.GetBdrAttribute(b) != kGlobalSurface) { continue; }
            ElementTransformation* trans = mesh.GetBdrElementTransformation(b);
            const IntegrationRule& rule =
                IntRules.Get(trans->GetGeometryType(),
                             2 * mesh.GetNodes()->FESpace()->GetOrder(0));
            for (int q = 0; q < rule.GetNPoints(); q++) {
                trans->Transform(rule.IntPoint(q), point);
                const double r = std::sqrt(point(0) * point(0) +
                                           point(1) * point(1) +
                                           point(2) * point(2));
                r_min = std::min(r_min, r);
                r_max = std::max(r_max, r);
            }
        }
        quality.surface_radius_error = (r_max > 0.0) ? r_max - r_min : 0.0;
    }

    return quality;
}

}  // namespace mesher::sphere
