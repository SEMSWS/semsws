// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ReferenceBlock.cpp
 * @brief Implementation of the conforming doubling box
 */

#include "mesher/sphere/ReferenceBlock.hpp"

#include "mesher/common/DoublingTemplate.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace SEM {}

namespace mesher::sphere {

using namespace SEM;

namespace {

[[noreturn]] void Invalid(const std::string& message) {
    throw std::invalid_argument("BuildLayeredBox: " + message);
}

/**
 * @brief The planar 2:1 transition, over a pair of coarse cells.
 *
 * Six quadrilaterals filling a strip whose lower edge carries two cells and
 * whose upper edge carries four. Positions are in units of the *fine* cell, so
 * a coarse cell is two units wide and the pair spans four; heights are level
 * indices 0 (bottom), 1 (mid) and 2 (top).
 *
 *   top     t0---t1---t2---t3---t4        0  1  2  3  4
 *            | \   |    |    | / |
 *   mid      |  A--+-B--+-C  |             1  2  3
 *            | /   |    |   \|
 *   bottom  b0-----b1-----b2               0  2  4
 *
 * Each quad is listed counterclockwise in the (lateral, height) plane, which is
 * what makes the extruded hexahedron come out positively oriented.
 */
/**
 * @brief Accumulates vertices and hexahedra, keyed by exact integer position.
 *
 * Lateral positions are integers in units of the finest cell the box will ever
 * carry, and heights are indices into a table of z coordinates. Keying on
 * integers rather than on floating-point coordinates is what makes the seams
 * between a transition slab and its neighbours weld exactly, with no tolerance
 * to choose and no possibility of a near-miss leaving a crack.
 */
class BoxAssembler {
public:
    BoxAssembler() : mesh_(3, 0, 0, 0, 3) {}

    /// Register a z coordinate and return its level index.
    int AddLevel(double z) {
        z_.push_back(z);
        return static_cast<int>(z_.size()) - 1;
    }

    int LastLevel() const { return static_cast<int>(z_.size()) - 1; }

    /// Vertex at an exact integer lateral position and height level.
    int Vertex(int ix, int iy, int iz) {
        const Key key{ix, iy, iz};
        const std::map<Key, int>::const_iterator it = index_.find(key);
        if (it != index_.end()) { return it->second; }

        const int id = mesh_.AddVertex(static_cast<real_t>(ix) / scale_x_,
                                       static_cast<real_t>(iy) / scale_y_,
                                       static_cast<real_t>(z_[iz]));
        index_[key] = id;
        return id;
    }

    void SetLateralScale(int scale_x, int scale_y) {
        scale_x_ = scale_x;
        scale_y_ = scale_y;
    }

    void AddHex(const int v[8], int attribute) {
        mesh_.AddHex(v, attribute);
    }

    Mesh& mesh() { return mesh_; }

private:
    struct Key {
        int ix, iy, iz;
        bool operator<(const Key& o) const {
            if (ix != o.ix) { return ix < o.ix; }
            if (iy != o.iy) { return iy < o.iy; }
            return iz < o.iz;
        }
    };

    Mesh mesh_;
    std::map<Key, int> index_;
    std::vector<double> z_;
    int scale_x_ = 1;
    int scale_y_ = 1;
};

/// One plain layer: nx x ny hexahedra between two height levels.
void AddUniformLayer(BoxAssembler& box, int nx, int ny, int unit,
                     int iz_lo, int iz_hi, int attribute) {
    for (int j = 0; j < ny; j++) {
        for (int i = 0; i < nx; i++) {
            const int x0 = i * unit, x1 = (i + 1) * unit;
            const int y0 = j * unit, y1 = (j + 1) * unit;
            const int v[8] = {
                box.Vertex(x0, y0, iz_lo), box.Vertex(x1, y0, iz_lo),
                box.Vertex(x1, y1, iz_lo), box.Vertex(x0, y1, iz_lo),
                box.Vertex(x0, y0, iz_hi), box.Vertex(x1, y0, iz_hi),
                box.Vertex(x1, y1, iz_hi), box.Vertex(x0, y1, iz_hi)
            };
            box.AddHex(v, attribute);
        }
    }
}

/**
 * @brief The slab that halves the cell size in both lateral directions.
 *
 * One block per coarse cell, mirrored according to the parity of the cell's
 * indices: the copy on an odd column is the block reflected in xi, on an odd
 * row reflected in eta, and on both, both. Reflecting is what makes each
 * block's face agree with its neighbour's, so nothing has to be matched up by
 * hand.
 *
 * @param nx, ny  coarse cells; both must be even, since the mirrored copies
 *                come in pairs
 * @param unit    finest-cell units per coarse cell, so half of it is the new
 *                cell size
 * @param levels  the five height levels the slab spans, bottom first
 */
void AddDoublingSlab(BoxAssembler& box, int nx, int ny, int unit,
                     const int levels[common::kBlockLevels3D], int attribute) {
    const int half = unit / 2;

    for (int j = 0; j < ny; j++) {
        for (int i = 0; i < nx; i++) {
            const bool flip_xi = (i % 2) != 0;
            const bool flip_eta = (j % 2) != 0;

            for (int k = 0; k < common::kBlockHexes3D; k++) {
                const common::BlockHex3D& hex = common::kDoublingBlock3D[k];

                int v[8];
                for (int c = 0; c < 8; c++) {
                    int u, w, level;
                    common::BlockVertex3D(hex, c, flip_xi, flip_eta, u, w, level);
                    v[c] = box.Vertex(i * unit + u * half,
                                      j * unit + w * half,
                                      levels[level]);
                }
                box.AddHex(v, attribute);
            }
        }
    }
}

int CountDoublings(const std::vector<BoxLayer>& layers) {
    int n = 0;
    for (const BoxLayer& layer : layers) {
        if (layer.doubling) { n++; }
    }
    return n;
}

void ValidateInput(int n_xi, int n_eta, const std::vector<BoxLayer>& layers) {
    if (n_xi < 1 || n_eta < 1) { Invalid("n_xi and n_eta must be at least 1"); }
    if (layers.empty()) { Invalid("at least one layer is required"); }

    for (const BoxLayer& layer : layers) {
        if (!(layer.thickness > 0.0)) {
            Invalid("every layer needs a positive thickness");
        }
    }

    int nx = n_xi, ny = n_eta;
    for (std::size_t i = 0; i < layers.size(); i++) {
        if (!layers[i].doubling) { continue; }
        if (nx % 2 != 0 || ny % 2 != 0) {
            std::ostringstream oss;
            oss << "layer " << i << " doubles the lateral resolution, but the "
                << "counts there are " << nx << " x " << ny
                << "; a 2:1 transition consumes coarse cells in pairs, so both "
                << "must be even";
            Invalid(oss.str());
        }
        nx *= 2;
        ny *= 2;
    }
}

/// Classify a boundary face by which face of the unit box it lies on, using
/// MakeCartesian3D's numbering so the two are interchangeable.
int BoundaryAttributeOf(const Vector& centre) {
    const real_t tol = 1.0e-8;
    if (centre(2) < tol) { return 1; }        // z_min
    if (centre(2) > 1.0 - tol) { return 6; }  // z_max
    if (centre(1) < tol) { return 2; }        // y_min
    if (centre(0) > 1.0 - tol) { return 3; }  // x_max
    if (centre(1) > 1.0 - tol) { return 4; }  // y_max
    if (centre(0) < tol) { return 5; }        // x_min
    return 0;
}

}  // namespace

void ReferenceBlockTopResolution(int n_xi, int n_eta,
                             const std::vector<BoxLayer>& layers,
                             int& n_xi_top, int& n_eta_top) {
    n_xi_top = n_xi;
    n_eta_top = n_eta;
    for (const BoxLayer& layer : layers) {
        if (layer.doubling) {
            n_xi_top *= 2;
            n_eta_top *= 2;
        }
    }
}

long long ReferenceBlockElementCount(int n_xi, int n_eta,
                                 const std::vector<BoxLayer>& layers) {
    long long total = 0;
    long long nx = n_xi, ny = n_eta;
    for (const BoxLayer& layer : layers) {
        if (layer.doubling) {
            // One block of eight elements per coarse cell.
            total += nx * ny * common::kBlockHexes3D;
            nx *= 2;
            ny *= 2;
        } else {
            total += nx * ny;
        }
    }
    return total;
}

Mesh BuildLayeredBox(int n_xi, int n_eta, const std::vector<BoxLayer>& layers) {
    ValidateInput(n_xi, n_eta, layers);

    const int n_doublings = CountDoublings(layers);
    const int finest = 1 << n_doublings;

    BoxAssembler box;
    box.SetLateralScale(n_xi * finest, n_eta * finest);

    double total_thickness = 0.0;
    for (const BoxLayer& layer : layers) { total_thickness += layer.thickness; }

    int nx = n_xi, ny = n_eta;
    int unit = finest;  // finest-cell units per current cell

    double z = 0.0;
    int iz = box.AddLevel(0.0);

    for (const BoxLayer& layer : layers) {
        const double h = layer.thickness / total_thickness;

        if (!layer.doubling) {
            z += h;
            const int iz_next = box.AddLevel(z);
            AddUniformLayer(box, nx, ny, unit, iz, iz_next, layer.attribute);
            iz = iz_next;
            continue;
        }

        // One block per coarse cell, spanning five levels evenly through the
        // layer.
        int levels[common::kBlockLevels3D];
        levels[0] = iz;
        for (int k = 1; k < common::kBlockLevels3D; k++) {
            levels[k] = box.AddLevel(z + h * k / (common::kBlockLevels3D - 1.0));
        }
        z += h;
        AddDoublingSlab(box, nx, ny, unit, levels, layer.attribute);
        nx *= 2;
        ny *= 2;
        unit /= 2;
        iz = levels[common::kBlockLevels3D - 1];
    }

    Mesh& mesh = box.mesh();
    mesh.FinalizeTopology(/*generate_bdr=*/true);

    // FinalizeTopology gives every generated boundary element attribute 1;
    // recover the six faces from geometry so the result matches what
    // MakeCartesian3D would have produced.
    {
        Vector centre(3);
        for (int b = 0; b < mesh.GetNBE(); b++) {
            ElementTransformation* trans = mesh.GetBdrElementTransformation(b);
            trans->Transform(Geometries.GetCenter(trans->GetGeometryType()),
                             centre);
            const int attr = BoundaryAttributeOf(centre);
            if (attr == 0) {
                Invalid("a boundary face was generated in the interior of the "
                        "box, which means the transition slabs did not weld");
            }
            mesh.SetBdrAttribute(b, attr);
        }
    }

    mesh.Finalize(/*refine=*/false, /*fix_orientation=*/true);
    mesh.SetAttributes();

    // The assembler owns the mesh and is about to go out of scope.
    return std::move(mesh);
}

}  // namespace mesher::sphere
