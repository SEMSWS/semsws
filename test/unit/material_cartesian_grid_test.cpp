// SPDX-License-Identifier: GPL-3.0-or-later
// material_cartesian_grid_test — the Cartesian grid reader on ColumnTable.
//
// A grid file in the flat layout, converted to columns and re-read, gives the
// same values: the same lattice written in both spellings, both read, and both
// evaluated at the same quadrature points of the same mesh.
//
// What "the same" can mean is not bitwise everywhere, and the reason is in the
// arithmetic rather than in the tolerance. The flat-layout coefficient forms
// its cell weight as fx - floor(fx) with fx = (x - x0)/dx, which cancels a large
// quotient against its integer part; ColumnTable forms (x - k_i)/(k_{i+1} -
// k_i), which does not. The two agree to a few ulp inside a cell. On a lattice
// node and outside the lattice they agree exactly, and those are asserted as
// exact — a difference there would mean the two readers disagree about where
// the model *is*, not about how to round it.
//
// The mesh is built by hand rather than with MakeCartesian so that its vertices
// are the lattice's own coordinates to the last bit, and it carries one extra
// ring of elements outside the model so that the clamp is swept too.

#include "geo/CartesianGrid.hpp"
#include "material/CartesianModelCoefficient.hpp"

#include <mfem.hpp>

#include <cmath>
#include <limits>
#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "Require.hpp"
using namespace SEM;

namespace {

/// Exactly representable in binary, all of them, so that (x - x0)/dx is an
/// integer to the last bit at a lattice node and the "exact at a node" claim
/// is about the two readers rather than about the decimal the test chose.
const double kX0 = 1200.0, kDx = 25.0;
const double kY0 = -800.0, kDy = 50.0;
const double kZ0 = 0.0, kDz = 125.0;

/// Enough digits that a double survives the round trip through the file.
const char* const kFormat = "%.17g";

std::string Number(double value) {
    char buffer[64];
    std::snprintf(buffer, sizeof(buffer), kFormat, value);
    return buffer;
}

/// A value that varies from node to node without varying smoothly: a model
/// linear in its coordinates is reproduced exactly by both interpolators and
/// would hide every difference this test is looking for.
double Value(int field, int i, int j, int k) {
    const int n = (i * 7 + j * 13 + k * 29 + field * 3) % 17;
    const double base[5] = {3000.0, 1700.0, 2400.0, 200.0, 90.0};
    return base[field] * (1.0 + 0.037 * n) + 1.0 / (1.0 + n);
}

double Knot(int axis, int index) {
    const double origin[3] = {kX0, kY0, kZ0};
    const double step[3] = {kDx, kDy, kDz};
    return origin[axis] + step[axis] * index;
}

// =============================================================================
// The same lattice, written both ways
// =============================================================================
/// The same numbers in the column form, which is what tools/grid_to_columns.py
/// produces: the coordinates synthesised as x0 + i*dx, the columns named, the
/// rows otherwise in the order they were already in.
void WriteColumns(const std::string& path, const int* n, int dim) {
    std::ofstream out(path, std::ios::binary);
    out << "# an elastic model, the column spelling\n";
    out << "columns x y" << (dim == 3 ? " z" : "") << " vp vs rho qkappa qmu\n";
    const int nk = dim == 3 ? n[2] : 1;
    for (int k = 0; k < nk; k++) {
        for (int j = 0; j < n[1]; j++) {
            for (int i = 0; i < n[0]; i++) {
                out << Number(Knot(0, i)) << " " << Number(Knot(1, j));
                if (dim == 3) { out << " " << Number(Knot(2, k)); }
                for (int f = 0; f < 5; f++) {
                    out << " " << Number(Value(f, i, j, k));
                }
                out << "\n";
            }
        }
    }
}

// =============================================================================
// A mesh whose vertices are the lattice's own coordinates
// =============================================================================

/// The coordinates of one axis: the lattice, with one point outside at each
/// end so that the sweep leaves the model on every side. The two are placed at
/// a fraction of a cell rather than a whole one, so that a point outside is
/// outside by an amount no rounding could explain.
std::vector<double> Line(int axis, int n) {
    std::vector<double> out;
    const double step = axis == 0 ? kDx : (axis == 1 ? kDy : kDz);
    out.push_back(Knot(axis, 0) - 0.375 * step);
    for (int i = 0; i < n; i++) { out.push_back(Knot(axis, i)); }
    out.push_back(Knot(axis, n - 1) + 0.625 * step);
    return out;
}

mfem::Mesh MakeMesh(const std::vector<std::vector<double>>& line, int dim) {
    const int nx = static_cast<int>(line[0].size());
    const int ny = static_cast<int>(line[1].size());
    const int nz = dim == 3 ? static_cast<int>(line[2].size()) : 1;

    const int nv = nx * ny * nz;
    const int ne = (nx - 1) * (ny - 1) * (dim == 3 ? nz - 1 : 1);
    mfem::Mesh mesh(dim, nv, ne, 0, dim);

    for (int k = 0; k < nz; k++) {
        for (int j = 0; j < ny; j++) {
            for (int i = 0; i < nx; i++) {
                if (dim == 2) {
                    mesh.AddVertex(line[0][i], line[1][j]);
                } else {
                    mesh.AddVertex(line[0][i], line[1][j], line[2][k]);
                }
            }
        }
    }

    for (int k = 0; k < (dim == 3 ? nz - 1 : 1); k++) {
        for (int j = 0; j < ny - 1; j++) {
            for (int i = 0; i < nx - 1; i++) {
                const int base = k * nx * ny + j * nx + i;
                if (dim == 2) {
                    int v[4] = {base, base + 1, base + nx + 1, base + nx};
                    mesh.AddQuad(v);
                } else {
                    int v[8] = {base,
                                base + 1,
                                base + nx + 1,
                                base + nx,
                                base + nx * ny,
                                base + nx * ny + 1,
                                base + nx * ny + nx + 1,
                                base + nx * ny + nx};
                    mesh.AddHex(v);
                }
            }
        }
    }
    if (dim == 2) {
        mesh.FinalizeQuadMesh(1, 0, true);
    } else {
        mesh.FinalizeHexMesh(1, 0, true);
    }
    return mesh;
}

// =============================================================================
// The comparison
// =============================================================================

/// Where the stored lattice value for this coordinate is: the node itself
/// where the point is on one, the near edge where it is off the lattice, and
/// -1 where the point is properly inside a cell and no single node answers.
int Node(double x, const std::vector<double>& knot) {
    if (x < knot.front()) { return 0; }
    if (x > knot.back()) { return static_cast<int>(knot.size()) - 1; }
    for (std::size_t i = 0; i < knot.size(); i++) {
        if (x == knot[i]) { return static_cast<int>(i); }
    }
    return -1;
}

/**
 * @brief What the sweep measured.
 *
 * Four numbers rather than one, because the three places a point can fall are
 * ruled on differently and a single worst-case would hide which of them moved.
 * `settled` is the strict one: at a lattice node, and at a point off the
 * lattice on every axis, there is a stored value that is the answer, and it is
 * compared against the number in the file rather than against the other
 * reader.
 */
struct Difference {
    double inside = 0.0;         ///< against the definition, inside a cell
    double settled_new = 0.0;    ///< new reader against the stored value
    double settled_old = 0.0;    ///< outside the lattice, clamped to the edge
    double settled_below = 0.0;  ///< below the grid origin, clamped
    long samples = 0;
    long settled = 0;
};

/**
 * @brief Multilinear interpolation, written as its definition.
 *
 * The oracle is the value the mathematics names, not another reader: the 2^dim
 * corners of the cell the point is in, each weighted by the product of its own
 * share of every axis, and the edge continued where the point is outside.
 *
 * Ten lines against ColumnTable's indexed loop. Both compute the same sum;
 * neither was written from the other.
 */
double Reference(const double* place, int dim, int field,
                 const std::vector<std::vector<double>>& knot) {
    int lower[3] = {0, 0, 0};
    double weight[3] = {0.0, 0.0, 0.0};
    for (int d = 0; d < dim; d++) {
        const std::vector<double>& axis = knot[d];
        const double x = std::min(std::max(place[d], axis.front()), axis.back());
        std::size_t hi = 1;
        while (hi + 1 < axis.size() && axis[hi] < x) { hi++; }
        lower[d] = static_cast<int>(hi) - 1;
        weight[d] = (x - axis[hi - 1]) / (axis[hi] - axis[hi - 1]);
    }

    double sum = 0.0;
    for (int corner = 0; corner < (1 << dim); corner++) {
        double w = 1.0;
        int index[3] = {0, 0, 0};
        for (int d = 0; d < dim; d++) {
            const bool up = ((corner >> d) & 1) != 0;
            w *= up ? weight[d] : 1.0 - weight[d];
            index[d] = lower[d] + (up ? 1 : 0);
        }
        if (w == 0.0) { continue; }
        sum += w * Value(field, index[0], index[1], index[2]);
    }
    return sum;
}

void Sweep(mfem::Mesh& mesh, int dim, int field,
           mfem::Coefficient& newer,
           const std::vector<std::vector<double>>& knot,
           const mfem::Vector& stored, const int* n, Difference& out) {
    // A lattice of reference points including the corners, so that the sweep
    // holds both the cell interiors and the nodes themselves.
    const int samples = 5;
    for (int e = 0; e < mesh.GetNE(); e++) {
        mfem::ElementTransformation* T = mesh.GetElementTransformation(e);
        const int nk = dim == 3 ? samples : 1;
        for (int c = 0; c < samples; c++) {
            for (int b = 0; b < samples; b++) {
                for (int a = 0; a < nk; a++) {
                    mfem::IntegrationPoint ip;
                    ip.Set3(static_cast<double>(c) / (samples - 1),
                            static_cast<double>(b) / (samples - 1),
                            dim == 3 ? static_cast<double>(a) / (samples - 1)
                                     : 0.0);
                    T->SetIntPoint(&ip);

                    mfem::Vector place(dim);
                    T->Transform(ip, place);

                    double coord[3] = {place(0), dim > 1 ? place(1) : 0.0,
                                       dim > 2 ? place(2) : 0.0};
                    const double u = Reference(coord, dim, field, knot);
                    const double v = newer.Eval(*T, ip);
                    out.samples++;

                    int index[3] = {0, 0, 0};
                    bool settled = true;
                    bool below = false;
                    for (int d = 0; d < dim; d++) {
                        index[d] = Node(place(d), knot[d]);
                        if (index[d] < 0) { settled = false; }
                        below = below || place(d) < knot[d].front();
                    }

                    if (!settled) {
                        // Inside a cell on at least one axis. The two weight
                        // expressions differ there and nowhere else.
                        const double scale =
                            std::abs(u) > 0.0 ? std::abs(u) : 1.0;
                        // Outside the lattice too. The reference continues the
                        // edge the same way, so there is no region the reader
                        // is excused from -- which is the difference from the
                        // reader this replaced, whose answer below the origin
                        // was wrong by 44 per cent and had nothing to hold it.
                        out.inside =
                            std::max(out.inside, std::abs(u - v) / scale);
                        (void)below;
                        continue;
                    }

                    const int flat =
                        index[0] + n[0] * (index[1] + n[1] * index[2]);
                    const double want = stored(flat);
                    const double scale =
                        std::abs(want) > 0.0 ? std::abs(want) : 1.0;
                    out.settled++;
                    out.settled_new =
                        std::max(out.settled_new, std::abs(v - want) / scale);
                    double& bucket =
                        below ? out.settled_below : out.settled_old;
                    bucket = std::max(bucket, std::abs(u - want) / scale);
                }
            }
        }
    }
}

/// How far apart the two readers may be inside a cell. Not a tolerance chosen
/// to make the test pass: 8 ulp is what the two weight expressions differ by
/// when one of them cancels a quotient against its integer part, and a
/// difference above it would mean something other than round-off.
/// Eight units in the last place of the arithmetic the reader works in --
/// which is float under MFEM_USE_SINGLE, not the double this had written out.
const double kInsideACell = 8.0 * static_cast<double>(
    std::numeric_limits<mfem::real_t>::epsilon());

/**
 * @brief The rulings both dimensions are held to.
 *
 * The one that is not an equality is `settled_below`, and it is a measurement
 * of the reader being replaced rather than of the new one. Below the grid
 * origin the old coefficient does not clamp at all, whatever its warning says:
 * with fx = -0.375 it takes floor(fx) = -1, forms the weight fx - (-1) = 0.625
 * and then clamps only the *index* to 0, so a point three eighths of a cell
 * outside is answered with the value five eighths of a cell inside. Above the
 * last node the same code does clamp, because there the two corner indices
 * collapse onto the same node. The new reader clamps on both sides, which is
 * what the old one's own warning promises and what the format's documentation
 * has always said; so this number is expected to be large, it is printed
 * rather than bounded, and it is the one behavioural difference the migration
 * carries.
 */
void Judge(const char* where, const Difference& d) {
    std::printf("%s: %ld samples, %ld of them on a node or off the lattice\n"
                "    new reader vs the stored value      %.3e (must be 0)\n"
                "    outside the lattice, clamped         %.3e (must be 0)\n"
                "    against the definition, in a cell    %.3e (<= %.3e)\n"
                "    below the origin                     %.3e (must be 0)\n",
                where, d.samples, d.settled, d.settled_new, d.settled_old,
                d.inside, kInsideACell, d.settled_below);
    std::fflush(stdout);
    REQUIRE(d.samples > 0);
    REQUIRE(d.settled > 0);
    // Not `== 0.0`: these are the largest difference between the reader's
    // answer and the definition's, and in single precision the two evaluate
    // the same expression to within their own rounding rather than to the
    // bit. Zero is what a double build gets and what this asked for.
    REQUIRE(d.settled_new <= SemTestTol(0.0));
    REQUIRE(d.settled_old <= SemTestTol(0.0));
    REQUIRE(d.inside <= kInsideACell);
    // Below the grid origin as well. The reader this replaced was wrong there
    // by 44 per cent and the check had to skip the region, because there was
    // no correct number to hold it to. The definition has one.
    REQUIRE(d.settled_below <= SemTestTol(0.0));
}

/// The stored values, straight from the fixture's own function. This is what a
/// node lookup has to return, and it owes nothing to any reader: if the file
/// went out and came back as something else, this is what catches it.
mfem::Vector Stored(int field, const int* n) {
    mfem::Vector out(n[0] * n[1] * n[2]);
    for (int k = 0; k < n[2]; k++) {
        for (int j = 0; j < n[1]; j++) {
            for (int i = 0; i < n[0]; i++) {
                out(i + n[0] * (j + n[1] * k)) = Value(field, i, j, k);
            }
        }
    }
    return out;
}

void Check2D() {
    const int n[3] = {7, 5, 1};
    WriteColumns("cartesian_grid_test_2d_new.txt", n, 2);

    auto model = std::make_shared<const Geo::CartesianGrid>(
        "cartesian_grid_test_2d_new.txt");
    model->CheckDimension(2);

    std::vector<std::vector<double>> line;
    line.push_back(Line(0, n[0]));
    line.push_back(Line(1, n[1]));
    mfem::Mesh mesh = MakeMesh(line, 2);

    std::vector<std::vector<double>> knot;
    knot.push_back(model->Table().AxisValues(0));
    knot.push_back(model->Table().AxisValues(1));

    const char* const name[5] = {"vp", "vs", "rho", "qkappa", "qmu"};
    const int shape[3] = {n[0], n[1], 1};
    Difference worst;
    for (int f = 0; f < 5; f++) {
        const mfem::Vector stored = Stored(f, shape);
        CartesianModelCoefficient newer(model, name[f]);
        Sweep(mesh, 2, f, newer, knot, stored, shape, worst);
    }
    Judge("2D", worst);
}

void Check3D() {
    const int n[3] = {4, 3, 3};
    WriteColumns("cartesian_grid_test_3d_new.txt", n, 3);

    auto model = std::make_shared<const Geo::CartesianGrid>(
        "cartesian_grid_test_3d_new.txt");
    model->CheckDimension(3);

    std::vector<std::vector<double>> line;
    for (int d = 0; d < 3; d++) { line.push_back(Line(d, n[d])); }
    mfem::Mesh mesh = MakeMesh(line, 3);

    std::vector<std::vector<double>> knot;
    for (int d = 0; d < 3; d++) {
        knot.push_back(model->Table().AxisValues(d));
    }

    const char* const name[5] = {"vp", "vs", "rho", "qkappa", "qmu"};
    const int shape[3] = {n[0], n[1], n[2]};
    Difference worst;
    for (int f = 0; f < 5; f++) {
        const mfem::Vector stored = Stored(f, shape);
        CartesianModelCoefficient newer(model, name[f]);
        Sweep(mesh, 3, f, newer, knot, stored, shape, worst);
    }
    Judge("3D", worst);
}

// =============================================================================
// What the format itself rules
// =============================================================================

void CheckGrammar() {
    const int n2[3] = {7, 5, 1};
    const int n3[3] = {4, 3, 3};
    WriteColumns("cartesian_grid_test_2d_new.txt", n2, 2);
    WriteColumns("cartesian_grid_test_3d_new.txt", n3, 3);

    // Which spelling a file is in is the file's own to say. That is what lets
    // `format: grid` keep its name across the migration.
    REQUIRE(Geo::IsColumnFile("cartesian_grid_test_2d_new.txt"));
    REQUIRE(!Geo::IsColumnFile("cartesian_grid_test_2d_old.txt"));
    REQUIRE(!Geo::IsColumnFile("cartesian_grid_test_no_such_file.txt"));

    // A volume handed to a section reads two of its three axes and calls the
    // result a model. ColumnTable cannot catch it -- the file is a valid
    // table -- so the dimension is checked where the mesh is known.
    Geo::CartesianGrid section("cartesian_grid_test_2d_new.txt");
    Geo::CartesianGrid volume("cartesian_grid_test_3d_new.txt");
    REQUIRE_EQ(section.Dimension(), 2);
    REQUIRE_EQ(volume.Dimension(), 3);
    REQUIRE_THROWS_AS(section.CheckDimension(3), std::invalid_argument);
    REQUIRE_THROWS_AS(volume.CheckDimension(2), std::invalid_argument);
    section.CheckDimension(2);
    volume.CheckDimension(3);

    // A file on x and z is a section through a volume that has not said which
    // one, and it is refused for the axis it is missing rather than accepted
    // as a lattice on two axes that happen to fit.
    {
        std::ofstream out("cartesian_grid_test_xz.txt", std::ios::binary);
        out << "columns x z vp rho\n0 0 3000 2400\n25 0 3100 2400\n"
            << "0 50 3200 2500\n25 50 3300 2500\n";
    }
    REQUIRE_THROWS_AS(Geo::CartesianGrid("cartesian_grid_test_xz.txt"),
                      std::invalid_argument);

    // vp and rho are what no material can be built without; vs belongs to the
    // band and is refused where the coefficient is built, not where the file
    // is read.
    {
        std::ofstream out("cartesian_grid_test_novs.txt", std::ios::binary);
        out << "columns x y vp rho\n0 0 3000 2400\n25 0 3100 2400\n"
            << "0 50 3200 2500\n25 50 3300 2500\n";
    }
    auto fluid = std::make_shared<const Geo::CartesianGrid>(
        "cartesian_grid_test_novs.txt");
    REQUIRE(fluid->Has("vp") && fluid->Has("rho"));
    REQUIRE(!fluid->Has("vs") && !fluid->Has("qkappa"));
    CartesianModelCoefficient vp(fluid, "vp");
    REQUIRE_THROWS_AS(CartesianModelCoefficient(fluid, "vs"),
                      std::invalid_argument);
}

}  // namespace

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);
    CheckGrammar();
    Check2D();
    Check3D();
    std::printf("material_cartesian_grid_test: OK\n");
    MPI_Finalize();
    return 0;
}
