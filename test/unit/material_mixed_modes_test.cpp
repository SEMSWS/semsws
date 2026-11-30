// SPDX-License-Identifier: GPL-3.0-or-later
// material_mixed_modes_test — three sub-modes under one format, on one mesh.
//
// `by_attribute_mixed` is one of the five formats the loader dispatches on, and
// the only one that dispatches again inside itself: every attribute names its
// own mode, `constant` or `grid` or `adios2`, and the builder walks the mesh
// choosing a branch per element. Nothing in this tree exercised it — no unit
// test, no example config, no regression run — so all three branches and the
// switch between them were carried on nothing but the fact that they compile.
//
// What is easy to get wrong here is not the arithmetic of any one branch; the
// grid interpolator has its own test next door and `constant` is two
// multiplications. It is the bookkeeping between them: which element gets which
// entry, and which point of that element gets which value. The `adios2` branch
// slices a flat array at `e * ngll * ngll` with the *global* element index, so
// an off-by-one band there hands one attribute another's material and nothing
// downstream can tell; the `grid` branch evaluates a coefficient at a
// transformation it has to set the integration point on itself, so a wrong
// point index gives a plausible number from the right model at the wrong place.
// Neither failure changes a run's shape. Both change its answer.
//
// So the mesh here has three bands, one per mode, and the checks are all of the
// form "this value, at this quadrature point, of this element". The oracle for
// the grid band is analytic rather than interpolated: the fixture's model is
// bilinear in x and y, which multilinear interpolation on any lattice
// reproduces exactly, so the expected value is the formula evaluated at the
// physical point and the comparison is to round-off rather than to a tolerance
// chosen to fit. The constant band is compared to its own two numbers exactly,
// and the adios2 band to a pattern that is a different number in every element
// and at every point within one, so a slice off by an element or an index
// transposed between i and j both show up as a value from somewhere else.
//
// The last check is the refusal: a mesh attribute the config does not name.
// That path ends in MFEM_VERIFY, which aborts rather than throws in this build,
// so it is run in a child process — the test re-executes itself before MPI is
// up, and asserts both that the child died and that it said which attribute it
// died over. An abort with the wrong number in it would leave a user hunting
// the wrong band of their mesh.

#include "geo/CartesianGrid.hpp"
#include "material/MaterialField.hpp"
#include "material/MaterialUtils.hpp"
#include "material/isotropic/IsotropicInput.hpp"
#include "material/isotropic_acoustic/IsotropicAcousticMaterial.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"

#include <mfem.hpp>

#include <sys/wait.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "Require.hpp"
using namespace SEM;
using namespace mfem;

namespace {

constexpr int kOrder = 2;             ///< 3 GLL points per direction
constexpr int kNgll = kOrder + 1;

/// The mesh: 6 x 2 quads over a 600 m x 200 m box, two elements to a band.
constexpr int kNx = 6, kNy = 2;
constexpr double kLx = 600.0, kLy = 200.0;
constexpr double kBand = kLx / 3.0;   ///< 200 m, so the bands are 2x2 elements

/// Which mode each band takes. Attribute 1 reads a grid, 2 is a constant, 3 is
/// pre-computed GLL data; adjacent so that a branch reaching past its own band
/// lands in a neighbour that is checked.
constexpr int kGridAttribute = 1;
constexpr int kConstantAttribute = 2;
constexpr int kAdios2Attribute = 3;

/// The constant band's own numbers, and nothing the other two produce.
constexpr double kConstVp = 4500.0, kConstVs = 2600.0, kConstRho = 2800.0;

const char* const kGridFile = "material_mixed_modes_grid.txt";
const char* const kRefusalLog = "material_mixed_modes_refusal.log";
const char* const kRefusalFlag = "--child-unnamed-attribute";

// =============================================================================
// The fixture model
// =============================================================================

/**
 * @brief The grid band's model: bilinear in x and y, and so its own oracle.
 *
 * Multilinear interpolation reproduces a + bx + cy + dxy exactly on any
 * lattice, so this function is both what the file stores at its nodes and what
 * the coefficient must return between them. A model that varied any faster
 * would make the test a check on the interpolator, which is next door in
 * material_cartesian_grid_test; what is being checked here is that the value
 * arrives at all, and arrives at the right point.
 *
 * The xy term matters: without it the field is linear along each axis and a
 * builder that evaluated at the element centre instead of the quadrature point
 * would still pass on average.
 */
double GridVp(double x, double y) {
    return 3000.0 + 1.5 * x + 0.75 * y + 0.004 * x * y;
}
double GridVs(double x, double y) {
    return 1700.0 + 0.6 * x + 0.35 * y + 0.002 * x * y;
}
double GridRho(double x, double y) {
    return 2100.0 + 0.4 * x + 0.2 * y + 0.001 * x * y;
}

/**
 * @brief The adios2 band's model: a value per element and per point in it.
 *
 * `e` is the global element index, which is the index the branch slices on, and
 * `i`, `j` are the GLL indices within the element. Every combination gives a
 * different number, so a slice taken at the wrong element, or an i read as a j,
 * lands on a value that belongs somewhere else and the comparison sees it.
 */
double FieldValue(int field, int e, int j, int i) {
    const double base[3] = {5200.0, 2950.0, 2450.0};
    return base[field] + 11.0 * e + 3.0 * j + 1.0 * i + 0.5 * field;
}

/// The columns spelling, which is the only grid spelling this tree reads.
/// The lattice is coarser than the mesh and its nodes do not fall on element
/// boundaries, so the quadrature points land inside cells rather than on nodes.
void WriteGridFile(const std::string& path) {
    const double x0 = -50.0, dx = 90.0;
    const double y0 = -30.0, dy = 130.0;
    const int nx = 9, ny = 3;
    std::ofstream out(path, std::ios::binary);
    out << "# material_mixed_modes_test: the grid band's model\n";
    out << "columns x y vp vs rho\n";
    out.precision(17);
    for (int j = 0; j < ny; j++) {
        for (int i = 0; i < nx; i++) {
            const double x = x0 + dx * i;
            const double y = y0 + dy * j;
            out << x << " " << y << " " << GridVp(x, y) << " "
                << GridVs(x, y) << " " << GridRho(x, y) << "\n";
        }
    }
}

// =============================================================================
// The mesh
// =============================================================================

/// Three bands across x, each two elements wide, each one attribute.
Mesh MakeThreeBandMesh() {
    Mesh mesh = Mesh::MakeCartesian2D(kNx, kNy, Element::QUADRILATERAL, false,
                                      kLx, kLy);
    for (int e = 0; e < mesh.GetNE(); e++) {
        Vector centre(2);
        mesh.GetElementCenter(e, centre);
        const int band = static_cast<int>(centre(0) / kBand);
        mesh.SetAttribute(e, band + 1);
    }
    mesh.SetAttributes();
    return mesh;
}

/// The bands a `by_attribute_mixed` config would produce, spelled the way
/// LoadIsotropicInput spells them.
std::vector<IsotropicBand> MakeEntries(
    const std::shared_ptr<const Geo::CartesianGrid>& grid,
    const std::shared_ptr<MaterialField>& vp,
    const std::shared_ptr<MaterialField>& vs,
    const std::shared_ptr<MaterialField>& rho) {
    std::vector<IsotropicBand> entries;

    IsotropicBand from_grid;
    from_grid.attribute = kGridAttribute;
    from_grid.mode = "grid";
    from_grid.cartesian_grid = grid;
    entries.push_back(from_grid);

    IsotropicBand constant;
    constant.attribute = kConstantAttribute;
    constant.mode = "constant";
    constant.vp = kConstVp;
    constant.vs = kConstVs;
    constant.rho = kConstRho;
    entries.push_back(constant);

    if (vp) {
        IsotropicBand precomputed;
        precomputed.attribute = kAdios2Attribute;
        precomputed.mode = "adios2";
        precomputed.adios2_vp = vp;
        precomputed.adios2_vs = vs;
        precomputed.adios2_rho = rho;
        entries.push_back(precomputed);
    }

    return entries;
}

/// The pre-computed GLL data the adios2 branch would have read from a .bp file,
/// built here instead so the test owns the numbers rather than a reader.
std::shared_ptr<MaterialField> MakeField(int field, int ne) {
    auto out = std::make_shared<MaterialField>(ne, kNgll, kNgll);
    for (int e = 0; e < ne; e++) {
        for (int j = 0; j < kNgll; j++) {
            for (int i = 0; i < kNgll; i++) {
                (*out)(e, j, i) = FieldValue(field, e, j, i);
            }
        }
    }
    return out;
}

// =============================================================================
// The build
// =============================================================================

struct Built {
    std::unique_ptr<ParMesh> mesh;
    std::unique_ptr<H1_FECollection> fec;
    std::unique_ptr<ParFiniteElementSpace> fes;
    const IntegrationRule* ir = nullptr;
};

/// The GLL rule the solver integrates on, held once: IntegrationRules owns its
/// rules and must outlive every reference handed out of here.
const IntegrationRule& GllRule() {
    static IntegrationRules gll(0, Quadrature1D::GaussLobatto);
    return gll.Get(Geometry::SQUARE, 2 * kNgll - 3);
}

/// Mesh, space and rule, on the GLL points the solver itself integrates on.
Built MakeSpace() {
    Built out;
    Mesh serial = MakeThreeBandMesh();
    out.mesh = std::make_unique<ParMesh>(MPI_COMM_WORLD, serial);
    out.fec = std::make_unique<H1_FECollection>(kOrder, 2,
                                                mfem::BasisType::GaussLobatto);
    out.fes = std::make_unique<ParFiniteElementSpace>(out.mesh.get(),
                                                      out.fec.get(), 1,
                                                      Ordering::byNODES);
    out.ir = &GllRule();
    REQUIRE_EQ(out.ir->GetNPoints(), kNgll * kNgll);
    return out;
}

/// Where quadrature point (i, j) of element e is, in the mesh's coordinates.
void PointOf(ParFiniteElementSpace& fes, const IntegrationRule& ir, int e,
             int j, int i, Vector& place) {
    ElementTransformation* Tr = fes.GetElementTransformation(e);
    const IntegrationPoint& ip = ir.IntPoint(j * kNgll + i);
    Tr->SetIntPoint(&ip);
    Tr->Transform(ip, place);
}

/**
 * @brief Three bands, three modes, one build.
 *
 * Each band is walked point by point against the model its entry named, and
 * the two facts that matter are checked together: that the band's own values
 * arrived, and that no other band's did. The grid band is also required to
 * vary, because a constant across it is exactly what a builder that fell
 * through to the `constant` branch would produce and every other assertion
 * here would still hold if vp, vs and rho were the entry's defaults of zero.
 */
void TestEachModeReachesItsOwnBand() {
    Built built = MakeSpace();
    ParFiniteElementSpace& fes = *built.fes;
    const IntegrationRule& ir = *built.ir;
    const int ne = fes.GetNE();

    WriteGridFile(kGridFile);
    auto grid = std::make_shared<const Geo::CartesianGrid>(kGridFile);
    grid->CheckDimension(2);

    IsotropicInput data;
    data.bands =
        MakeEntries(grid, MakeField(0, ne), MakeField(1, ne), MakeField(2, ne));

    std::unique_ptr<IsotropicElasticMaterial> material =
        BuildIsotropicMaterial<IsotropicElasticMaterial>(data, fes, ir);
    REQUIRE(material != nullptr);

    const MaterialField& lambda = material->Lambda();
    const MaterialField& mu = material->Mu();
    const MaterialField& rho = material->Rho();

    int seen[4] = {0, 0, 0, 0};
    // real_t, not double: these are compared against field values, and in a
    // single-precision build real_t is float, which leaves std::min/max with
    // no matching overload against a double.
    real_t grid_rho_lo = 1.0e30, grid_rho_hi = -1.0e30;
    double worst_grid = 0.0, worst_field = 0.0;

    for (int e = 0; e < ne; e++) {
        const int attribute = fes.GetMesh()->GetAttribute(e);
        REQUIRE(attribute >= 1 && attribute <= 3);
        seen[attribute]++;

        for (int j = 0; j < kNgll; j++) {
            for (int i = 0; i < kNgll; i++) {
                double want_vp = 0.0, want_vs = 0.0, want_rho = 0.0;

                if (attribute == kGridAttribute) {
                    Vector place(2);
                    PointOf(fes, ir, e, j, i, place);
                    want_vp = GridVp(place(0), place(1));
                    want_vs = GridVs(place(0), place(1));
                    want_rho = GridRho(place(0), place(1));
                    grid_rho_lo = std::min(grid_rho_lo, rho(e, j, i));
                    grid_rho_hi = std::max(grid_rho_hi, rho(e, j, i));
                } else if (attribute == kConstantAttribute) {
                    want_vp = kConstVp;
                    want_vs = kConstVs;
                    want_rho = kConstRho;
                } else {
                    want_vp = FieldValue(0, e, j, i);
                    want_vs = FieldValue(1, e, j, i);
                    want_rho = FieldValue(2, e, j, i);
                }

                const double want_mu = want_rho * want_vs * want_vs;
                const double want_lambda =
                    want_rho * want_vp * want_vp - 2.0 * want_mu;

                if (attribute == kConstantAttribute) {
                    // Its own two numbers, carried through unchanged: the
                    // constant branch does no interpolation, so anything but
                    // equality here is another branch having written this
                    // element.
                    // Equality is the point -- see above -- but it is
                    // equality of what was stored, and mu and lambda are
                    // formed from vs and rho rather than copied. In single
                    // that arithmetic and the arithmetic here agree to their
                    // rounding, not to the bit. rho is copied and stays exact.
                    REQUIRE(rho(e, j, i) == want_rho);
                    REQUIRE_REL(mu(e, j, i), want_mu, SemTestTol(0.0));
                    REQUIRE_REL(lambda(e, j, i), want_lambda, SemTestTol(0.0));
                    continue;
                }

                double& worst =
                    attribute == kGridAttribute ? worst_grid : worst_field;
                worst = std::max(
                    worst, std::fabs(rho(e, j, i) - want_rho) / want_rho);
                worst = std::max(worst,
                                 std::fabs(mu(e, j, i) - want_mu) / want_mu);
                worst = std::max(
                    worst,
                    std::fabs(lambda(e, j, i) - want_lambda) /
                        std::fabs(want_lambda));
            }
        }
    }

    std::printf("bands: %d grid, %d constant, %d adios2 elements\n",
                seen[kGridAttribute], seen[kConstantAttribute],
                seen[kAdios2Attribute]);
    std::printf("worst relative error: grid %.3e, adios2 %.3e\n", worst_grid,
                worst_field);
    std::printf("grid band rho: %.4f .. %.4f\n",
                static_cast<double>(grid_rho_lo),
                static_cast<double>(grid_rho_hi));
    std::fflush(stdout);

    REQUIRE_EQ(seen[kGridAttribute], 4);
    REQUIRE_EQ(seen[kConstantAttribute], 4);
    REQUIRE_EQ(seen[kAdios2Attribute], 4);

    // The bilinear model is reproduced by the interpolation exactly, so what
    // is left is the arithmetic of forming it: a handful of ulp.
    REQUIRE(worst_grid < SemTestTol(1.0e-12));
    // Nothing is interpolated on the adios2 path at all; the moduli are formed
    // from the stored values and nothing else.
    REQUIRE(worst_field < SemTestTol(1.0e-14));

    // And the grid band varies, so the values came from the model rather than
    // from a fallback that would have made the mode indistinguishable from
    // `constant` -- or from the entry's unset defaults, which are zero.
    REQUIRE(grid_rho_hi - grid_rho_lo > 50.0);
    REQUIRE(grid_rho_lo > 1000.0);
}

/**
 * @brief One band swapped, the others unmoved.
 *
 * The bookkeeping question the first test cannot answer: whether a band's
 * values are its own entry's, or whether the builder is writing them in an
 * order that happens to line up. The grid band is rebuilt as a constant and
 * nothing else in the config changes; if the two neighbours come back bit for
 * bit as they were, each element read the entry for its own attribute.
 */
void TestChangingOneBandLeavesTheOthersAlone() {
    Built built = MakeSpace();
    ParFiniteElementSpace& fes = *built.fes;
    const IntegrationRule& ir = *built.ir;
    const int ne = fes.GetNE();

    WriteGridFile(kGridFile);
    auto grid = std::make_shared<const Geo::CartesianGrid>(kGridFile);
    auto vp = MakeField(0, ne), vs = MakeField(1, ne), rho_f = MakeField(2, ne);

    IsotropicInput before;
    before.bands = MakeEntries(grid, vp, vs, rho_f);
    std::unique_ptr<IsotropicElasticMaterial> first =
        BuildIsotropicMaterial<IsotropicElasticMaterial>(before, fes, ir);

    IsotropicInput after;
    std::vector<IsotropicBand> entries =
        MakeEntries(grid, vp, vs, rho_f);
    entries[0].mode = "constant";
    entries[0].cartesian_grid = nullptr;
    entries[0].vp = 3300.0;
    entries[0].vs = 1900.0;
    entries[0].rho = 2050.0;
    after.bands = entries;
    std::unique_ptr<IsotropicElasticMaterial> second =
        BuildIsotropicMaterial<IsotropicElasticMaterial>(after, fes, ir);

    int moved = 0, held = 0;
    for (int e = 0; e < ne; e++) {
        const int attribute = fes.GetMesh()->GetAttribute(e);
        for (int j = 0; j < kNgll; j++) {
            for (int i = 0; i < kNgll; i++) {
                if (attribute == kGridAttribute) {
                    REQUIRE(second->Rho()(e, j, i) == 2050.0);
                    REQUIRE(second->Rho()(e, j, i) != first->Rho()(e, j, i));
                    moved++;
                } else {
                    REQUIRE(second->Rho()(e, j, i) == first->Rho()(e, j, i));
                    REQUIRE(second->Mu()(e, j, i) == first->Mu()(e, j, i));
                    REQUIRE(second->Lambda()(e, j, i) ==
                            first->Lambda()(e, j, i));
                    held++;
                }
            }
        }
    }
    std::printf("one band re-moded: %d points changed, %d untouched\n", moved,
                held);
    std::fflush(stdout);
    REQUIRE_EQ(moved, 4 * kNgll * kNgll);
    REQUIRE_EQ(held, 8 * kNgll * kNgll);
}

// =============================================================================
// Inputs refused in this process
// =============================================================================

/// What a build refused, "" when it did not.
std::string Refusal(const IsotropicInput& data, const Built& built) {
    try {
        BuildIsotropicMaterial<IsotropicElasticMaterial>(data, *built.fes, *built.ir);
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return std::string();
}

/// A run that attenuates is given a Q by every mode, or stops: an adios2 model
/// whose 1/Q files did not reach the builder, and a grid without the columns.
void TestAnAttenuatingMaterialIsGivenItsQ() {
    Built built = MakeSpace();
    const int ne = built.fes->GetNE();
    WriteGridFile(kGridFile);
    auto grid = std::make_shared<const Geo::CartesianGrid>(kGridFile);
    const std::vector<IsotropicBand> bands =
        MakeEntries(grid, MakeField(0, ne), MakeField(1, ne), MakeField(2, ne));

    const char* missing[] = {"no `qkappa` column", "no `qkappa`",
                             "no 1/Q file for qinv_kappa"};
    REQUIRE_EQ(static_cast<int>(bands.size()), 3);
    for (int b = 0; b < 3; b++) {
        IsotropicInput data;
        data.whole = true;
        data.bands = {bands[b]};
        REQUIRE(Refusal(data, built).empty());
        data.attenuation.enabled = true;
        const std::string said = Refusal(data, built);
        std::printf("%s without Q: %s\n", bands[b].mode.c_str(), said.c_str());
        REQUIRE(said.find(missing[b]) != std::string::npos);
    }

    // One Q of the two a solid has is not its Q.
    IsotropicInput data;
    data.whole = true;
    data.bands = {bands[2]};
    data.attenuation.enabled = true;
    data.bands[0].adios2_qkappa = MakeField(0, ne);
    REQUIRE(Refusal(data, built).find("qinv_mu") != std::string::npos);
    data.bands[0].adios2_qmu = MakeField(0, ne);
    REQUIRE(Refusal(data, built).empty());
}

/// An attribute given twice is refused, whatever the modes and their order.
void TestAnAttributeGivenTwiceIsRefused() {
    Built built = MakeSpace();
    const int ne = built.fes->GetNE();
    auto grid = std::make_shared<const Geo::CartesianGrid>(kGridFile);
    const std::vector<IsotropicBand> bands =
        MakeEntries(grid, MakeField(0, ne), MakeField(1, ne), MakeField(2, ne));
    for (const IsotropicBand& again : bands) {
        IsotropicInput data;
        data.bands = bands;
        data.bands.push_back(again);
        const std::string said = Refusal(data, built);
        REQUIRE(said.find("attribute " + std::to_string(again.attribute)
                          + " is given more than once") != std::string::npos);
    }
}

// =============================================================================
// The refusal
// =============================================================================

/// The child half: the same mesh, an entry list that stops at attribute 2, and
/// a build that must not come back. Reaching the end of this function is the
/// failure -- the parent reads an exit status of zero as "no refusal".
int RunUnnamedAttributeChild() {
    int argc = 0;
    MPI_Init(&argc, nullptr);

    Built built = MakeSpace();
    WriteGridFile(kGridFile);
    auto grid = std::make_shared<const Geo::CartesianGrid>(kGridFile);

    // The mesh has three attributes. The config names two: the third band is
    // material the run was never given, and there is no value to put there.
    std::vector<IsotropicBand> entries =
        MakeEntries(grid, nullptr, nullptr, nullptr);
    REQUIRE_EQ(static_cast<int>(entries.size()), 2);

    IsotropicInput data;
    data.bands = entries;

    std::unique_ptr<IsotropicElasticMaterial> material =
        BuildIsotropicMaterial<IsotropicElasticMaterial>(data, *built.fes, *built.ir);

    std::printf("the builder returned a material for a mesh whose attribute "
                "%d was never given one\n",
                kAdios2Attribute);
    std::fflush(stdout);
    MPI_Finalize();
    return 0;
}

/**
 * @brief An attribute the mesh has and the config does not name.
 *
 * The builder refuses this with MFEM_VERIFY, and this build of MFEM has
 * exceptions off, so the refusal is an abort and cannot be caught in-process.
 * It is run as a child instead. The check is on both halves of the refusal: the
 * child must die, and its message must name attribute 3 -- an abort that said
 * only "no material defined" would send a user through every band of the mesh.
 *
 * Run before MPI_Init so the child starts in an environment with no MPI job of
 * its own to join. Being early is not enough on its own: when ctest launches
 * this test through mpirun -- which it does, because most of these binaries
 * hang on an HPC-X installation if started any other way -- the launcher's
 * variables are already in the environment and the child inherits a
 * rendezvous it was never part of. It then dies of PMIX_ERR_UNREACH instead of
 * the refusal being tested, which reads as a pass on the exit status and a
 * failure on the message. So the child is given the environment without them.
 */
void TestAnUnnamedAttributeIsRefused() {
    char self[4096];
    const ssize_t n = readlink("/proc/self/exe", self, sizeof(self) - 1);
    REQUIRE(n > 0);
    self[n] = '\0';

    // Dropped for the child only: the parent still has its own MPI_Init to do.
    static const char* kDropLauncherVars =
        "env $(env | sed -n 's/^\\(OMPI_[A-Za-z0-9_]*\\|PMIX_[A-Za-z0-9_]*"
        "\\|PRTE_[A-Za-z0-9_]*\\)=.*/-u \\1/p')";

    // And a launcher of its own after that. Stripped but unlaunched, the child
    // initialises as a singleton, and on an HPC-X installation a singleton
    // MPI_Init does not return: the child never reaches the refusal, the
    // parent waits on it, and the test hangs rather than failing.
    const char* launcher = std::getenv("SEMSWS_TEST_LAUNCHER");
    if (!launcher || !*launcher) { launcher = "mpirun"; }

    std::ostringstream command;
    command << kDropLauncherVars << " " << launcher << " -np 1 '" << self
            << "' " << kRefusalFlag << " > " << kRefusalLog << " 2>&1";
    const int status = std::system(command.str().c_str());
    REQUIRE(status != -1);

    std::ifstream log(kRefusalLog);
    std::ostringstream said;
    said << log.rdbuf();
    const std::string message = said.str();

    const bool exited_cleanly = WIFEXITED(status) && WEXITSTATUS(status) == 0;
    std::printf("child status %d (exited cleanly: %s)\n", status,
                exited_cleanly ? "yes" : "no");
    std::fflush(stdout);

    // It has to have refused. A material built here would be one whose third
    // band holds whatever the fields were allocated with.
    REQUIRE(!exited_cleanly);
    // And it has to have said which band. The number is the whole content of
    // the message.
    REQUIRE(message.find("No material defined for attribute 3")
            != std::string::npos);
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc > 1 && std::string(argv[1]) == kRefusalFlag) {
        return RunUnnamedAttributeChild();
    }

    TestAnUnnamedAttributeIsRefused();

    MPI_Init(&argc, &argv);
    TestEachModeReachesItsOwnBand();
    TestChangingOneBandLeavesTheOthersAlone();
    TestAnAttenuatingMaterialIsGivenItsQ();
    TestAnAttributeGivenTwiceIsRefused();
    std::printf("material_mixed_modes_test: OK\n");
    MPI_Finalize();
    return 0;
}
