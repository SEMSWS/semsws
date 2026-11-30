// SPDX-License-Identifier: GPL-3.0-or-later
// adios2_field_precision_test — a model .bp written by the other build reads
// back, and a variable that is in neither precision still refuses.
//
// `adios2::IO::InquireVariable` is typed. Asking for a `double` on a file that
// holds a `float` does not fail, it comes back empty — the same empty handle
// you get for a variable that is not there — and the reader reported both as
// `Variable 'data' not found`, on a file whose `bpls -la` lists
// `float data {64350}` plainly. The message sent the reader looking for a
// write that had happened.
//
// This is a routine operation here, not a corner case. The Earth Simulator
// builds are `precision=single` and this workstation's is double, so every
// model carried back from a cluster run lands on a build that cannot inquire
// its own type: `sem_viz`, `clip_field` and the rest of the gradient pipeline
// all enter through `ReadFieldBP`, and all of them stopped at that message.
//
// So this test writes the fixture by hand in the *opposite* precision to
// whatever this build's `real_t` is, rather than through `SaveFieldBP` — the
// writer can only produce `real_t`, which is exactly the file that was never
// the problem. Three things are checked, because a fix for one of them can be
// had by breaking another:
//
//   - the other precision converts on the way in, to within its own rounding;
//   - the native precision still reads bit-for-bit;
//   - a `data` in neither precision is still an error, and the message still
//     names the file so the reader is pointed at `bpls` and not at the writer.

#include "material/ADIOS2IO.hpp"
#include "material/MaterialField.hpp"

#include <adios2.h>
#include <mfem.hpp>

#include <cstdint>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

#include "Require.hpp"

using namespace SEM;
using namespace mfem;

namespace {

/// The precision this build is not. A file written by the other build holds
/// `data` in this type, and `InquireVariable<real_t>` cannot see it.
using other_t = std::conditional_t<std::is_same_v<real_t, double>,
                                   float, double>;

const int kNe = 3;
const int kNgll = 4;   // order 3

/// What the cluster would have had before it wrote anything down, in the
/// widest precision available here. Deliberately not representable in `float`
/// — 1/3 is not a binary fraction — so the rounding the tolerance below
/// allows for is rounding that actually happens.
double IdealSample(int i) { return 1.0 + static_cast<double>(i) / 3.0; }

/// One `float` rounding, relative: half a unit in the last place of a `float`
/// mantissa, 2^-24 = 5.96e-8.
///
/// That is the whole error budget of the cross-precision read, in either
/// direction, and it is the same number both ways round:
///
///   - double build (other_t = float): the fixture value is the nearest
///     `float` to the ideal, so it is already off by up to 2^-24 relative.
///     Widening it to `double` on the way in is exact and adds nothing.
///   - single build (other_t = double): the fixture holds the ideal exactly,
///     and narrowing it to `real_t = float` on the way in costs one rounding,
///     up to 2^-24 relative.
///
/// So neither direction may be allowed more than this, and neither can be
/// held to less. The read itself does no arithmetic, so there is no accumulation
/// to budget for on top.
const double kOneFloatRounding =
    0.5 * static_cast<double>(std::numeric_limits<float>::epsilon());

/// The native-precision read is a copy, not a conversion, so it is held to
/// bit-for-bit equality rather than to a tolerance.
const double kExact = 0.0;

/// Write a field .bp by hand, with `data` in whatever type is asked for.
///
/// Mirrors `SaveFieldBP`'s schema exactly — the `data` variable plus the
/// per-rank `ne_local`, and the ne_global / ngllx / nglly / (ngllz) / nprocs /
/// quantity attributes — because the point of the fixture is to be
/// a file the reader has no reason to reject for any other cause. `ngllz <= 0`
/// writes no `ngllz` attribute, which is how a 2D field is told apart from a
/// 3D one.
template <typename StoredT>
void WriteFieldBPAs(const std::string& filename,
                    const std::string& var_name,
                    const std::vector<StoredT>& values,
                    int ne_local, int ngllx, int nglly, int ngllz,
                    MPI_Comm comm,
                    const std::string& quantity) {
    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);

    const int per_elem = ngllx * nglly * (ngllz > 0 ? ngllz : 1);
    REQUIRE(static_cast<int>(values.size()) == ne_local * per_elem);

    int ne_global = 0;
    MPI_Allreduce(&ne_local, &ne_global, 1, MPI_INT, MPI_SUM, comm);

    int ne_offset = 0;
    MPI_Exscan(&ne_local, &ne_offset, 1, MPI_INT, MPI_SUM, comm);
    if (rank == 0) ne_offset = 0;   // MPI_Exscan leaves rank 0 undefined

    adios2::ADIOS adios(comm);
    adios2::IO io = adios.DeclareIO("FieldPrecisionFixtureIO");
    io.SetEngine("BP5");

    adios2::Variable<StoredT> var = io.DefineVariable<StoredT>(
        var_name,
        {static_cast<size_t>(ne_global) * per_elem},
        {static_cast<size_t>(ne_offset) * per_elem},
        {values.size()});

    io.DefineAttribute<int>("ne_global", ne_global);
    io.DefineAttribute<int>("ngllx", ngllx);
    io.DefineAttribute<int>("nglly", nglly);
    if (ngllz > 0) { io.DefineAttribute<int>("ngllz", ngllz); }
    io.DefineAttribute<int>("nprocs", nprocs);
    io.DefineAttribute<std::string>("quantity", quantity);

    adios2::Variable<int> var_ne_local = io.DefineVariable<int>(
        "ne_local",
        {static_cast<size_t>(nprocs)},
        {static_cast<size_t>(rank)},
        {1});

    adios2::Engine engine = io.Open(filename, adios2::Mode::Write);
    engine.BeginStep();
    engine.Put(var_ne_local, &ne_local);
    engine.Put(var, values.data());
    engine.EndStep();
    engine.Close();
}

/// `IdealSample` rounded into the type the fixture stores.
template <typename StoredT>
std::vector<StoredT> Fixture(int count) {
    std::vector<StoredT> v(count);
    for (int i = 0; i < count; i++) {
        v[i] = static_cast<StoredT>(IdealSample(i));
    }
    return v;
}

void TestTheOtherPrecisionIsReadAndConverted() {
    MPI_Comm comm = MPI_COMM_WORLD;
    const std::string file = "adios2_field_precision_test_other.bp";
    const int count = kNe * kNgll * kNgll;

    WriteFieldBPAs<other_t>(file, "data", Fixture<other_t>(count),
                            kNe, kNgll, kNgll, /*ngllz=*/0, comm, "vp");

    MaterialField loaded;
    try {
        loaded = LoadFieldBP(file, "data", comm, "vp");
    } catch (const std::exception& e) {
        // Where the pre-fix reader landed: `InquireVariable<real_t>` came back
        // empty and that was reported as the variable being absent. The
        // message is the evidence, so print it rather than aborting on it.
        ::sem_test::Fail(__FILE__, __LINE__, e.what());
    }

    REQUIRE_EQ(loaded.NumElements(), kNe);
    REQUIRE_EQ(loaded.NumGLLx(), kNgll);
    REQUIRE_EQ(loaded.NumGLLy(), kNgll);
    REQUIRE_EQ(loaded.Data().Size(), count);

    const real_t* d = loaded.Data().HostRead();
    for (int i = 0; i < count; i++) {
        REQUIRE_REL(d[i], IdealSample(i), kOneFloatRounding);
    }

    // The tolerance above is load-bearing and not slack: at least one value
    // does not come back equal to the ideal, so a reader that somehow produced
    // the ideals could not pass this as "within tolerance" by accident, and a
    // tolerance of zero here would be a check that cannot pass.
    bool any_rounded = false;
    for (int i = 0; i < count; i++) {
        if (static_cast<double>(d[i]) != IdealSample(i)) { any_rounded = true; }
    }
    REQUIRE(any_rounded);

    std::printf("cross-precision read: %d values stored as %zu bytes each, "
                "converted to %zu, max allowed relative error %.3e\n",
                count, sizeof(other_t), sizeof(real_t), kOneFloatRounding);
}

void TestTheOtherPrecisionIsReadAndConverted3D() {
    MPI_Comm comm = MPI_COMM_WORLD;
    const std::string file = "adios2_field_precision_test_other_3d.bp";
    const int count = kNe * kNgll * kNgll * kNgll;

    // The file that actually comes back from the cluster: a 3D sensitivity
    // kernel or model, so `ngllz` is present and `LoadFieldBP3D` is the entry
    // point. Same `ReadFieldBP` underneath, and the shape must survive the
    // conversion as well as the values.
    WriteFieldBPAs<other_t>(file, "data", Fixture<other_t>(count),
                            kNe, kNgll, kNgll, kNgll, comm, "vp");

    REQUIRE_EQ(ReadFieldNgllzBP(file, comm), kNgll);

    MaterialField3D loaded;
    try {
        loaded = LoadFieldBP3D(file, "data", comm, "vp");
    } catch (const std::exception& e) {
        ::sem_test::Fail(__FILE__, __LINE__, e.what());
    }

    REQUIRE_EQ(loaded.NumElements(), kNe);
    REQUIRE_EQ(loaded.NumGLLz(), kNgll);
    REQUIRE_EQ(loaded.Data().Size(), count);

    const real_t* d = loaded.Data().HostRead();
    for (int i = 0; i < count; i++) {
        REQUIRE_REL(d[i], IdealSample(i), kOneFloatRounding);
    }
}

void TestThisPrecisionStillReadsExactly() {
    MPI_Comm comm = MPI_COMM_WORLD;
    const std::string file = "adios2_field_precision_test_native.bp";
    const int count = kNe * kNgll * kNgll;

    // The branch that always worked, kept under test so the cross-precision
    // branch cannot be fixed by routing everything through it. A native read
    // is a memcpy, so it is held to equality: anything looser would not
    // notice the conversion path being taken here.
    const std::vector<real_t> stored = Fixture<real_t>(count);
    WriteFieldBPAs<real_t>(file, "data", stored,
                           kNe, kNgll, kNgll, /*ngllz=*/0, comm, "vp");

    MaterialField loaded = LoadFieldBP(file, "data", comm, "vp");
    REQUIRE_EQ(loaded.Data().Size(), count);

    const real_t* d = loaded.Data().HostRead();
    for (int i = 0; i < count; i++) {
        REQUIRE_NEAR(d[i], stored[i], kExact);
    }

    std::printf("native-precision read: %d values, bit-for-bit\n", count);
}

void TestNeitherPrecisionIsStillAnError() {
    MPI_Comm comm = MPI_COMM_WORLD;
    const std::string file = "adios2_field_precision_test_int32.bp";
    const int count = kNe * kNgll * kNgll;

    // `data` as int32: not this build's `real_t`, not the other build's
    // either. Accepting the other precision must not turn a genuinely
    // unreadable file into silence or into a field of zeros -- a model is the
    // one input nothing downstream can sanity-check.
    std::vector<std::int32_t> ints(count);
    for (int i = 0; i < count; i++) { ints[i] = i; }
    WriteFieldBPAs<std::int32_t>(file, "data", ints,
                                 kNe, kNgll, kNgll, /*ngllz=*/0, comm, "vp");

    REQUIRE_THROWS_AS(LoadFieldBP(file, "data", comm, "vp"),
                      std::runtime_error);

    // And it has to say which file, because the reader's next move is `bpls`
    // on that file. The pre-fix message named the variable and the file and
    // was still wrong about what was missing; naming neither would be worse.
    bool threw = false;
    try {
        LoadFieldBP(file, "data", comm, "vp");
    } catch (const std::runtime_error& e) {
        threw = true;
        const std::string what = e.what();
        REQUIRE(what.find(file) != std::string::npos);
        std::printf("neither precision: %s\n", what.c_str());
    }
    REQUIRE(threw);
}

}  // namespace

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    Hypre::Init();

    TestTheOtherPrecisionIsReadAndConverted();
    TestTheOtherPrecisionIsReadAndConverted3D();
    TestThisPrecisionStillReadsExactly();
    TestNeitherPrecisionIsStillAnError();

    if (Mpi::Root()) {
        std::printf("adios2_field_precision_test: all checks passed\n");
    }
    return 0;
}
