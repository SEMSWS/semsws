// SPDX-License-Identifier: GPL-3.0-or-later
// adios2_field_shape_test — a field .bp says how many values an element holds,
// and the writer has to agree with the buffer it is handed.
//
// `LoadFieldBP` reads any field, 2D or 3D, into a 2D `MaterialField(ne, ngllx,
// nglly)` and then assigns the flat buffer into it. `Vector::operator=` resizes,
// so a 3D field arrives with every one of its (N+1)^3 values per element and an
// object that says there are (N+1)^2. That is deliberate on the read side --
// five tools contract, scale or clip the values and never need the shape -- and
// it was never handled on the write side: `SaveFieldBP` took its count from the
// declared shape and its pointer from the buffer, so it wrote a fifth of an
// order-4 kernel into a perfectly well-formed .bp and returned 0.
//
// The first tool in the FWI gradient pipeline is `sum_kernels`, which loads the
// per-shot 3D sensitivity kernels and writes their sum. The next tool along
// aborted inside `MaterialField::ToParGridFunction` with a DOF count that named
// neither the file nor the tool that had truncated it.
//
// So: the round trip a tool performs must preserve the shape, and a writer
// handed a field that holds more than it declares must refuse.

#include "material/ADIOS2IO.hpp"
#include "material/MaterialField.hpp"

#include <adios2.h>
#include <mfem.hpp>

#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "Require.hpp"

using namespace SEM;
using namespace mfem;

namespace {

const int kNe = 3;
const int kNgll = 4;          // order 3, so 64 values an element and not 16
const int kPerElem = kNgll * kNgll * kNgll;

/// A value that is different at every point, so a prefix cannot pass for the
/// whole and a permutation cannot pass for the identity.
real_t Sample(int i) { return 1.0 + 0.25 * static_cast<real_t>(i); }

void Fill(MaterialField3D& field) {
    real_t* d = field.Data().HostWrite();
    for (int i = 0; i < field.Data().Size(); i++) { d[i] = Sample(i); }
}

void TestAThreeDimensionalFieldSurvivesTheToolRoundTrip() {
    MPI_Comm comm = MPI_COMM_WORLD;
    const std::string written = "adios2_field_shape_test_in.bp";
    const std::string rewritten = "adios2_field_shape_test_out.bp";

    MaterialField3D field(kNe, kNgll, kNgll, kNgll);
    REQUIRE(field.Data().Size() == kNe * kPerElem);
    Fill(field);
    SaveFieldBP(written, "data", field, comm, "vp");

    // What every tool does: load, transform the values, write back.
    MaterialField loaded = LoadFieldBP(written, "data", comm);
    REQUIRE(loaded.Data().Size() == kNe * kPerElem);
    // The declared shape is the 2D one and does not know about ngllz.
    REQUIRE(loaded.NumElements() * loaded.NumGLLx() * loaded.NumGLLy()
            == kNe * kNgll * kNgll);

    loaded.Data() *= 2.0;
    SaveFieldLikeBP(rewritten, "data", loaded, written, comm, "vp");

    // Read back as what it is. Before the fix this threw: the rewritten file
    // carried no ngllz and a fifth of the values.
    REQUIRE(ReadFieldNgllzBP(rewritten, comm) == kNgll);
    MaterialField3D back = LoadFieldBP3D(rewritten, "data", comm, "vp");
    REQUIRE(back.NumElements() == kNe);
    REQUIRE(back.Data().Size() == kNe * kPerElem);

    const real_t* d = back.Data().HostRead();
    for (int i = 0; i < kNe * kPerElem; i++) {
        REQUIRE_NEAR(d[i], 2.0 * Sample(i), 1.0e-12);
    }

    std::printf("3D round trip: %d elements x %d values, all preserved\n",
                kNe, kPerElem);
}

/// A 3D model written before such files carried `ngllz`: (ne, ngll^3, 1), the
/// same values in the same order. It reads as the 3D field it is, by every
/// reader, and what a tool writes from it carries the 3D shape.
void TestAnOlderPackedModelIsTheFieldItHolds() {
    MPI_Comm comm = MPI_COMM_WORLD;
    const std::string packed = "adios2_field_shape_test_packed.bp";
    const std::string rewritten = "adios2_field_shape_test_packed_out.bp";

    MaterialField old(kNe, kPerElem, 1);
    real_t* o = old.Data().HostWrite();
    for (int i = 0; i < old.Size(); i++) { o[i] = Sample(i); }
    SaveFieldBP(packed, "data", old, comm, "vp");

    REQUIRE(ReadFieldNgllzBP(packed, comm) == kNgll);
    MaterialField3D as_3d = LoadFieldBP3D(packed, "data", comm, "vp");
    REQUIRE(as_3d.NumGLLx() == kNgll && as_3d.NumGLLy() == kNgll);
    MaterialField flat = LoadFieldBP(packed, "data", comm, "vp");
    REQUIRE(flat.NumGLLx() == kNgll && flat.NumGLLy() == kNgll);
    int ne = 0, per = 0;
    const Vector values = LoadFieldFlatBP(packed, "data", comm, ne, per, "vp");
    REQUIRE(ne == kNe && per == kPerElem);

    SaveFieldLikeBP(rewritten, "data", flat, packed, comm, "vp");
    REQUIRE(ReadFieldNgllzBP(rewritten, comm) == kNgll);
    MaterialField3D back = LoadFieldBP3D(rewritten, "data", comm, "vp");
    for (const Vector* v : std::vector<const Vector*>{&as_3d.Data(), &flat.Data(),
                                                     &values, &back.Data()}) {
        REQUIRE(v->Size() == kNe * kPerElem);
        const real_t* d = v->HostRead();
        for (int i = 0; i < v->Size(); i++) { REQUIRE(d[i] == Sample(i)); }
    }
}

/// A 2D field asked for as a 3D one is refused, not reshaped.
void TestATwoDimensionalFieldIsNotAThreeDimensionalOne() {
    MPI_Comm comm = MPI_COMM_WORLD;
    const std::string written = "adios2_field_shape_test_not_3d.bp";
    MaterialField field(kNe, kNgll, kNgll);
    SaveFieldBP(written, "data", field, comm, "vp");
    REQUIRE_THROWS_AS(LoadFieldBP3D(written, "data", comm, "vp"),
                      std::runtime_error);
}

void TestATwoDimensionalFieldIsWrittenAsBefore() {
    MPI_Comm comm = MPI_COMM_WORLD;
    const std::string written = "adios2_field_shape_test_2d_in.bp";
    const std::string rewritten = "adios2_field_shape_test_2d_out.bp";

    MaterialField field(kNe, kNgll, kNgll);
    real_t* d = field.Data().HostWrite();
    for (int i = 0; i < field.Data().Size(); i++) { d[i] = Sample(i); }
    SaveFieldBP(written, "data", field, comm, "vp");

    REQUIRE(ReadFieldNgllzBP(written, comm) == 0);

    MaterialField loaded = LoadFieldBP(written, "data", comm);
    SaveFieldLikeBP(rewritten, "data", loaded, written, comm, "vp");

    // Still a 2D file: SaveFieldLikeBP adds nothing where there was nothing.
    REQUIRE(ReadFieldNgllzBP(rewritten, comm) == 0);
    MaterialField back = LoadFieldBP(rewritten, "data", comm, "vp");
    REQUIRE(back.NumElements() == kNe);
    REQUIRE(back.NumGLLx() == kNgll);
    REQUIRE(back.NumGLLy() == kNgll);
    const real_t* b = back.Data().HostRead();
    for (int i = 0; i < kNe * kNgll * kNgll; i++) {
        REQUIRE_NEAR(b[i], Sample(i), 1.0e-12);
    }
}

/// A one-rank 2D field file written by hand, saying it holds `ne_global`
/// elements while its rank holds `ne_local` and `data` has `values` values.
void WriteInconsistent(const std::string& filename, int ne_global, int ne_local,
                       std::size_t values) {
    adios2::ADIOS adios(MPI_COMM_SELF);
    adios2::IO io = adios.DeclareIO("InconsistentFieldIO");
    io.SetEngine("BP5");
    auto var = io.DefineVariable<real_t>("data", {values}, {0}, {values});
    io.DefineAttribute<int>("ne_global", ne_global);
    io.DefineAttribute<int>("ngllx", kNgll);
    io.DefineAttribute<int>("nglly", kNgll);
    io.DefineAttribute<int>("nprocs", 1);
    auto var_ne_local = io.DefineVariable<int>("ne_local", {1}, {0}, {1});
    std::vector<real_t> data(values, 1.0);
    adios2::Engine engine = io.Open(filename, adios2::Mode::Write);
    engine.BeginStep();
    engine.Put(var_ne_local, &ne_local);
    engine.Put(var, data.data());
    engine.EndStep();
    engine.Close();
}

/// A file whose partition does not add up, or whose values are not the
/// elements it declares, is refused rather than read in part.
void TestAFileThatContradictsItselfIsRefused() {
    MPI_Comm comm = MPI_COMM_SELF;
    const std::size_t per = kNgll * kNgll;
    const std::string sound = "adios2_field_shape_test_sound.bp";
    const std::string parts = "adios2_field_shape_test_parts.bp";
    const std::string extra = "adios2_field_shape_test_extra.bp";
    WriteInconsistent(sound, kNe, kNe, kNe * per);
    WriteInconsistent(parts, kNe + 1, kNe, (kNe + 1) * per);
    WriteInconsistent(extra, kNe, kNe, (kNe + 1) * per);

    REQUIRE(LoadFieldBP(sound, "data", comm).NumElements() == kNe);
    REQUIRE(ReadFieldHeaderBP(sound, comm).ne_local == kNe);
    REQUIRE_THROWS_AS(LoadFieldBP(parts, "data", comm), std::invalid_argument);
    REQUIRE_THROWS_AS(ReadFieldHeaderBP(parts, comm), std::invalid_argument);
    REQUIRE_THROWS_AS(LoadFieldBP(extra, "data", comm), std::invalid_argument);
}

}  // namespace

int main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    Hypre::Init();

    TestAThreeDimensionalFieldSurvivesTheToolRoundTrip();
    TestATwoDimensionalFieldIsWrittenAsBefore();
    TestAnOlderPackedModelIsTheFieldItHolds();
    TestATwoDimensionalFieldIsNotAThreeDimensionalOne();
    if (Mpi::Root()) { TestAFileThatContradictsItselfIsRefused(); }

    if (Mpi::Root()) {
        std::printf("adios2_field_shape_test: all checks passed\n");
    }
    return 0;
}
