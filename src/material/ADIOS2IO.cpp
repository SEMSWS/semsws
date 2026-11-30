// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ADIOS2IO.cpp
 * @brief ADIOS2-based parallel I/O for MaterialField and L-BFGS history
 */

#include "material/ADIOS2IO.hpp"
#include "config/ConfigError.hpp"
#include "material/MaterialUtils.hpp"
#include <adios2.h>
#include <cmath>
#include <stdexcept>
#include <sstream>
#include <type_traits>
#include <vector>

namespace SEM {

using namespace mfem;

// =============================================================================
// Shared helpers
// =============================================================================

namespace {

/// A finished file, opened to read. ReadRandomAccess and not Read: Read is
/// the streaming mode, whose BeginStep() waits by default for ever, without a
/// word, when it decides the writer has not written the next step yet. OpenMPI
/// busy-waits by default, so from outside that is a process at 100% CPU going
/// nowhere (a run sat in it for 2 h 52 min, though the cause there was another:
/// mpirun launches started at once). ReadRandomAccess has no notion of waiting
/// and needs no BeginStep/EndStep.
adios2::Engine OpenFinished(adios2::IO& io, const std::string& filename) {
    return io.Open(filename, adios2::Mode::ReadRandomAccess);
}

/// Refuse a file written at another rank count: its partition is per rank.
void RequireRankCount(const std::string& what, int file_nprocs, MPI_Comm comm) {
    int nprocs = 0;
    MPI_Comm_size(comm, &nprocs);
    SEM_CONFIG_REQUIRE(nprocs == file_nprocs,
        "ADIOS2IO: " << what << " was written with " << file_nprocs
        << " ranks and is read with " << nprocs << "; rerun with mpirun -np "
        << file_nprocs);
}

int RequiredIntAttribute(adios2::IO& io, const std::string& name,
                         const std::string& filename) {
    auto a = io.InquireAttribute<int>(name);
    SEM_CONFIG_REQUIRE(a, "ADIOS2IO: " << filename << " has no `" << name
                       << "` attribute");
    return a.Data()[0];
}

/// What a field .bp declares, read on an open file: the shape, the quantity,
/// and this rank's place in the stored partition, checked against itself.
///
/// The shape is the declared one, except that a 3D model written before such
/// files carried `ngllz`, packed as (ne, ngll^3, 1) -- the same values in the
/// same order -- reads as the 3D field it is, so nothing past here meets the
/// older layout.
struct Header {
    FieldHeaderBP field;
    int ne_global = 0;
    size_t ne_offset = 0;   ///< this rank's first element
};

Header ReadHeader(adios2::IO& io, adios2::Engine& engine,
                  const std::string& filename, MPI_Comm comm) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    Header h;
    FieldHeaderBP& f = h.field;
    f.ngllx = RequiredIntAttribute(io, "ngllx", filename);
    f.nglly = RequiredIntAttribute(io, "nglly", filename);
    if (auto z = io.InquireAttribute<int>("ngllz")) { f.ngllz = z.Data()[0]; }
    if (f.ngllz == 0 && f.nglly == 1 && f.ngllx > 1) {
        const int n = static_cast<int>(std::lround(std::cbrt(double(f.ngllx))));
        if (n * n * n == f.ngllx) { f.ngllx = f.nglly = f.ngllz = n; }
    }
    if (auto q = io.InquireAttribute<std::string>("quantity")) { f.quantity = q.Data()[0]; }

    const int file_nprocs = RequiredIntAttribute(io, "nprocs", filename);
    RequireRankCount("File " + filename, file_nprocs, comm);
    h.ne_global = RequiredIntAttribute(io, "ne_global", filename);

    auto var_ne_local = io.InquireVariable<int>("ne_local");
    SEM_CONFIG_REQUIRE(var_ne_local,
        "ADIOS2IO: Variable 'ne_local' not found in " << filename);
    std::vector<int> all(file_nprocs);
    var_ne_local.SetSelection({{0}, {static_cast<size_t>(file_nprocs)}});
    engine.Get(var_ne_local, all.data(), adios2::Mode::Sync);

    long long sum = 0;
    for (int r = 0; r < file_nprocs; r++) {
        SEM_CONFIG_REQUIRE(all[r] >= 0, "ADIOS2IO: " << filename << " gives rank "
                           << r << " " << all[r] << " elements");
        if (r < rank) { h.ne_offset += static_cast<size_t>(all[r]); }
        sum += all[r];
    }
    SEM_CONFIG_REQUIRE(sum == h.ne_global,
        "ADIOS2IO: " << filename << " says it holds " << h.ne_global
        << " elements, and its ranks' parts add up to " << sum);
    f.ne_local = all[rank];
    return h;
}

/// Read @a count values of @a var_name from @a offset into @a out, in either
/// precision, after checking the variable holds the whole field the header
/// declares.
void ReadValues(adios2::IO& io, adios2::Engine& engine, const std::string& filename,
                const std::string& var_name, size_t global, size_t offset,
                size_t count, real_t* out) {
    const auto shape_ok = [&](const adios2::Dims& shape) {
        SEM_CONFIG_REQUIRE(shape.size() == 1 && shape[0] == global,
            "ADIOS2IO: '" << var_name << "' in " << filename << " holds "
            << (shape.size() == 1 ? shape[0] : 0) << " values, and the elements"
               " and points it declares make " << global);
    };
    auto var = io.InquireVariable<real_t>(var_name);
    if (var) {
        shape_ok(var.Shape());
        var.SetSelection({{offset}, {count}});
        engine.Get(var, out, adios2::Mode::Sync);
        return;
    }
    // **The other precision, not an absent variable.** `InquireVariable`
    // is typed, so asking for a `double` on a file that holds a `float`
    // comes back empty. Files cross between single and double builds
    // routinely, so read at the width it was written and convert on the way
    // in -- widening
    // loses nothing, and the narrowing direction costs what single costs.
    using other_t = std::conditional_t<std::is_same_v<real_t, double>, float, double>;
    auto var_other = io.InquireVariable<other_t>(var_name);
    if (!var_other) {
        throw std::runtime_error(
            "ADIOS2IO: Variable '" + var_name + "' is in neither "
            "precision in " + filename + " -- `bpls -la` lists what it "
            "does hold");
    }
    shape_ok(var_other.Shape());
    var_other.SetSelection({{offset}, {count}});
    std::vector<other_t> buf(count);
    engine.Get(var_other, buf.data(), adios2::Mode::Sync);
    for (size_t i = 0; i < count; i++) { out[i] = static_cast<real_t>(buf[i]); }
}

}  // namespace

// =============================================================================
// SaveFieldBP
// =============================================================================

void SaveFieldShapedBP(const std::string& filename,
                       const std::string& var_name,
                       const FieldHeaderBP& header,
                       const Vector& values,
                       MPI_Comm comm) {
    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);

    const int ne_local = header.ne_local;
    const int per_elem = header.PerElement();
    const int local_size = ne_local * per_elem;

    // The count comes from the declared shape and the pointer from the buffer,
    // so a field holding more than it says it does was written as a prefix and
    // the rest was dropped in silence -- a well-formed .bp with a fifth of an
    // order-4 3D field in it. `LoadFieldBP` produces exactly that object: it
    // declares (ne, ngllx, nglly) and then assigns a buffer that is ngllz
    // times longer. Refuse rather than truncate; `SaveFieldLikeBP` is the way
    // to write back a field that came from a 3D file.
    SEM_CONFIG_REQUIRE(values.Size() == local_size,
        "SaveFieldBP: the field holds " << values.Size()
        << " values and its shape (" << ne_local << " x " << per_elem
        << ") says " << local_size
        << ". Writing would drop the difference. A 3D field belongs in a "
           "MaterialField3D, or in SaveFieldLikeBP with the file it was read "
           "from.");

    // Gather ne_global via MPI_Allreduce
    int ne_global = 0;
    MPI_Allreduce(&ne_local, &ne_global, 1, MPI_INT, MPI_SUM, comm);

    // Compute this rank's offset in global element ordering
    int ne_offset = 0;
    MPI_Exscan(&ne_local, &ne_offset, 1, MPI_INT, MPI_SUM, comm);
    // MPI_Exscan leaves rank 0 undefined
    if (rank == 0) ne_offset = 0;

    const size_t global_size = static_cast<size_t>(ne_global) * per_elem;
    const size_t offset = static_cast<size_t>(ne_offset) * per_elem;

    // Create ADIOS2 instance
    adios2::ADIOS adios(comm);
    adios2::IO io = adios.DeclareIO("FieldIO");
    io.SetEngine("BP5");

    // Define variable with global shape
    adios2::Variable<real_t> var = io.DefineVariable<real_t>(
        var_name,
        {global_size},           // global shape
        {offset},                // local offset
        {static_cast<size_t>(local_size)}  // local count
    );

    // Store metadata as attributes; `ngllz` is what marks a 3D field.
    io.DefineAttribute<int>("ne_global", ne_global);
    io.DefineAttribute<int>("ngllx", header.ngllx);
    io.DefineAttribute<int>("nglly", header.nglly);
    if (header.ngllz > 0) { io.DefineAttribute<int>("ngllz", header.ngllz); }
    io.DefineAttribute<int>("nprocs", nprocs);
    if (!header.quantity.empty()) {
        io.DefineAttribute<std::string>("quantity", header.quantity);
    }

    // Store per-rank ne_local so LoadFieldBP can reconstruct the partition
    adios2::Variable<int> var_ne_local = io.DefineVariable<int>(
        "ne_local",
        {static_cast<size_t>(nprocs)},
        {static_cast<size_t>(rank)},
        {1}
    );

    // Open, write, close
    adios2::Engine engine = io.Open(filename, adios2::Mode::Write);
    engine.BeginStep();

    engine.Put(var_ne_local, &ne_local);

    // Get host-readable pointer to field data
    const real_t* data_ptr = values.HostRead();
    engine.Put(var, data_ptr);

    engine.EndStep();
    engine.Close();
}

template <int Dim>
void SaveFieldBP(const std::string& filename,
                 const std::string& var_name,
                 const MaterialFieldT<Dim>& field,
                 MPI_Comm comm,
                 const std::string& quantity) {
    const FieldHeaderBP header{field.NumGLLx(), field.NumGLLy(),
                               Dim == 3 ? field.NumGLLz() : 0,
                               field.NumElements(), quantity};
    SaveFieldShapedBP(filename, var_name, header, field.Data(), comm);
}

template void SaveFieldBP(const std::string&, const std::string&,
                          const MaterialField&, MPI_Comm, const std::string&);
template void SaveFieldBP(const std::string&, const std::string&,
                          const MaterialField3D&, MPI_Comm, const std::string&);

// =============================================================================
// Shared reader
// =============================================================================

FieldHeaderBP ReadFieldHeaderBP(const std::string& filename, MPI_Comm comm) {
    adios2::ADIOS adios(comm);
    adios2::IO io = adios.DeclareIO("FieldHeaderIO");
    io.SetEngine("BP5");
    adios2::Engine engine = OpenFinished(io, filename);
    const Header h = ReadHeader(io, engine, filename, comm);
    engine.Close();
    return h.field;
}

namespace {

/// One rank's slice of a field .bp, read without committing to a dimension.
struct FlatField {
    Vector data;
    FieldHeaderBP header;
};

FlatField ReadFieldBP(const std::string& filename,
                      const std::string& var_name,
                      MPI_Comm comm,
                      const std::string& expect_quantity) {
    adios2::ADIOS adios(comm);
    adios2::IO io = adios.DeclareIO("FieldIO");
    io.SetEngine("BP5");
    adios2::Engine engine = OpenFinished(io, filename);

    const Header h = ReadHeader(io, engine, filename, comm);

    // A caller that names the quantity it expects will not accept a file that
    // is silent about what it holds: an untagged file was written before the
    // field was tagged, so its contents follow the older convention. Treating
    // "no attribute" as "probably fine" would let exactly the mislabelled file
    // this check exists for pass through.
    if (!expect_quantity.empty()) {
        if (h.field.quantity.empty()) {
            throw std::runtime_error(
                "ADIOS2IO: " + filename + " has no `quantity` attribute, so it"
                " does not hold `" + expect_quantity + "`. It was written by a"
                " build that predates the tag; re-export the model.");
        }
        if (h.field.quantity != expect_quantity) {
            throw std::runtime_error(
                "ADIOS2IO: " + filename + " holds `" + h.field.quantity + "` but `"
                + expect_quantity + "` was expected. Check which file this path"
                " points at.");
        }
    }

    const size_t per_elem = static_cast<size_t>(h.field.PerElement());
    const size_t local_size = static_cast<size_t>(h.field.ne_local) * per_elem;

    FlatField f;
    f.header = h.field;
    f.data.SetSize(static_cast<int>(local_size));
    ReadValues(io, engine, filename, var_name,
               static_cast<size_t>(h.ne_global) * per_elem, h.ne_offset * per_elem,
               local_size, f.data.HostWrite());
    engine.Close();
    return f;
}

}  // namespace

// =============================================================================
// LoadFieldBP
// =============================================================================

std::shared_ptr<MaterialField> FieldBPCache::Get(const std::string& filename,
                                                 const std::string& quantity) {
    std::shared_ptr<MaterialField>& field = fields_[{filename, quantity}];
    if (!field) {
        field = std::make_shared<MaterialField>(
            LoadFieldBP(filename, "data", comm_, quantity));
        if (quantity == "qinv") {
            real_t* d = field->Data().HostReadWrite();
            for (int i = 0; i < field->Data().Size(); i++) { d[i] = ReciprocalQ(d[i]); }
        }
    }
    return field;
}

MaterialField LoadFieldBP(const std::string& filename,
                          const std::string& var_name,
                          MPI_Comm comm,
                          const std::string& expect_quantity) {
    FlatField f = ReadFieldBP(filename, var_name, comm, expect_quantity);
    MaterialField field(f.header.ne_local, f.header.ngllx, f.header.nglly);
    field.Data() = f.data;
    return field;
}

// =============================================================================
// LoadFieldBP3D
// =============================================================================

MaterialField3D LoadFieldBP3D(const std::string& filename,
                              const std::string& var_name,
                              MPI_Comm comm,
                              const std::string& expect_quantity) {
    FlatField f = ReadFieldBP(filename, var_name, comm, expect_quantity);
    const FieldHeaderBP& h = f.header;
    if (h.ngllz == 0) {
        throw std::runtime_error("ADIOS2IO: " + filename + " holds a 2D field ("
                                 + std::to_string(h.ngllx) + " x "
                                 + std::to_string(h.nglly)
                                 + " points an element), not a 3D one");
    }
    MaterialField3D field(h.ne_local, h.ngllx, h.nglly, h.ngllz);
    field.Data() = f.data;
    return field;
}

// =============================================================================
// ReadFieldNgllzBP / SaveFieldLikeBP / ReadFieldQuantityBP
// =============================================================================

int ReadFieldNgllzBP(const std::string& filename, MPI_Comm comm) {
    return ReadFieldHeaderBP(filename, comm).ngllz;
}

void SaveFieldLikeBP(const std::string& filename,
                     const std::string& var_name,
                     const MaterialField& field,
                     const std::string& like_file,
                     MPI_Comm comm,
                     const std::string& quantity) {
    // `LoadFieldBP` kept every value and lost the third factor of the shape.
    // Put it back from the file the values came from: the element ordering is
    // the same flat layout either way, so this is a relabelling and not a
    // repacking.
    const FieldHeaderBP header{field.NumGLLx(), field.NumGLLy(),
                               ReadFieldNgllzBP(like_file, comm),
                               field.NumElements(), quantity};
    SEM_CONFIG_REQUIRE(field.Size() == field.NumElements() * header.PerElement(),
        "SaveFieldLikeBP: " << like_file << " declares " << header.PerElement()
        << " values per element, and the field holds " << field.Size()
        << " over " << field.NumElements() << " elements.");
    SaveFieldShapedBP(filename, var_name, header, field.Data(), comm);
}

std::string ReadFieldQuantityBP(const std::string& filename, MPI_Comm comm) {
    return ReadFieldHeaderBP(filename, comm).quantity;
}

// =============================================================================
// LoadFieldFlatBP
// =============================================================================

Vector LoadFieldFlatBP(const std::string& filename,
                       const std::string& var_name,
                       MPI_Comm comm,
                       int& ne_local, int& per_elem,
                       const std::string& expect_quantity) {
    FlatField f = ReadFieldBP(filename, var_name, comm, expect_quantity);
    ne_local = f.header.ne_local;
    per_elem = f.header.PerElement();
    return f.data;
}

// =============================================================================
// SaveLBFGSHistoryBP
// =============================================================================

namespace {

/// This rank's offset into, and the length of, a vector split across ranks,
/// in 64 bits: an int sum overflows at 2^31 values, which a 3D model passes.
struct GlobalSpan {
    size_t offset = 0;
    size_t global = 0;
};

GlobalSpan SpanOf(int local_size, MPI_Comm comm) {
    long long local = local_size, global = 0, offset = 0;
    MPI_Allreduce(&local, &global, 1, MPI_LONG_LONG, MPI_SUM, comm);
    MPI_Exscan(&local, &offset, 1, MPI_LONG_LONG, MPI_SUM, comm);
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (rank == 0) { offset = 0; }   // MPI_Exscan leaves rank 0 undefined
    return {static_cast<size_t>(offset), static_cast<size_t>(global)};
}

/// The offset of this rank's slice, from every rank's stored length.
size_t OffsetOf(const std::vector<int>& local_sizes, int rank) {
    size_t offset = 0;
    for (int r = 0; r < rank; r++) { offset += static_cast<size_t>(local_sizes[r]); }
    return offset;
}

}  // namespace

void SaveLBFGSHistoryBP(const std::string& filename,
                        const std::vector<Vector>& s,
                        const std::vector<Vector>& y,
                        int iteration, MPI_Comm comm) {
    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);

    if (s.size() != y.size()) {
        throw std::runtime_error("ADIOS2IO: s and y vectors must have same size");
    }

    const int num_pairs = static_cast<int>(s.size());

    adios2::ADIOS adios(comm);
    adios2::IO io = adios.DeclareIO("LBFGSHistoryIO");
    io.SetEngine("BP5");

    // Store metadata
    io.DefineAttribute<int>("iteration", iteration);
    io.DefineAttribute<int>("num_pairs", num_pairs);

    adios2::Engine engine = io.Open(filename, adios2::Mode::Write);
    engine.BeginStep();

    if (num_pairs > 0) {
        // All vectors should have the same local size
        const int local_size = s[0].Size();

        const GlobalSpan span = SpanOf(local_size, comm);
        io.DefineAttribute<int>("nprocs", nprocs);

        // Store per-rank local sizes so LoadLBFGSHistoryBP can reconstruct partition
        adios2::Variable<int> var_local_size = io.DefineVariable<int>(
            "local_size",
            {static_cast<size_t>(nprocs)},
            {static_cast<size_t>(rank)},
            {1}
        );
        engine.Put(var_local_size, &local_size);

        for (int i = 0; i < num_pairs; i++) {
            std::string s_name = "s_" + std::to_string(i);
            std::string y_name = "y_" + std::to_string(i);

            auto var_s = io.DefineVariable<real_t>(
                s_name,
                {span.global},
                {span.offset},
                {static_cast<size_t>(local_size)}
            );
            auto var_y = io.DefineVariable<real_t>(
                y_name,
                {span.global},
                {span.offset},
                {static_cast<size_t>(local_size)}
            );

            engine.Put(var_s, s[i].HostRead());
            engine.Put(var_y, y[i].HostRead());
        }
    }

    engine.EndStep();
    engine.Close();
}

// =============================================================================
// LoadLBFGSHistoryBP
// =============================================================================

LBFGSHistory LoadLBFGSHistoryBP(const std::string& filename, MPI_Comm comm) {
    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);

    adios2::ADIOS adios(comm);
    adios2::IO io = adios.DeclareIO("LBFGSHistoryIO");
    io.SetEngine("BP5");

    adios2::Engine engine = OpenFinished(io, filename);

    auto attr_iter = io.InquireAttribute<int>("iteration");
    auto attr_pairs = io.InquireAttribute<int>("num_pairs");

    if (!attr_iter || !attr_pairs) {
        throw std::runtime_error("ADIOS2IO: Missing attributes in " + filename);
    }

    LBFGSHistory history;
    history.iteration = attr_iter.Data()[0];
    const int num_pairs = attr_pairs.Data()[0];

    if (num_pairs > 0) {
        // The partition each rank wrote, which this run has to match.
        auto var_local_size = io.InquireVariable<int>("local_size");
        SEM_CONFIG_REQUIRE(var_local_size,
            "ADIOS2IO: Missing local_size in " + filename);
        RequireRankCount("History file " + filename,
                         RequiredIntAttribute(io, "nprocs", filename), comm);

        std::vector<int> all_local_sizes(nprocs);
        var_local_size.SetSelection({{0}, {static_cast<size_t>(nprocs)}});
        engine.Get(var_local_size, all_local_sizes.data(), adios2::Mode::Sync);
        const int local_size = all_local_sizes[rank];
        const size_t local_offset = OffsetOf(all_local_sizes, rank);

        history.s.resize(num_pairs);
        history.y.resize(num_pairs);

        for (int i = 0; i < num_pairs; i++) {
            std::string s_name = "s_" + std::to_string(i);
            std::string y_name = "y_" + std::to_string(i);

            auto var_s = io.InquireVariable<real_t>(s_name);
            auto var_y = io.InquireVariable<real_t>(y_name);

            if (!var_s || !var_y) {
                throw std::runtime_error("ADIOS2IO: Missing variable " + s_name + " or " + y_name);
            }

            var_s.SetSelection({{local_offset}, {static_cast<size_t>(local_size)}});
            var_y.SetSelection({{local_offset}, {static_cast<size_t>(local_size)}});

            history.s[i].SetSize(local_size);
            history.y[i].SetSize(local_size);

            engine.Get(var_s, history.s[i].HostWrite());
            engine.Get(var_y, history.y[i].HostWrite());
        }
    }

    engine.Close();

    return history;
}

// =============================================================================
// SaveAdamStateBP
// =============================================================================

void SaveAdamStateBP(const std::string& filename,
                     const Vector& m, const Vector& v,
                     int iteration, MPI_Comm comm) {
    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);

    SEM_CONFIG_REQUIRE(m.Size() == v.Size(),
        "ADIOS2IO: Adam m and v must have same size");

    const int local_size = m.Size();

    adios2::ADIOS adios(comm);
    adios2::IO io = adios.DeclareIO("AdamStateIO");
    io.SetEngine("BP5");

    io.DefineAttribute<int>("iteration", iteration);
    io.DefineAttribute<int>("nprocs", nprocs);

    adios2::Engine engine = io.Open(filename, adios2::Mode::Write);
    engine.BeginStep();

    const GlobalSpan span = SpanOf(local_size, comm);

    // Store per-rank local sizes
    auto var_local_size = io.DefineVariable<int>(
        "local_size",
        {static_cast<size_t>(nprocs)},
        {static_cast<size_t>(rank)},
        {1}
    );
    engine.Put(var_local_size, &local_size);

    // First moment
    auto var_m = io.DefineVariable<real_t>(
        "adam_m",
        {span.global},
        {span.offset},
        {static_cast<size_t>(local_size)}
    );
    engine.Put(var_m, m.HostRead());

    // Second moment
    auto var_v = io.DefineVariable<real_t>(
        "adam_v",
        {span.global},
        {span.offset},
        {static_cast<size_t>(local_size)}
    );
    engine.Put(var_v, v.HostRead());

    engine.EndStep();
    engine.Close();
}

// =============================================================================
// LoadAdamStateBP
// =============================================================================

AdamState LoadAdamStateBP(const std::string& filename, MPI_Comm comm) {
    int rank, nprocs;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nprocs);

    adios2::ADIOS adios(comm);
    adios2::IO io = adios.DeclareIO("AdamStateIO");
    io.SetEngine("BP5");

    adios2::Engine engine = OpenFinished(io, filename);

    auto attr_iter = io.InquireAttribute<int>("iteration");
    if (!attr_iter) {
        throw std::runtime_error("ADIOS2IO: Missing iteration in " + filename);
    }

    AdamState state;
    state.iteration = attr_iter.Data()[0];

    RequireRankCount("Adam state " + filename,
                     RequiredIntAttribute(io, "nprocs", filename), comm);

    // Read per-rank local sizes
    auto var_local_size = io.InquireVariable<int>("local_size");
    SEM_CONFIG_REQUIRE(var_local_size,
        "ADIOS2IO: Missing local_size in " + filename);

    std::vector<int> all_local_sizes(nprocs);
    var_local_size.SetSelection({{0}, {static_cast<size_t>(nprocs)}});
    engine.Get(var_local_size, all_local_sizes.data(), adios2::Mode::Sync);

    const int local_size = all_local_sizes[rank];
    const size_t local_offset = OffsetOf(all_local_sizes, rank);

    // Read first moment
    auto var_m = io.InquireVariable<real_t>("adam_m");
    SEM_CONFIG_REQUIRE(var_m, "ADIOS2IO: Missing adam_m in " + filename);
    var_m.SetSelection({{local_offset}, {static_cast<size_t>(local_size)}});
    state.m.SetSize(local_size);
    engine.Get(var_m, state.m.HostWrite());

    // Read second moment
    auto var_v = io.InquireVariable<real_t>("adam_v");
    SEM_CONFIG_REQUIRE(var_v, "ADIOS2IO: Missing adam_v in " + filename);
    var_v.SetSelection({{local_offset}, {static_cast<size_t>(local_size)}});
    state.v.SetSize(local_size);
    engine.Get(var_v, state.v.HostWrite());

    engine.Close();

    return state;
}

}  // namespace SEM
