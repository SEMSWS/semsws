// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file DFTFile.cpp
 * @brief Writing a running field DFT (see the header)
 */

#include "fwi/DFTFile.hpp"
#include "config/H5Util.hpp"

#include <hdf5.h>

#include <climits>
#include <cmath>
#include <stdexcept>

namespace SEM {

using namespace mfem;

namespace {

/// Concatenate a per-rank array of `n_local` doubles on rank 0, in rank order.
std::vector<double> GatherToRoot(const double* local, int n_local,
                                 MPI_Comm comm)
{
    int rank = 0, size = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    std::vector<int> counts(size), displs(size);
    MPI_Gather(&n_local, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, comm);
    std::vector<double> out;
    if (rank == 0) {
        int total = 0;
        for (int r = 0; r < size; ++r) {
            displs[r] = total;
            total += counts[r];
        }
        out.resize(total);
    }
    MPI_Gatherv(local, n_local, MPI_DOUBLE, out.data(), counts.data(),
                displs.data(), MPI_DOUBLE, 0, comm);
    return out;
}

void WriteDataset(hid_t loc, const std::string& name, const std::vector<double>& v,
                  const std::vector<hsize_t>& dims)
{
    H5WriteDatasetAndClose(loc, name, H5T_NATIVE_DOUBLE, dims, v.data());
}

}  // namespace

void ZeroedOnDevice(mfem::Array<double>& a, size_t n)
{
    MFEM_VERIFY(n <= static_cast<size_t>(INT_MAX),
                "DFT: " << n << " accumulators exceed one array; use more ranks");
    a.SetSize(static_cast<int>(n));
    a = 0.0;
}

void DFTPhases(const mfem::Array<double>& omega, double w, double t, double dt,
               mfem::Array<double>& phase)
{
    const double* om = omega.Read();
    double* ph = phase.Write();
    mfem::forall(omega.Size(), [=] MFEM_HOST_DEVICE (int f) {
        ph[4 * f + 0] = w * cos(-om[f] * t);
        ph[4 * f + 1] = w * sin(-om[f] * t);
        ph[4 * f + 2] = w * cos(-om[f] * (t + dt));
        ph[4 * f + 3] = w * sin(-om[f] * (t + dt));
    });
}

std::vector<double> HostCopy(const mfem::Array<double>& a)
{
    const double* p = a.HostRead();
    return std::vector<double>(p, p + a.Size());
}

void DFTPointGeometry(ParFiniteElementSpace& fes, const SEMGeometry2D& geom,
                      int ngll, std::vector<double>& wdet, std::vector<double>& xs,
                      std::vector<double>& ys)
{
    const int ne = fes.GetParMesh()->GetNE();
    const int npts = ngll * ngll * ne;
    wdet.assign(npts, 0.0);
    xs.assign(npts, 0.0);
    ys.assign(npts, 0.0);
    auto invJP = geom.HostViewInvJPacked();
    auto wg = Reshape(geom.wgll.HostRead(), ngll);
    auto* mesh = fes.GetParMesh();
    const FiniteElement* fe = fes.GetFE(0);
    const IntegrationRule& nodes = fe->GetNodes();
    const auto* tp = dynamic_cast<const TensorBasisElement*>(fe);
    MFEM_VERIFY(tp, "DFTPointGeometry: expected a tensor-product element");
    const Array<int>& dof_map = tp->GetDofMap();
    for (int e = 0; e < ne; ++e) {
        ElementTransformation* T = mesh->GetElementTransformation(e);
        for (int iy = 0; iy < ngll; ++iy) {
            for (int ix = 0; ix < ngll; ++ix) {
                const int loc = ix + iy * ngll + e * ngll * ngll;
                wdet[loc] = static_cast<double>(wg(ix)) * wg(iy) * invJP(4, ix, iy, e);
                const int lex = ix + iy * ngll;
                const int nat = dof_map.Size() ? dof_map[lex] : lex;
                Vector X(2);
                T->Transform(nodes.IntPoint(nat), X);
                xs[loc] = X(0);
                ys[loc] = X(1);
            }
        }
    }
}

void WriteDFTFile(const std::string& path, MPI_Comm comm, const DFTFileInfo& info,
                  const std::vector<double>& wdet, const std::vector<double>& xs,
                  const std::vector<double>& ys, const std::vector<DFTBlock>& blocks,
                  const std::vector<std::pair<std::string, std::vector<double>>>& material)
{
    int rank = 0, nranks = 1;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &nranks);
    const int npts = static_cast<int>(wdet.size());
    const size_t nf = info.frequencies.size();

    auto w_all = GatherToRoot(wdet.data(), npts, comm);
    auto x_all = GatherToRoot(xs.data(), npts, comm);
    auto y_all = GatherToRoot(ys.data(), npts, comm);
    std::vector<std::pair<std::string, std::vector<double>>> mats;
    for (const auto& [name, v] : material) {
        MFEM_VERIFY(static_cast<int>(v.size()) == npts,
                    "WriteDFTFile: material '" << name << "' is not per point");
        mats.emplace_back(name, GatherToRoot(v.data(), npts, comm));
    }
    // Each block's rank-concatenated [c][f][loc] pieces, in SI.
    std::vector<std::pair<std::vector<double>, std::vector<double>>> all;
    for (const DFTBlock& b : blocks) {
        MFEM_VERIFY(b.re->size() == static_cast<size_t>(b.n_comp) * nf * npts
                    && b.im->size() == b.re->size(),
                    "WriteDFTFile: block '" << b.name << "' has the wrong size");
        auto re = GatherToRoot(b.re->data(), static_cast<int>(b.re->size()), comm);
        auto im = GatherToRoot(b.im->data(), static_cast<int>(b.im->size()), comm);
        for (double& v : re) v *= info.field_unit;
        for (double& v : im) v *= info.field_unit;
        all.emplace_back(std::move(re), std::move(im));
    }
    int n_acc = info.n_accumulated, n_acc_min = 0;
    MPI_Allreduce(&n_acc, &n_acc_min, 1, MPI_INT, MPI_MIN, comm);
    std::vector<int> n_local(nranks);
    int local = npts;
    MPI_Gather(&local, 1, MPI_INT, n_local.data(), 1, MPI_INT, 0, comm);

    if (rank != 0) return;

    const size_t n_global = w_all.size();
    H5Id file(H5Fcreate(path.c_str(), H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT),
              H5Id::File);
    if (file.id < 0) {
        throw std::runtime_error("WriteDFTFile: cannot create " + path);
    }
    const std::vector<hsize_t> dp = {static_cast<hsize_t>(n_global)};
    WriteDataset(file, "frequency", info.frequencies, {static_cast<hsize_t>(nf)});
    for (size_t k = 0; k < blocks.size(); ++k) {
        // rank blocks [c][f][loc] -> [c][f][point]
        const size_t nc = blocks[k].n_comp;
        std::vector<double> re_g(nc * nf * n_global), im_g(re_g.size());
        size_t src = 0, offset = 0;
        for (int r = 0; r < nranks; ++r) {
            const size_t nl = n_local[r];
            for (size_t c = 0; c < nc; ++c) {
                for (size_t f = 0; f < nf; ++f) {
                    const size_t dst = (c * nf + f) * n_global + offset;
                    for (size_t p = 0; p < nl; ++p) {
                        re_g[dst + p] = all[k].first[src + p];
                        im_g[dst + p] = all[k].second[src + p];
                    }
                    src += nl;
                }
            }
            offset += nl;
        }
        const std::vector<hsize_t> d = {static_cast<hsize_t>(nc),
                                        static_cast<hsize_t>(nf),
                                        static_cast<hsize_t>(n_global)};
        const std::string& n = blocks[k].name;
        WriteDataset(file, n.empty() ? std::string("re") : n + "_re", re_g, d);
        WriteDataset(file, n.empty() ? std::string("im") : n + "_im", im_g, d);
    }
    WriteDataset(file, "weight", w_all, dp);
    WriteDataset(file, "x", x_all, dp);
    WriteDataset(file, "y", y_all, dp);
    if (!mats.empty()) {
        H5Id g = H5CreateGroup(file, "material");
        for (const auto& [name, v] : mats) {
            WriteDataset(g, name, v, dp);
        }
        H5Close(g, path, "material");
    }
    H5WriteAttr(file, "quantities", info.quantities);
    H5WriteAttr(file, "dt", static_cast<double>(info.dt));
    H5WriteAttr(file, "stride", int32_t{info.stride});
    H5WriteAttr(file, "n_accumulated", int32_t{n_acc_min});
    H5WriteAttr(file, "ngll", int32_t{info.ngll});
    H5WriteAttr(file, "nranks", int32_t{nranks});
    H5CloseFile(file, path);
}

}  // namespace SEM
