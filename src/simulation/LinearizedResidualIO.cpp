// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file LinearizedResidualIO.cpp
 * @brief See the header.
 */

#include "simulation/LinearizedResidualIO.hpp"
#include "config/H5Util.hpp"

#include <hdf5.h>

namespace SEM {

void FillReceiversFromBundle(ReceiverArray& receivers, const std::string& path, int dim,
                             int nt, mfem::real_t dt, mfem::real_t t0, MPI_Comm comm,
                             const std::set<ReceiverType>* keep) {
    ObservedData traces;
    traces.Load(path, 0, dim, comm);
    if (keep) traces.KeepTypes(*keep);
    traces.FetchOwnedData(receivers, comm);
    traces.AlignToSimulation(nt, dt, t0);
    auto& all = receivers.GetAllReceivers();
    for (const auto& obs : traces.GetReceivers()) {
        if (!obs.is_local) continue;
        auto it = all.find(obs.type);
        MFEM_VERIFY(it != all.end(), path << ": no receiver of channel "
                    << ObservedChannelName(obs.type) << " for " << obs.Describe());
        ReceiverData* rd = nullptr;
        for (auto& r : it->second) {
            if (r.Name() == obs.source_receiver) { rd = &r; break; }
        }
        MFEM_VERIFY(rd, path << ": no station " << obs.Describe()
                    << " among the observed data's");
        mfem::DenseMatrix& d = rd->Data();
        MFEM_VERIFY(d.Height() >= obs.num_samples && d.Width() == obs.ncomp,
            path << ": " << obs.Describe() << " holds " << obs.num_samples << " x "
            << obs.ncomp << ", the receiver " << d.Height() << " x " << d.Width());
        for (int t = 0; t < obs.num_samples; ++t) {
            for (int c = 0; c < obs.ncomp; ++c) { d(t, c) = obs.data(t, c); }
        }
    }
}

void WriteDataGradient(
    const std::string& path, MPI_Comm comm, int nt, double dt, double misfit,
    const std::vector<std::pair<const ObservedData*, const AdjointSource*>>& sides) {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    H5Id file;
    if (rank == 0) {
        file = H5CreateFile(path);
        H5WriteAttr(file, "dt", dt);
        H5WriteAttr(file, "n_samples", int64_t{nt});
        H5WriteAttr(file, "misfit", misfit);
        H5Id g = H5CreateGroup(file, "/gradient");
        H5Close(g, path, "/gradient");
    }
    int tag = 0;
    std::vector<double> buf;
    for (const auto& [observed, source] : sides) {
        const auto& obs = observed->GetReceivers();
        const int n = static_cast<int>(obs.size());
        // Which rank holds each channel: one small reduction, then point to point.
        std::vector<int> owner(n, -1), mine(n, -1);
        for (int i = 0; i < n; ++i) {
            if (obs[i].is_local) mine[i] = rank;
        }
        MPI_Allreduce(mine.data(), owner.data(), n, MPI_INT, MPI_MAX, comm);
        for (int i = 0; i < n; ++i, ++tag) {
            if (owner[i] < 0) continue;   // a station no rank holds
            const int ncomp = obs[i].ncomp;
            buf.assign(static_cast<size_t>(nt) * ncomp, 0.0);
            if (owner[i] == rank) {
                const mfem::DenseMatrix d = source->LinearizedDataGradient(i);
                MFEM_VERIFY(d.Height() == nt && d.Width() == ncomp,
                    "linearized_residual: " << obs[i].Describe() << " has "
                    << d.Height() << " samples, the run " << nt);
                for (int t = 0; t < nt; ++t) {
                    for (int c = 0; c < ncomp; ++c) {
                        buf[static_cast<size_t>(t) * ncomp + c] = d(t, c);
                    }
                }
            }
            if (owner[i] != 0) {
                if (rank == owner[i]) {
                    MPI_Send(buf.data(), static_cast<int>(buf.size()), MPI_DOUBLE, 0,
                             tag, comm);
                } else if (rank == 0) {
                    MPI_Recv(buf.data(), static_cast<int>(buf.size()), MPI_DOUBLE,
                             owner[i], tag, comm, MPI_STATUS_IGNORE);
                }
            }
            if (rank == 0) {
                // /gradient/<station>/<CHANNEL>: [nt, ncomp], dJ_lin/d(J v)/dt.
                const std::string g = "/gradient/" + obs[i].source_receiver;
                const htri_t exists = H5Lexists(file, g.c_str(), H5P_DEFAULT);
                H5Check(exists, "link lookup", file, g);
                if (exists == 0) {
                    H5Id sg = H5CreateGroup(file, g);
                    H5Close(sg, path, g);
                }
                const std::string ds = g + "/" + ObservedChannelName(obs[i].type);
                H5WriteDatasetAndClose(file, ds, H5T_NATIVE_DOUBLE,
                                       {static_cast<hsize_t>(nt),
                                        static_cast<hsize_t>(ncomp)},
                                       buf.data());
            }
        }
    }
    if (rank == 0) H5CloseFile(file, path);
}

}  // namespace SEM
