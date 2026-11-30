// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file DFTFile.hpp
 * @brief The HDF5 file a running field DFT is written to (StrainDFT2D,
 *        PotentialDFT2D)
 *
 * Both accumulate per GLL point in the kernel layout, loc = ix + iy*ngll +
 * e*ngll^2, as blocks [component][frequency][loc] on each rank. Writing them
 * is the same for both: gather to rank 0 in rank order (the order SaveFieldBP
 * uses), reorder each block to [component][frequency][point], and write it
 * beside the points' quadrature measure and coordinates, the material and
 * the run's attributes.
 */

#ifndef SEM_DFT_FILE_HPP
#define SEM_DFT_FILE_HPP

#include "common/GpuMacros.hpp"
#include "integ/core/SEMGeometry.hpp"

#include <mfem.hpp>

#include <string>
#include <utility>
#include <vector>

namespace SEM {

/// The accumulators live on the device, double whatever real_t is: a DFT
/// over 10^4 steps sums terms of both signs.

/// n zeros, on the device from their first Read.
void ZeroedOnDevice(mfem::Array<double>& a, size_t n);

/// One step's DFT weights per frequency, formed on the device: phase[4 f + j]
/// = w (cos, sin)(-omega_f t) for j = 0, 1 and the same at t + dt for 2, 3.
void DFTPhases(const mfem::Array<double>& omega, double w, double t, double dt,
               mfem::Array<double>& phase);

/// The running sums of one group at one frequency: NC components, `block`
/// apart, of the values from `first` on times one weight. Null: not kept.
template <int NC>
struct DFTSums {
    static constexpr int kComponents = NC;
    double c, s;
    double* re;
    double* im;
    size_t block;
    int first;

    /// Add component k of point p, whose values are q[0], q[n], ...
    SEM_KERNEL_INLINE void Add(int k, int p, const double* q, int n) const
    {
        const double x = q[(first + k) * n];
        re[p + k * block] += x * c;
        im[p + k * block] += x * s;
    }
};

/// Add every component of one point: the device's inner loop.
template <class Part>
SEM_KERNEL_INLINE void AddPoint(const Part& part, int p, const double* q, int n)
{
    for (int k = 0; k < Part::kComponents; ++k) { part.Add(k, p, q, n); }
}

/// Add every point, on a host. A part has at most three components, so that
/// a pass has no more arrays than a cache set has ways: the blocks are often a
/// multiple of the cache's period apart, and more evict each other.
template <class Part>
SEM_KERNEL_INLINE void AddPoints(const Part& part, int npts, const double* q)
{
    static_assert(Part::kComponents <= 3, "split the group");
    const Part a = part;
    SEM_IVDEP
    for (int p = 0; p < npts; ++p) { AddPoint(a, p, q + p, npts); }
}

/// One step into the transforms, point by point over every frequency.
///
/// `fields(p, q, n)` forms the point's NQ values into q[0], q[n], ...;
/// `sums.At(f)` is the running sums of one frequency: its `Add(p, q, n)` adds
/// one point's values to them, its `AddAll(npts, q)` every point's, through
/// the same bodies. The blocks are [component][frequency][p],
/// so the order of the two loops is the machine's: a device has a thread a
/// point with the frequencies inside; a host takes the frequencies outside,
/// each adding contiguous points, where the other order strides over the whole
/// block (ten times slower). The arithmetic is the one body's either way.
/// `host_q` holds the values between the two host loops, NQ * npts doubles; a
/// device run leaves it empty.
template <int NQ, class Fields, class Sums>
void AccumulateDFT(int npts, int nf, const Fields& fields, const Sums& sums,
                   mfem::Array<double>& host_q)
{
    if (mfem::Device::Allows(mfem::Backend::DEVICE_MASK)) {
        mfem::forall(npts, [=] MFEM_HOST_DEVICE (int p) {
            double q[NQ];
            fields(p, q, 1);
            for (int f = 0; f < nf; ++f) { sums.At(f).Add(p, q, 1); }
        });
        return;
    }
    host_q.SetSize(NQ * npts);
    double* q = host_q.HostWrite();
    mfem::forall(npts, [=] MFEM_HOST_DEVICE (int p) { fields(p, q + p, npts); });
    mfem::forall(nf, [=] MFEM_HOST_DEVICE (int f) {
        sums.At(f).AddAll(npts, q);
    });
}

/// The accumulator on the host, for writing: the one copy off the device.
std::vector<double> HostCopy(const mfem::Array<double>& a);

/// One transformed quantity group: `n_comp` components, [c][f][loc] on this
/// rank, written as `<name>_re` / `<name>_im` (or `re` / `im` for name "").
struct DFTBlock {
    std::string name;
    int n_comp;
    const std::vector<double>* re;
    const std::vector<double>* im;
};

/// What every DFT file carries besides its blocks.
struct DFTFileInfo {
    std::vector<double> frequencies;
    std::vector<std::string> quantities;   ///< names of the main block's components
    double dt = 0.0;
    int stride = 1;
    int ngll = 0;
    int n_accumulated = 0;                 ///< this rank's count; the minimum is written
    double field_unit = 1.0;               ///< blocks are multiplied by it (back to SI)
};

/// Per-point quadrature measure w*detJ and coordinates, in the kernel layout.
void DFTPointGeometry(mfem::ParFiniteElementSpace& fes, const SEMGeometry2D& geom,
                      int ngll, std::vector<double>& wdet, std::vector<double>& x,
                      std::vector<double>& y);

/// Gather and write. Collective; rank 0 writes. `material` holds per-point
/// local values, written unscaled under `material/`.
void WriteDFTFile(const std::string& path, MPI_Comm comm, const DFTFileInfo& info,
                  const std::vector<double>& wdet, const std::vector<double>& x,
                  const std::vector<double>& y, const std::vector<DFTBlock>& blocks,
                  const std::vector<std::pair<std::string, std::vector<double>>>& material);

}  // namespace SEM

#endif  // SEM_DFT_FILE_HPP
