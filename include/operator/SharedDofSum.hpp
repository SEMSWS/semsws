// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SharedDofSum.hpp
 * @brief The parallel assembly of a local vector, in place
 *
 * A right-hand side accumulated element by element holds, at a DOF several
 * ranks share, each rank's part on that rank. ParallelAssemble followed by
 * SetFromTrueDofs (P^T, then P) gives every copy the sum, by way of two
 * copies of the whole vector, on one rank too, where there is nothing to
 * sum. Only the shared DOFs change, so only they need to be touched.
 *
 * The sums are the same bits: the same exchange adds the same parts in the
 * same neighbour order, MFEM's group communicator on the host and on a GPU its
 * device prolongation (MFEM 4.9) or device group communicator (4.10 and
 * later), packed on the device, GPU-aware MPI when it is on.
 */

#ifndef SEM_OPERATOR_SHARED_DOF_SUM_HPP
#define SEM_OPERATOR_SHARED_DOF_SUM_HPP

#include <mfem.hpp>
#include <memory>

namespace SEM {

class SharedDofSum {
public:
    explicit SharedDofSum(mfem::ParFiniteElementSpace& fes);
    ~SharedDofSum();

    /// Give every copy of a shared DOF of `v`, a vector of the space's local
    /// size, the sum of all the copies. Collective.
    void Apply(mfem::Vector& v);

private:
    class OnDevice;

    mfem::ParFiniteElementSpace& fes_;
    std::unique_ptr<OnDevice> device_;  ///< built at the first Apply on a GPU
    mfem::Vector tdofs_;                ///< a nonconforming space's true DOFs
};

}  // namespace SEM

#endif  // SEM_OPERATOR_SHARED_DOF_SUM_HPP
