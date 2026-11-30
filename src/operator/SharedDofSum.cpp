// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file SharedDofSum.cpp
 * @brief See SharedDofSum.hpp.
 */

#include "operator/SharedDofSum.hpp"

#include "material/AttributeMask.hpp"

namespace SEM {

using namespace mfem;

#if MFEM_VERSION < 41000
/// MFEM's device prolongation with its true-DOF numbers replaced by the local
/// DOFs they stand for, and the table its local copies run over emptied: P^T
/// and P then take the local vector to itself and touch the shared DOFs only.
class SharedDofSum::OnDevice : public DeviceConformingProlongationOperator {
public:
    explicit OnDevice(const ParFiniteElementSpace& fes)
        : DeviceConformingProlongationOperator(fes)
    {
        const int* ldof = ltdof_ldof.HostRead();
        for (Array<int>* list : {&shr_ltdof, &unq_ltdof}) {
            int* d = list->HostReadWrite();
            for (int i = 0; i < list->Size(); i++) { d[i] = ldof[d[i]]; }
        }
        ltdof_ldof.DeleteAll();
    }

    void Apply(Vector& v) const
    {
        v.ReadWrite();  // current on the device before Mult's Write() says so
        MultTranspose(v, v);
        Mult(v, v);
    }
};
#else
/// From MFEM 4.10 the device side of the group communicator is public: the
/// same reduction onto each shared DOF's owner and broadcast back, on the
/// local vector, as the host's Reduce and Bcast.
class SharedDofSum::OnDevice {
public:
    explicit OnDevice(const ParFiniteElementSpace& fes)
        : comm_(fes.GroupComm().GetDeviceComm()) {}

    void Apply(Vector& v) const
    {
        auto view = v.GetArrayView();
        Array<real_t>& a = *view;
        comm_.ReduceBeginLDofs(a);
        comm_.ReduceEndLDofs(a, DeviceGroupCommunicator::Op::Sum);
        comm_.BcastBeginLDofs(a);
        comm_.BcastEndLDofs(a);
    }

private:
    const DeviceGroupCommunicator& comm_;
};
#endif

SharedDofSum::SharedDofSum(ParFiniteElementSpace& fes) : fes_(fes) {}

SharedDofSum::~SharedDofSum() = default;

void SharedDofSum::Apply(Vector& v)
{
    if (!fes_.Conforming()) {
        // A hanging node's value is an interpolation, not a copy.
        const Operator* P = fes_.GetProlongationMatrix();
        tdofs_.UseDevice(true);
        tdofs_.SetSize(P->Width());
        P->MultTranspose(v, tdofs_);
        P->Mult(tdofs_, v);
    } else if (fes_.GetNRanks() > 1) {
        if (Device::Allows(Backend::DEVICE_MASK)) {
            if (!device_) { device_ = std::make_unique<OnDevice>(fes_); }
            device_->Apply(v);
        } else {
            ReduceSharedDofs(fes_, v, &GroupCommunicator::Sum<real_t>);
        }
    }
}

}  // namespace SEM
