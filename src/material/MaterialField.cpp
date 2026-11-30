// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file MaterialField.cpp
 * @brief Implementation of the MaterialField storage class
 */

#include "material/MaterialField.hpp"
#include "config/ConfigError.hpp"
#include "util/FESOrder.hpp"

namespace SEM {

using namespace mfem;

namespace {

/**
 * @brief Copy between a field's points and the space's DOFs.
 *
 * A MaterialField is laid out as the E-vector of MFEM's lexicographic element
 * restriction -- point q of element e is entry e * nd + q -- so the
 * restriction's gather map is the whole of the correspondence. It is built
 * here and dropped rather than asked of the space, which would cache it for
 * the life of the run.
 *
 * To the DOFs, a DOF that several elements share takes the value of the last
 * of them, and with @a skip only the points not skipped are written: a DOF
 * that only skipped elements hold keeps zero.
 */
void ToDofs(const ParFiniteElementSpace& fes, const Vector& field,
            ParGridFunction& gf, const std::vector<unsigned char>* skip) {
    if (gf.Size() != fes.GetVSize()) {
        gf.SetSpace(const_cast<ParFiniteElementSpace*>(&fes));
    }
    // ParSubMesh partitions can leave a rank with no elements of the smaller
    // domain, and the restriction of an empty space has no element to read its
    // shape from.
    if (fes.GetNE() == 0) {
        gf = 0.0;
        return;
    }
    const ElementRestriction R(fes, ElementDofOrdering::LEXICOGRAPHIC);
    SEM_CONFIG_REQUIRE(R.GatherMap().Size() == field.Size(),
                       "ToParGridFunction: a field of " << field.Size()
                       << " values on a space of " << R.GatherMap().Size()
                       << " element points");
    // Through the accessors, not GetData(). GetData() hands back the host
    // pointer and says nothing to the memory manager: the values written here
    // land in host memory that is still marked invalid, so the next device
    // operation -- or the next HostRead -- copies the device side over them
    // and the field this just built is gone. On a GPU run that is silent. The
    // smoothing tool read its kernel as identically zero, took the
    // zero-field early return, and handed back the gradient unsmoothed, which
    // is a search direction that is not one.
    const int* map = R.GatherMap().HostRead();
    const real_t* src = field.HostRead();
    real_t* dst = gf.HostWrite();
    if (skip) {
        for (int d = 0; d < gf.Size(); d++) { dst[d] = 0.0; }
    }
    for (int i = 0; i < field.Size(); i++) {
        if (skip && (*skip)[i]) { continue; }
        dst[map[i] >= 0 ? map[i] : -1 - map[i]] = src[i];
    }
}

/// The inverse of ToDofs: every point from the DOF it sits on.
void FromDofs(const ParFiniteElementSpace& fes, const ParGridFunction& gf,
              Vector& field) {
    if (fes.GetNE() == 0) { return; }
    const ElementRestriction R(fes, ElementDofOrdering::LEXICOGRAPHIC);
    SEM_CONFIG_REQUIRE(R.GatherMap().Size() == field.Size(),
                       "FromParGridFunction: a field of " << field.Size()
                       << " values on a space of " << R.GatherMap().Size()
                       << " element points");
    const int* map = R.GatherMap().HostRead();
    const real_t* src = gf.HostRead();
    real_t* dst = field.HostWrite();
    for (int i = 0; i < field.Size(); i++) {
        dst[i] = src[map[i] >= 0 ? map[i] : -1 - map[i]];
    }
}

/// The same count in every direction
template <int Dim>
std::array<int, Dim> Cube(int ngll) {
    std::array<int, Dim> n;
    n.fill(ngll);
    return n;
}

}  // namespace

template <int Dim>
MaterialFieldT<Dim>::MaterialFieldT(int ne, const std::array<int, Dim>& ngll)
    : ne_(ne), ngll_(ngll)
{
    data_.SetSize(ne * PointsPerElement());
    data_ = 0.0;
    // A 3D field's Vector operations -- SetConstant's is one -- run on the
    // device, a 2D field's on the host.
    data_.UseDevice(Dim == 3);
}

template <int Dim>
MaterialFieldT<Dim>::MaterialFieldT(int ne, int ngll)
    : MaterialFieldT(ne, Cube<Dim>(ngll))
{
}

template <int Dim>
void MaterialFieldT<Dim>::SetConstant(real_t value)
{
    data_.HostWrite();  // Mark host as valid, device as invalid
    data_ = value;
}

template <int Dim>
void MaterialFieldT<Dim>::ToParGridFunction(const ParFiniteElementSpace& fes,
                                            ParGridFunction& gf) const
{
    SEM_CONFIG_REQUIRE(fes.GetNE() == ne_, "Element count mismatch: fes has "
                       << fes.GetNE() << " elements, MaterialField has " << ne_);
    ToDofs(fes, data_, gf, nullptr);
}

template <int Dim>
void MaterialFieldT<Dim>::ToParGridFunction(const ParFiniteElementSpace& fes,
                                            ParGridFunction& gf,
                                            const std::vector<unsigned char>& skip) const
{
    SEM_CONFIG_REQUIRE(static_cast<int>(skip.size()) == data_.Size(),
        "ToParGridFunction: " << skip.size() << " skip markers for a field of "
        << data_.Size() << " values");
    SEM_CONFIG_REQUIRE(fes.GetNE() == ne_, "Element count mismatch: fes has "
                       << fes.GetNE() << " elements, MaterialField has " << ne_);
    ToDofs(fes, data_, gf, &skip);
}

template <int Dim>
void MaterialFieldT<Dim>::ToL2GridFunction(ParGridFunction& gf) const
{
    const ParFiniteElementSpace& fes = *gf.ParFESpace();
    const auto* l2 = dynamic_cast<const L2_FECollection*>(fes.FEColl());
    SEM_CONFIG_REQUIRE(l2 && l2->GetBasisType() == BasisType::GaussLobatto
                       && fes.GetVDim() == 1,
                       "ToL2GridFunction: the space is not a scalar L2 Gauss-Lobatto one");
    SEM_CONFIG_REQUIRE(fes.GetNE() == ne_, "Element count mismatch: fes has "
                       << fes.GetNE() << " elements, MaterialField has " << ne_);
    SEM_CONFIG_REQUIRE(gf.Size() == data_.Size(),
                       "ToL2GridFunction: a field of " << data_.Size()
                       << " values on a space of " << gf.Size() << " element points");
    // An L2 space numbers its DOFs element after element, and a tensor-product
    // L2 element its points x fastest: the field's own layout.
    gf = data_;
}

template <int Dim>
MaterialFieldT<Dim> MaterialFieldT<Dim>::FromParGridFunction(
    const ParFiniteElementSpace& fes, const ParGridFunction& gf)
{
    MaterialFieldT field(fes.GetNE(), SafeFESOrder(fes) + 1);
    FromDofs(fes, gf, field.Data());
    return field;
}

template class MaterialFieldT<2>;
template class MaterialFieldT<3>;

}  // namespace SEM
