// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file PointView.hpp
 * @brief Views of per-GLL-point data whose rank follows the dimension
 *
 * The kernels are written per dimension and index (ix, iy[, iz], e); what they
 * read is held by classes written once. The view types are MFEM's
 * DeviceTensors of the rank a hand-written Reshape would give.
 */

#ifndef SEM_POINT_VIEW_HPP
#define SEM_POINT_VIEW_HPP

#include <mfem.hpp>
#include <type_traits>

namespace SEM {

/// (ix, iy[, iz], tail...) of `n` points per direction, x fastest.
template <int Dim, class T, class... Tail>
inline auto PointView(T* data, int n, Tail... tail)
{
    if constexpr (Dim == 2) { return mfem::Reshape(data, n, n, tail...); }
    else { return mfem::Reshape(data, n, n, n, tail...); }
}

/// (comp, ix, iy[, iz], tail...), the component fastest.
template <int Dim, class T, class... Tail>
inline auto CompPointView(T* data, int comps, int n, Tail... tail)
{
    if constexpr (Dim == 2) { return mfem::Reshape(data, comps, n, n, tail...); }
    else { return mfem::Reshape(data, comps, n, n, n, tail...); }
}

/// The H1 element of the dimension's tensor-product cells.
template <int Dim>
using H1TensorElement = std::conditional_t<Dim == 2, mfem::H1_QuadrilateralElement,
                                           mfem::H1_HexahedronElement>;

/// n^Dim.
template <int Dim>
constexpr int PointsPerElement(int n) { return Dim == 2 ? n * n : n * n * n; }

/// n^dim, for a dimension known only at run time.
constexpr int PointsPerElement(int dim, int n) { return dim == 2 ? n * n : n * n * n; }

}  // namespace SEM

#endif  // SEM_POINT_VIEW_HPP
