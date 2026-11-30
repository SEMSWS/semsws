// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file DiagonalMass.hpp
 * @brief The lumped (GLL-quadrature) mass of a space, in 2D and 3D
 */

#ifndef SEM_DIAGONAL_MASS_HPP
#define SEM_DIAGONAL_MASS_HPP

#include <mfem.hpp>

namespace SEM {

/**
 * @brief diag += coef * detJ * w at every GLL point, on every component
 *
 * The mass matrix of a spectral-element space is diagonal, and this is its
 * diagonal, each element's part of it: elastic for coef = rho on a vector
 * space, acoustic for coef = 1/kappa on a scalar one. Setup work, so the
 * polynomial order is a run-time number here.
 *
 * @param fes  H1 GLL space, scalar or with as many components as dimensions
 * @param coef per GLL point, ix + ngll*(iy [+ ngll*iz]) + ngll^dim*e
 * @param diag vector of fes.GetVSize(), not summed over ranks
 */
void AddDiagonalMass(const mfem::FiniteElementSpace& fes, const mfem::Vector& coef,
                     mfem::Vector& diag);

}  // namespace SEM

#endif  // SEM_DIAGONAL_MASS_HPP
