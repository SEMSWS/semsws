// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file DivCurl.hpp
 * @brief The divergence and the curl of a vector field, as continuous fields.
 *
 * In an isotropic solid the divergence of the motion carries the P wave and
 * its curl the S wave, which is how a wavefield is split for display.
 *
 * A spectral-element field is continuous across element faces but its
 * derivatives are not: each element differentiates its own polynomial, and on
 * a shared node the two sides disagree by the discretisation error. Sampled
 * element by element, that disagreement shows as a jump along every element
 * boundary -- a grid drawn over the picture. So both are evaluated at every
 * element's nodes and each shared node takes the arithmetic mean over all the
 * elements, on every rank, that hold it (SPECFEM's div/curl movies do the
 * same). The result lives in the field's own H1 space and is sampled like any
 * other field.
 */

#ifndef SEM_IO_DIV_CURL_HPP
#define SEM_IO_DIV_CURL_HPP

#include <mfem.hpp>

namespace SEM {

/**
 * @brief `div` = div v and `curl` = curl v, node-averaged.
 *
 * @param v     a vector field in an H1 space (vdim = space dimension 3)
 * @param div   a scalar field on the same mesh and collection as v
 * @param curl  a field in v's own space
 */
void ProjectDivergenceAndCurl(const mfem::ParGridFunction& v,
                              mfem::ParGridFunction& div,
                              mfem::ParGridFunction& curl);

/**
 * @brief `lap` = div grad f for a scalar field, both derivatives node-averaged.
 *
 * `grad` is a vector field in a space of f's collection, used as scratch.
 */
void ProjectLaplacian(const mfem::ParGridFunction& f,
                      mfem::ParGridFunction& grad,
                      mfem::ParGridFunction& lap);

}  // namespace SEM

#endif  // SEM_IO_DIV_CURL_HPP
