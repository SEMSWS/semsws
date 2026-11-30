// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file DivCurl.cpp
 * @brief Node-averaged divergence and curl. See io/DivCurl.hpp.
 */

#include "io/DivCurl.hpp"

namespace SEM {

using namespace mfem;

void ProjectDivergenceAndCurl(const ParGridFunction& v, ParGridFunction& div,
                              ParGridFunction& curl) {
    MFEM_VERIFY(v.VectorDim() == 3,
                "div/curl: needs a three-component field, this one has "
                << v.VectorDim());
    // The coefficients evaluate inside one element at a time; the projection
    // visits each element's nodes and averages a node over all its elements,
    // across ranks included.
    DivergenceGridFunctionCoefficient div_coef(&v);
    CurlGridFunctionCoefficient curl_coef(&v);
    div.ProjectDiscCoefficient(div_coef, GridFunction::ARITHMETIC);
    curl.ProjectDiscCoefficient(curl_coef, GridFunction::ARITHMETIC);
}

void ProjectLaplacian(const ParGridFunction& f, ParGridFunction& grad,
                      ParGridFunction& lap) {
    MFEM_VERIFY(f.VectorDim() == 1, "Laplacian: needs a scalar field");
    GradientGridFunctionCoefficient grad_coef(&f);
    grad.ProjectDiscCoefficient(grad_coef, GridFunction::ARITHMETIC);
    DivergenceGridFunctionCoefficient div_coef(&grad);
    lap.ProjectDiscCoefficient(div_coef, GridFunction::ARITHMETIC);
}

}  // namespace SEM
