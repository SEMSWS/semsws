// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file MaterialFwd.hpp
 * @brief The material types' names, for headers that only point at them
 *
 * Every type is one template on the dimension; the 2D and 3D names are the
 * two instantiations.
 */

#ifndef SEM_MATERIAL_FWD_HPP
#define SEM_MATERIAL_FWD_HPP

namespace SEM {

class MaterialBase;

template <int Dim> class MaterialFieldT;
using MaterialField = MaterialFieldT<2>;
using MaterialField3D = MaterialFieldT<3>;

template <int Dim> class AcousticMaterialBaseT;
using AcousticMaterialBase2D = AcousticMaterialBaseT<2>;
using AcousticMaterialBase3D = AcousticMaterialBaseT<3>;

template <int Dim> class ElasticMaterialBaseT;
using ElasticMaterialBase2D = ElasticMaterialBaseT<2>;
using ElasticMaterialBase3D = ElasticMaterialBaseT<3>;

template <int Dim> class IsotropicAcousticMaterialT;
using IsotropicAcousticMaterial = IsotropicAcousticMaterialT<2>;
using IsotropicAcousticMaterial3D = IsotropicAcousticMaterialT<3>;

template <int Dim> class IsotropicElasticMaterialT;
using IsotropicElasticMaterial = IsotropicElasticMaterialT<2>;
using IsotropicElasticMaterial3D = IsotropicElasticMaterialT<3>;

}  // namespace SEM

#endif  // SEM_MATERIAL_FWD_HPP
