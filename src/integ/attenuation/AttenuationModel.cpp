// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AttenuationModel.cpp
 * @brief Storage of the attenuation memory variables
 */

#include "integ/attenuation/AttenuationModel.hpp"

namespace SEM {

RelaxationMemory::RelaxationMemory(int ne, int ngll, int points_per_element, int state_comps,
                                   int moduli, int n_units)
    : ne_(ne), ngll_(ngll), n_units_(n_units), moduli_(moduli)
{
    const int64_t points = (int64_t)ne * points_per_element;
    const int64_t m_size = state_comps * points * n_units;
    const int64_t state_size = m_size + state_comps * points;
    const int64_t coeffs_size = moduli * points * n_units;
    MFEM_VERIFY(state_size <= INT_MAX && coeffs_size <= INT_MAX,
                "attenuation: " << state_size << " memory variables (" << ne << " elements, "
                << ngll << " GLL points a side, " << n_units << " mechanisms) exceed the int32 "
                "limit of one vector; use fewer elements per rank");
    n_points_ = static_cast<int>(points);
    m_size_ = static_cast<int>(m_size);

    coeffs_packed.SetSize(static_cast<int>(coeffs_size));
    coeffs_packed.UseDevice(true);
    alpha.SetSize(moduli * n_units);
    alpha.UseDevice(true);
    state_.SetSize(static_cast<int>(state_size));
    state_.UseDevice(true);
    Reset();
}

void RelaxationMemory::ResizeState(int m_size, int total)
{
    m_size_ = m_size;
    state_.SetSize(total);
    state_.UseDevice(true);
    Reset();
}

void RelaxationMemory::SwapState(Vector& other)
{
    MFEM_VERIFY(other.Size() == state_.Size(),
                "RelaxationMemory::SwapState: size " << other.Size()
                << ", the state is " << state_.Size());
    state_.Swap(other);
    // The kernels read the state where the run computes; a swapped-in vector
    // made without UseDevice would otherwise hand them its host pointer.
    state_.UseDevice(true);
}

}  // namespace SEM
