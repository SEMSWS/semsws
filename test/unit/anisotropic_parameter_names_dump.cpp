// SPDX-License-Identifier: GPL-3.0-or-later
// Prints AnisotropicParameterNames for every parameterization and dimension,
// one line each: `<parameterization> <dim> <name> ... rho`. Read by
// anisotropic_parameter_names_match_driver.py, which compares the lines with
// the forward driver's copy of the list.

#include "common/AnisotropicModuli.hpp"

#include <iostream>

int main() {
    for (const auto& [param, name] : SEM::AnisoParams()) {
        for (int dim : {2, 3}) {
            std::cout << name << " " << dim;
            for (const std::string& n : SEM::AnisotropicParameterNames(param, dim)) {
                std::cout << " " << n;
            }
            std::cout << "\n";
        }
    }
    return 0;
}
