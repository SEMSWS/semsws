// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ToolField.hpp
 * @brief What the field tools share past the parser: the space a config
 *        describes, a field's size against it, and max|x|
 *
 * Six tools loaded the config, checked it and built the space with a copy of
 * the same block, and each copy ended differently: a message and exit 1 in
 * some, MFEM_VERIFY's banner and an abort in another. Four took max|x| with
 * a loop of their own, and every one skipped a NaN without a word, since no
 * comparison with one is true. Here each is written once and refuses the way
 * the config layer does (std::invalid_argument), so RunToolMain reports it.
 */
#ifndef SEM_TOOLS_TOOLFIELD_HPP
#define SEM_TOOLS_TOOLFIELD_HPP

#include "config/ConfigError.hpp"
#include "config/ConfigLoaders.hpp"
#include "config/YamlConfig.hpp"
#include "material/AttributeMask.hpp"

#include <mfem.hpp>
#include <mpi.h>

#include <cmath>
#include <memory>
#include <string>

namespace SEM {

/// The config at @a path, validated; refused when it does not load or
/// does not validate.
inline std::unique_ptr<YamlConfig> LoadToolConfig(const std::string& path) {
    auto config = std::make_unique<YamlConfig>(path);
    SEM_CONFIG_REQUIRE(config->IsValid(),
                       path << ": " << config->GetValidationError());
    return config;
}

/// The space the config's mesh and order make, for a scalar field.
/// Collective.
inline SemSpace LoadToolSpace(const std::string& path, MPI_Comm comm) {
    return LoadSemSpace(*LoadToolConfig(path), comm);
}

/// The values a field on @a fes holds on this rank: (order+1)^dim per element.
inline int ElementLocalSize(mfem::ParFiniteElementSpace& fes) {
    int per = 1;
    for (int d = 0; d < fes.GetParMesh()->Dimension(); d++) {
        per *= GllPerDirection(fes);
    }
    return fes.GetNE() * per;
}

/// Refuse a field of @a n values on this rank where @a expected belong:
/// @a what names the field, @a against what sets the size.
inline void RequireSameSize(int n, int expected, const std::string& what,
                            const std::string& against) {
    SEM_CONFIG_REQUIRE(n == expected,
        what << " has " << n << " values on this rank where " << against
             << " has " << expected << "; both have to come off the same "
                "mesh, order and rank count");
}

/// max|x| over the values @a keep(i) admits, the same on every rank.
/// Collective. Refuses a non-finite value among them, which every
/// comparison skips: a NaN would otherwise leave the maximum of the rest.
template <class Keep>
inline mfem::real_t GlobalMaxAbs(const mfem::real_t* x, int n, MPI_Comm comm,
                                 const std::string& what, Keep keep) {
    // {max|x|, any non-finite}: one reduction for both. A max is exact, so
    // widening to double for it changes nothing but the shared buffer.
    double local[2] = {0.0, 0.0};
    for (int i = 0; i < n; i++) {
        if (!keep(i)) { continue; }
        const double a = std::abs(static_cast<double>(x[i]));
        if (!std::isfinite(a)) { local[1] = 1.0; }
        else if (a > local[0]) { local[0] = a; }
    }
    double global[2] = {0.0, 0.0};
    MPI_Allreduce(local, global, 2, MPI_DOUBLE, MPI_MAX, comm);
    SEM_CONFIG_REQUIRE(global[1] == 0.0,
        what << " holds a value that is not finite (NaN or inf), so its "
                "max|x| means nothing");
    return static_cast<mfem::real_t>(global[0]);
}

inline mfem::real_t GlobalMaxAbs(const mfem::real_t* x, int n, MPI_Comm comm,
                                 const std::string& what) {
    return GlobalMaxAbs(x, n, comm, what, [](int) { return true; });
}

}  // namespace SEM

#endif  // SEM_TOOLS_TOOLFIELD_HPP
