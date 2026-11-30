// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ConfigError.hpp
 * @brief How the config layer refuses
 *
 * Every refusal is a std::invalid_argument with the message alone. Validation's
 * first one is caught and reported by IsValid(); the rest of the layer -- the
 * getters, the loaders, the HDF5 reader -- lets it go. semsws's main and
 * every tool (RunToolMain) print it as "Error on rank N: <message>" and end
 * the job with MPI_Abort, so a message carries no prefix of its own.
 *
 * The two macros take a stream expression, as MFEM_ABORT and MFEM_VERIFY do.
 */
#ifndef SEM_CONFIG_ERROR_HPP
#define SEM_CONFIG_ERROR_HPP

#include <sstream>
#include <stdexcept>

/// Refuse: throw std::invalid_argument with the streamed message.
#define SEM_CONFIG_REFUSE(msg)                                       \
    do {                                                             \
        std::ostringstream sem_config_refusal_;                      \
        sem_config_refusal_ << msg;                                  \
        throw std::invalid_argument(sem_config_refusal_.str());      \
    } while (0)

/// Refuse unless @a cond holds.
#define SEM_CONFIG_REQUIRE(cond, msg)                                \
    do {                                                             \
        if (!(cond)) { SEM_CONFIG_REFUSE(msg); }                     \
    } while (0)

#endif  // SEM_CONFIG_ERROR_HPP
