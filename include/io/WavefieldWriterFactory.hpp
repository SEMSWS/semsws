// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file WavefieldWriterFactory.hpp
 * @brief Factory for creating wavefield writers from configuration
 */

#ifndef SEM_WAVEFIELD_WRITER_FACTORY_HPP
#define SEM_WAVEFIELD_WRITER_FACTORY_HPP

#include "io/WavefieldWriter.hpp"
#include "config/ConfigTypes.hpp"
#include <memory>
#include <vector>
#include <string>

namespace SEM {

/**
 * @brief Create wavefield writers from multi-format configuration
 * @param config Wavefield output configuration (may contain multiple formats)
 * @param output_dir Base output directory
 * @return Vector of wavefield writer instances
 */
namespace Geo { class GeoTransform; }

/// @param geo  the mesh's geographic transform, or null for a Cartesian mesh.
///             Required by the `surface` and `great_circle` formats.
std::vector<std::unique_ptr<WavefieldWriter>> CreateWavefieldWriters(
    const WavefieldOutputConfig& config,
    const std::string& output_dir,
    const Geo::GeoTransform* geo = nullptr);

}  // namespace SEM

#endif  // SEM_WAVEFIELD_WRITER_FACTORY_HPP
