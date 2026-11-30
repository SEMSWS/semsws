// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file WavefieldWriterFactory.cpp
 * @brief Implementation of wavefield writer factory
 */

#include "io/WavefieldWriterFactory.hpp"
#include "io/WavefieldWriter.hpp"
#include "io/ParaViewWavefieldWriter.hpp"
#include "io/GMTWavefieldWriter.hpp"
#include "io/GeoWavefieldWriter.hpp"

#include <algorithm>

namespace SEM {

namespace {

/// Check if a field name is in the fields list
bool HasField(const std::vector<std::string>& fields, const std::string& name) {
    return std::find(fields.begin(), fields.end(), name) != fields.end();
}

}  // anonymous namespace

std::vector<std::unique_ptr<WavefieldWriter>> CreateWavefieldWriters(
    const WavefieldOutputConfig& config,
    const std::string& output_dir,
    const Geo::GeoTransform* geo) {

    std::vector<std::unique_ptr<WavefieldWriter>> writers;

    for (const auto& fmt : config.formats) {
        const OutputFormatInfo* info = FindOutputFormat(fmt.type);
        if (!info) {
            MFEM_ABORT("Unknown wavefield output format: " + fmt.type);
        }
        switch (info->format) {
            case OutputFormat::GLVis: {
                SnapshotFields fields;
                fields.displacement = HasField(config.fields, "DISP");
                fields.velocity = HasField(config.fields, "VEL");
                fields.acceleration = HasField(config.fields, "ACC");
                fields.pressure = HasField(config.fields, "PS");
                writers.push_back(std::make_unique<GLVisWavefieldWriter>(
                    output_dir, config.interval, fields));
                break;
            }
            case OutputFormat::ParaView: {
                ParaViewWavefieldWriter::Options opts;
                opts.refinement = fmt.refinement;
                opts.data_format = fmt.data_format;
                opts.compression = fmt.compression;
                opts.write_displacement = HasField(config.fields, "DISP");
                opts.write_velocity = HasField(config.fields, "VEL");
                opts.write_acceleration = HasField(config.fields, "ACC");
                opts.write_pressure = HasField(config.fields, "PS");

                writers.push_back(
                    std::make_unique<ParaViewWavefieldWriter>(
                        output_dir, config.interval, opts));
                break;
            }
            case OutputFormat::GMT: {
                GMTWavefieldWriter::Options opts;
                opts.resolution = fmt.resolution;
                opts.components = fmt.components;
                opts.cross_sections = fmt.cross_sections;
                opts.write_displacement = HasField(config.fields, "DISP");
                opts.write_velocity = HasField(config.fields, "VEL");
                opts.write_acceleration = HasField(config.fields, "ACC");
                opts.write_pressure = HasField(config.fields, "PS");

                writers.push_back(
                    std::make_unique<GMTWavefieldWriter>(
                        output_dir, config.interval, opts));
                break;
            }
            case OutputFormat::Surface:
            case OutputFormat::GreatCircle: {
                if (!geo) {
                    MFEM_ABORT("wavefield output format `" + fmt.type + "` needs a "
                               "geographic mesh (mesh.model / mesh.ellipticity, or "
                               "the mesh's .plan record).");
                }
                GeoWavefieldWriter::Options opts;
                opts.layout = (info->format == OutputFormat::Surface)
                    ? GeoWavefieldWriter::Layout::Surface
                    : GeoWavefieldWriter::Layout::GreatCircle;
                opts.name = fmt.name;
                opts.spacing_deg = fmt.spacing;
                opts.depth_m = fmt.depth;
                opts.latitude = fmt.latitude;
                opts.longitude = fmt.longitude;
                opts.azimuth = fmt.azimuth;
                opts.n_angle = fmt.n_angle;
                opts.n_radius = fmt.n_radius;
                opts.write_displacement = HasField(config.fields, "DISP");
                opts.write_velocity = HasField(config.fields, "VEL");
                opts.write_acceleration = HasField(config.fields, "ACC");
                opts.write_pressure = HasField(config.fields, "PS");
                opts.write_divergence = HasField(config.fields, "DIV");
                opts.write_curl = HasField(config.fields, "CURL");

                writers.push_back(
                    std::make_unique<GeoWavefieldWriter>(
                        output_dir, config.interval, opts, *geo));
                break;
            }
        }
    }

    return writers;
}

}  // namespace SEM
