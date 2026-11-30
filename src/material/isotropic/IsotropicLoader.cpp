// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicLoader.cpp
 * @brief Reading what an isotropic material's config names
 */

#include "material/isotropic/IsotropicInput.hpp"
#include "config/ConfigError.hpp"

#include "material/ADIOS2IO.hpp"
#include "material/GeographicModelCoefficient.hpp"
#include "material/isotropic/IsotropicIO.hpp"

#include <mfem.hpp>
#include <iostream>
#include <map>
#include <memory>

namespace SEM {

namespace {

/// Value from params map, 0 when absent
real_t GetParam(const std::map<std::string, real_t>& params, const std::string& key) {
    auto it = params.find(key);
    return (it != params.end()) ? it->second : 0.0;
}

/// A format over the whole material as the one entry it is.
AttributeMaterialEntry WholeEntry(const MaterialConfig& config) {
    AttributeMaterialEntry entry;
    entry.mode = config.format;
    entry.params = config.params;
    if (config.attenuation.enabled) {
        entry.params["qkappa"] = config.attenuation.qkappa;
        entry.params["qmu"] = config.attenuation.qmu;
    }
    entry.grid_file = config.material_file;
    entry.radial_model = config.radial_model;
    entry.radial_ellipticity = config.radial_ellipticity;
    if (entry.mode == "radial_1d" && config.radial_crust1.Enabled()) {
        entry.mode = "crust1";
        entry.crust1 = config.radial_crust1;
    }
    entry.adios2_vp_file = config.adios2_vp_file;
    entry.adios2_vs_file = config.adios2_vs_file;
    entry.adios2_rho_file = config.adios2_rho_file;
    entry.adios2_qinv_kappa_file = config.adios2_qinv_kappa_file;
    entry.adios2_qinv_mu_file = config.adios2_qinv_mu_file;
    return entry;
}

/// One entry read; @a where names it in a message.
IsotropicBand LoadBand(const AttributeMaterialEntry& entry, const std::string& where,
                       bool elastic, int dim, bool attenuates, FieldBPCache& bp,
                       MPI_Comm comm) {
    IsotropicBand band;
    band.attribute = entry.attribute;
    band.mode = entry.mode;

    if (entry.mode == "constant") {
        band.vp = GetParam(entry.params, "vp");
        band.rho = GetParam(entry.params, "rho");
        band.Qkappa = GetParam(entry.params, "qkappa");
        if (elastic) {
            band.vs = GetParam(entry.params, "vs");
            band.Qmu = GetParam(entry.params, "qmu");
        }
        SEM_CONFIG_REQUIRE(band.vp > 0 && band.rho > 0 && (!elastic || band.vs > 0),
            where << ": isotropic " << (elastic
                ? "elastic requires positive vp, vs, and rho"
                : "acoustic requires positive vp and rho"));
    }
    else if (entry.mode == "grid") {
        // The old spelling declared its lattice in three header lines and
        // carried no coordinates on any row. Converted once, it is a normal
        // file; it is not read here any more.
        SEM_CONFIG_REQUIRE(Geo::IsColumnFile(entry.grid_file),
            entry.grid_file << ": not a `columns` file. Convert the old "
            "grid format: tools/grid_to_columns.py <in> <out> --kind "
            << (elastic ? "elastic" : "acoustic"));
        auto grid = std::make_shared<const Geo::CartesianGrid>(
            entry.grid_file, ReadOncePerNode(comm));
        grid->CheckDimension(dim);
        int rank = 0;
        MPI_Comm_rank(comm, &rank);
        for (const std::string& w : grid->Warnings()) {
            if (rank == 0) { std::cerr << "WARNING: " << entry.grid_file << ": " << w << "\n"; }
        }
        band.cartesian_grid = std::move(grid);
    }
    else if (entry.mode == "radial_1d" || entry.mode == "crust1" ||
             entry.mode == "geographic_grid") {
        // The 1D model is read by all three: crust1 needs it because CRUST1.0
        // stops at the Moho, and a geographic model for its frame alone.
        band.radial_model = entry.radial_model;
        band.radial_ellipticity = entry.radial_ellipticity;
        if (entry.mode == "crust1") {
            SEM_CONFIG_REQUIRE(entry.crust1.Enabled(), where << " (crust1) has no directory");
            band.crust1 = entry.crust1;
        }
        if (entry.mode == "geographic_grid") {
            SEM_CONFIG_REQUIRE(!entry.grid_file.empty(), where
                << " (geographic_grid) has no model, the file it is written in");
            band.geographic_model_file = entry.grid_file;
        }
    }
    else if (entry.mode == "adios2") {
        auto read = [&](const std::string& file, const char* quantity) {
            SEM_CONFIG_REQUIRE(!file.empty(), where << " (adios2) requires "
                               << quantity << "_file");
            return bp.Get(file, quantity);
        };
        band.adios2_vp = read(entry.adios2_vp_file, "vp");
        if (elastic) { band.adios2_vs = read(entry.adios2_vs_file, "vs"); }
        band.adios2_rho = read(entry.adios2_rho_file, "rho");

        // The files hold 1/Q; the cache hands out Q.
        if (attenuates && !entry.adios2_qinv_kappa_file.empty()) {
            band.adios2_qkappa = bp.Get(entry.adios2_qinv_kappa_file, "qinv");
        }
        if (elastic && attenuates && !entry.adios2_qinv_mu_file.empty()) {
            band.adios2_qmu = bp.Get(entry.adios2_qinv_mu_file, "qinv");
        }
    }
    else {
        SEM_CONFIG_REFUSE(where << ": unknown mode '" << entry.mode
                          << "' (supported: constant, grid, radial_1d, crust1, "
                             "geographic_grid, adios2)");
    }
    return band;
}

}  // namespace

IsotropicInput LoadIsotropicInput(const MaterialConfig& config, bool elastic,
                                  int dim, MPI_Comm comm) {
    IsotropicInput data;
    data.attenuation = config.attenuation;
    data.layer_of_attribute = config.layer_of_attribute;
    const bool attenuates = config.attenuation.enabled;

    if (config.format == "by_attribute") {
        ReadIsotropicAttributeMaterial(config.by_attribute_file, elastic, dim,
                                       data.bands, attenuates);
        return data;
    }

    // Bands that name the same .bp file share one read of it.
    FieldBPCache bp(MPI_COMM_WORLD);
    if (config.format == "by_attribute_mixed") {
        SEM_CONFIG_REQUIRE(!config.attribute_entries.empty(),
            "No attribute entries provided for by_attribute_mixed format");
        for (const auto& entry : config.attribute_entries) {
            data.bands.push_back(LoadBand(
                entry, "Attribute " + std::to_string(entry.attribute), elastic,
                dim, attenuates, bp, comm));
        }
        return data;
    }

    data.whole = true;
    data.bands.push_back(LoadBand(WholeEntry(config), "material", elastic, dim,
                                  attenuates, bp, comm));
    return data;
}

}  // namespace SEM
