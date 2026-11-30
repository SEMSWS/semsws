// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file MaterialWriter.cpp
 * @brief Implementation of MaterialWriter
 *
 * Dispatches on MaterialType for IsotropicElastic and IsotropicAcoustic.
 * Computes Vp, Vs, rho from internal Lame parameters and writes to
 * ParaView, GLVis, and GMT formats.
 */

#include "io/MaterialWriter.hpp"
#include "util/Directories.hpp"
#include "material/anisotropic_elastic/AnisotropicElasticMaterial.hpp"
#include "io/FieldVizWriter.hpp"
#include "material/ElasticMaterialBase.hpp"
#include "material/AcousticMaterialBase.hpp"
#include "material/MaterialField.hpp"
#include "util/FESOrder.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>

namespace SEM {

namespace {

bool HasField(const std::vector<std::string>& fields, const std::string& name) {
    return std::find(fields.begin(), fields.end(), name) != fields.end();
}

/// The fields asked for, each drawn on `fes`, a FieldVizWriter::PointSpace. A
/// material offers every field it has; one nobody asked for is not computed.
class Collector {
public:
    Collector(ParFiniteElementSpace& fes, const std::vector<std::string>& wanted,
              std::vector<std::pair<std::string, std::unique_ptr<ParGridFunction>>>& fields)
        : fes_(fes), wanted_(wanted), fields_(fields) {}
    template <typename Field>
    void Add(const std::string& name, const Field& f) {
        if (!HasField(wanted_, name)) { return; }
        auto gf = std::make_unique<ParGridFunction>(&fes_);
        f.ToL2GridFunction(*gf);
        fields_.emplace_back(name, std::move(gf));
    }
    /// A field computed from others, point by point.
    template <typename Field, typename Fn>
    void Add(const std::string& name, const Field& a, const Field& b, const Field& c, Fn value) {
        if (!HasField(wanted_, name)) { return; }
        Field out(a);
        const auto* x = a.Data().HostRead();
        const auto* y = b.Data().HostRead();
        const auto* z = c.Data().HostRead();
        auto* w = out.Data().HostWrite();
        for (int i = 0; i < out.Data().Size(); ++i) { w[i] = value(x[i], y[i], z[i]); }
        Add(name, out);
    }
private:
    ParFiniteElementSpace& fes_;
    const std::vector<std::string>& wanted_;
    std::vector<std::pair<std::string, std::unique_ptr<ParGridFunction>>>& fields_;
};

}  // anonymous namespace

// =============================================================================
// Write (main dispatch)
// =============================================================================

void MaterialWriter::Write(const MaterialBase& material,
                           ParFiniteElementSpace& fes,
                           const MaterialOutputConfig& config,
                           const std::string& output_dir,
                           MPI_Comm comm) {
    int rank;
    MPI_Comm_rank(comm, &rank);

    // Create output directories
    std::string mat_dir = output_dir + "/material";
    if (rank == 0) {
        MakeDirectories(output_dir);
        MakeDirectories(mat_dir);
    }
    MPI_Barrier(comm);

    // Collect material fields as ParGridFunctions, on the points they hold
    // values at.
    FieldVizWriter::PointSpace drawn(*fes.GetParMesh(), SafeFESOrder(fes));
    std::vector<std::pair<std::string, std::unique_ptr<ParGridFunction>>> owned_fields;

    switch (material.GetType()) {
        case MaterialType::IsotropicElastic:
            CollectIsotropicElastic(material, drawn.fes, config, owned_fields);
            break;
        case MaterialType::IsotropicAcoustic:
            CollectIsotropicAcoustic(material, drawn.fes, config, owned_fields);
            break;
        case MaterialType::AnisotropicElastic:
            CollectAnisotropicElastic(material, drawn.fes, config, owned_fields);
            break;
        default:
            if (rank == 0) {
                MFEM_WARNING("Material visualization not supported for this material type");
            }
            return;
    }

    for (const std::string& name : config.fields) {
        const bool had = std::any_of(owned_fields.begin(), owned_fields.end(),
                                     [&](const auto& f) { return f.first == name; });
        if (!had && rank == 0) {
            std::cerr << "WARNING: vis.material.fields: " << MaterialTypeToString(material.GetType())
                      << " has no `" << name << "`"
                      << (name[0] == 'q' ? " (a Q needs attenuation, and a fluid has no qmu)" : "")
                      << "; it is not written\n";
        }
    }

    // Build raw pointer pairs
    std::vector<std::pair<std::string, ParGridFunction*>> field_ptrs;
    for (auto& [name, gf] : owned_fields) {
        field_ptrs.emplace_back(name, gf.get());
    }

    if (field_ptrs.empty()) return;

    // Write in each requested format (delegated to FieldVizWriter so the
    // runtime and offline `sem_viz` paths share one implementation).
    for (const auto& fmt : config.formats) {
        if (!FieldVizWriter::Write(output_dir, "material", field_ptrs, fmt,
                                   *fes.GetParMesh(), comm) && rank == 0) {
            MFEM_WARNING("Unknown material output format: " + fmt.type);
        }
    }
}

// =============================================================================
// What each material has
// =============================================================================

void MaterialWriter::CollectAnisotropicElastic(
    const MaterialBase& material,
    ParFiniteElementSpace& fes,
    const MaterialOutputConfig& config,
    std::vector<std::pair<std::string, std::unique_ptr<ParGridFunction>>>& fields) {

    Collector out(fes, config.fields, fields);
    auto collect = [&](const auto& mat, int dim) {
        const auto& names = AnisotropicModuliNames(dim);
        for (size_t k = 0; k < names.size(); k++) { out.Add(names[k], mat.C(k)); }
        out.Add("rho", mat.Rho());
        if (material.HasAttenuation()) {
            out.Add("qkappa", mat.Qkappa());
            out.Add("qmu", mat.Qmu());
        }
    };
    if (fes.GetParMesh()->Dimension() == 2) {
        collect(static_cast<const AnisotropicElasticMaterial&>(material), 2);
    } else {
        collect(static_cast<const AnisotropicElasticMaterial3D&>(material), 3);
    }
}

void MaterialWriter::CollectIsotropicElastic(
    const MaterialBase& material,
    ParFiniteElementSpace& fes,
    const MaterialOutputConfig& config,
    std::vector<std::pair<std::string, std::unique_ptr<ParGridFunction>>>& fields) {

    Collector out(fes, config.fields, fields);
    // lambda + 2 mu is kappa + mu in 2D and kappa + 4/3 mu in 3D.
    auto collect = [&](const auto& mat, real_t of_mu) {
        out.Add("vp", mat.Kappa(), mat.Mu(), mat.Rho(),
                [of_mu](real_t k, real_t m, real_t r) { return std::sqrt((k + of_mu * m) / r); });
        out.Add("vs", mat.Kappa(), mat.Mu(), mat.Rho(),
                [](real_t, real_t m, real_t r) { return std::sqrt(m / r); });
        out.Add("rho", mat.Rho());
        if (material.HasAttenuation()) {
            out.Add("qkappa", mat.Qkappa());
            out.Add("qmu", mat.Qmu());
        }
    };
    if (fes.GetParMesh()->Dimension() == 2) {
        collect(static_cast<const ElasticMaterialBase2D&>(material), 1.0);
    } else {
        collect(static_cast<const ElasticMaterialBase3D&>(material), 4.0 / 3.0);
    }
}

void MaterialWriter::CollectIsotropicAcoustic(
    const MaterialBase& material,
    ParFiniteElementSpace& fes,
    const MaterialOutputConfig& config,
    std::vector<std::pair<std::string, std::unique_ptr<ParGridFunction>>>& fields) {

    Collector out(fes, config.fields, fields);
    auto collect = [&](const auto& mat) {
        const auto& inv_rho = mat.InvRho();
        out.Add("vp", mat.Kappa(), inv_rho, inv_rho,
                [](real_t k, real_t ir, real_t) { return std::sqrt(k * ir); });
        out.Add("rho", inv_rho, inv_rho, inv_rho,
                [](real_t ir, real_t, real_t) { return 1.0 / ir; });
        if (material.HasAttenuation()) { out.Add("qkappa", mat.Qkappa()); }
    };
    if (fes.GetParMesh()->Dimension() == 2) {
        collect(static_cast<const AcousticMaterialBase2D&>(material));
    } else {
        collect(static_cast<const AcousticMaterialBase3D&>(material));
    }
}

}  // namespace SEM
