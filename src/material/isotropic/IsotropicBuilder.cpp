// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicBuilder.cpp
 * @brief Making an isotropic material from what was read for it
 */

#include "material/isotropic/IsotropicInput.hpp"
#include "config/ConfigError.hpp"

#include "material/CartesianModelCoefficient.hpp"
#include "material/Crust1Coefficient.hpp"
#include "material/GeographicModelCoefficient.hpp"
#include "geo/IsotropicSolid.hpp"
#include "material/MaterialUtils.hpp"
#include "material/ModelSampler.hpp"
#include "material/RadialModelCoefficient.hpp"
#include "material/isotropic_acoustic/IsotropicAcousticMaterial.hpp"
#include "material/isotropic_elastic/IsotropicElasticMaterial.hpp"

#include <mfem.hpp>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace SEM {

using namespace mfem;

namespace {

template <class Material>
constexpr bool kElastic =
    std::is_base_of_v<ElasticMaterialBaseT<Material::kDim>, Material>;

/// Where a point's properties are written: kappa and 1/rho of a fluid, lambda,
/// mu and rho of a solid, and Q when the material has it.
template <class Material>
class PointWriter {
public:
    PointWriter(Material& material, bool attenuates) {
        if constexpr (kElastic<Material>) {
            a_ = material.Lambda().HostWrite();
            b_ = material.Mu().HostWrite();
            c_ = material.Rho().HostWrite();
            if (attenuates) { qmu_ = material.Qmu().HostWrite(); }
        } else {
            a_ = material.Kappa().HostWrite();
            b_ = material.InvRho().HostWrite();
        }
        if (attenuates) { qkappa_ = material.Qkappa().HostWrite(); }
    }

    /// Point @a i, its Q too when the material attenuates.
    void Write(int i, const ModelValues& v) {
        if constexpr (kElastic<Material>) {
            if (!Geo::HasPositiveBulkModulus(v.vp, v.vs, Material::kDim)) {
                bad_++;
                const double ratio = double(v.vp) / double(v.vs);
                if (ratio < worst_ratio_) { worst_ratio_ = ratio; worst_ = i; }
            }
            auto [lambda, mu] = VelocityToLame(v.vp, v.vs, v.rho);
            a_[i] = lambda;
            b_[i] = mu;
            c_[i] = v.rho;
            if (qmu_) { qmu_[i] = v.qmu; }
        } else {
            a_[i] = VelocityToKappa(v.vp, v.rho);
            b_[i] = 1.0 / v.rho;
        }
        if (qkappa_) { qkappa_[i] = v.qkappa; }
    }

    /// Say, once, how many points are no solid: a constant and a table are
    /// refused, and a field an inversion is moving through one must go on.
    void ReportBulkModulus(ParFiniteElementSpace& fes, const IntegrationRule& ir) const {
        MPI_Comm comm = fes.GetComm();
        int rank = 0;
        MPI_Comm_rank(comm, &rank);
        const int per = ir.GetNPoints();
        long long count[2] = {bad_, static_cast<long long>(fes.GetNE()) * per};
        MPI_Allreduce(MPI_IN_PLACE, count, 2, MPI_LONG_LONG, MPI_SUM, comm);
        if (count[0] == 0) { return; }
        struct { double ratio; int rank; } worst = {worst_ratio_, rank};
        MPI_Allreduce(MPI_IN_PLACE, &worst, 1, MPI_DOUBLE_INT, MPI_MINLOC, comm);
        double at[3] = {0.0, 0.0, 0.0};
        if (rank == worst.rank) {
            ElementTransformation* T = fes.GetElementTransformation(worst_ / per);
            Vector x;
            T->Transform(ir.IntPoint(worst_ % per), x);
            for (int d = 0; d < x.Size(); d++) { at[d] = x(d); }
            if (rank != 0) { MPI_Send(at, 3, MPI_DOUBLE, 0, 0, comm); }
        }
        if (rank != 0) { return; }
        if (worst.rank != 0) {
            MPI_Recv(at, 3, MPI_DOUBLE, worst.rank, 0, comm, MPI_STATUS_IGNORE);
        }
        std::cerr << "WARNING: material: " << count[0] << " of " << count[1]
                  << " points have no positive bulk modulus (in " << Material::kDim
                  << "D vp must be above " << Geo::SmallestVpOverVs(Material::kDim)
                  << " vs); the smallest vp/vs is " << worst.ratio << ", at (" << at[0]
                  << ", " << at[1];
        if (Material::kDim == 3) { std::cerr << ", " << at[2]; }
        std::cerr << ")\n";
    }

private:
    long long bad_ = 0;
    double worst_ratio_ = std::numeric_limits<double>::infinity();
    int worst_ = 0;
    real_t *a_ = nullptr, *b_ = nullptr, *c_ = nullptr;
    real_t *qkappa_ = nullptr, *qmu_ = nullptr;
};

/// A band ready to be read at a point, its Q with it when the run attenuates.
struct Source {
    /// constant, when there is neither of the two below
    ModelValues constant;
    /// grid, radial_1d, crust1, geographic_grid: one sample per point
    std::unique_ptr<ModelSampler> model;
    /// adios2: values laid out as the material is
    const real_t *vp = nullptr, *vs = nullptr, *rho = nullptr;
    const real_t *qkappa = nullptr, *qmu = nullptr;
};

/// A band of an Earth model: the reference model, CRUST1.0 over it, or the
/// user's own gridded model. Built once per band: the ellipticity spline
/// behind the model is a Radau integration. The crustal tables are read once
/// per material, on one rank (GeographicModelCache::Crust1).
std::unique_ptr<ModelSampler> EarthSampler(const IsotropicBand& band,
                                           const std::vector<std::string>& layers,
                                           bool elastic, bool attenuates,
                                           ParFiniteElementSpace& fes,
                                           GeographicModelCache& models) {
    if (band.mode == "geographic_grid") {
        // The 1D model supplies no value, only the frame the file is read in:
        // the surface radius its depths are measured down from and the
        // spheroid its points are un-stretched onto. A recorded layer name the
        // model has not decides nothing it reads, where a radial band takes
        // its values from the model and the same name is the mesh and the
        // material disagreeing about what the band is. MakeGeographicFrame is
        // where that is written down.
        const RadialModelBundle bundle = MakeGeographicFrame(
            band.radial_model, band.radial_ellipticity, layers);
        SEM_CONFIG_REQUIRE(!band.geographic_model_file.empty(),
            "Attribute " << band.attribute << " (geographic_grid) has no model");

        // What this band needs of the file, assembled where the physics of the
        // band and the mesher's record of its depth are both in reach, and
        // checked here rather than at a quadrature point: a column the physics
        // needs and the file has not is arithmetic about a header, and the
        // user should hear it while still looking at the config. A fluid band
        // reads no `vs`, so a file that has none fills the outer core of the
        // very same coupled run whose mantle it could not.
        GeographicModelOptions options;
        options.band = MakeGeographicBandRequirement(bundle, band.attribute,
                                                     elastic, attenuates);
        options.ellipticity = bundle.ellipticity;
        auto grid = models.Open(band.geographic_model_file,
                                bundle.model->SurfaceRadius());
        const Geo::WarningLog band_warnings = grid->CheckBand(options.band);
        if (fes.GetMyRank() == 0) {
            Geo::WriteGeographicGridReport(mfem::out, *grid, band_warnings);
        }
        return std::make_unique<GeographicModelCoefficient>(
            grid, RadialField::Vp, options);
    }

    const RadialModelBundle bundle = RadialModelBundle::Make(
        band.radial_model, band.radial_ellipticity, layers);
    std::shared_ptr<const Geo::Crust1Model> crust;
    if (band.mode == "crust1") {
        SEM_CONFIG_REQUIRE(band.crust1.Enabled(),
            "Attribute " << band.attribute << " (crust1) has no directory");
        Geo::Crust1ModelOptions read;
        read.min_sediment_thickness = band.crust1.min_sediment_thickness;
        crust = models.Crust1(band.crust1.directory, read);
    }
    return MakeEarthSampler(bundle, crust, band.crust1, band.attribute);
}

/// The field of a .bp, refused when it is missing or was not written for this
/// mesh.
const real_t* FieldOf(const std::shared_ptr<MaterialField>& field,
                      const char* name, int ne, int ngll, int dim) {
    SEM_CONFIG_REQUIRE(field, "adios2 material requires " << name);
    VerifyFieldSpansMesh(name, field->Size(), ne, ngll, dim);
    return field->Data().HostRead();
}

/// `attenuation.enabled` is the only switch, so a band of a run that
/// attenuates has to come with its Q. @a missing says what it lacks.
void RequireQ(bool given, const IsotropicBand& band, const std::string& missing) {
    if (given) { return; }
    const std::string where = band.attribute > 0
        ? "attribute " + std::to_string(band.attribute) : "the material";
    throw std::invalid_argument("material: attenuation is enabled, and " + where
                                + " has no Q: " + missing);
}

Source MakeSource(const IsotropicBand& band, const IsotropicInput& data,
                  bool elastic, ParFiniteElementSpace& fes, int ngll, int dim,
                  GeographicModelCache& models) {
    const bool attenuates = data.attenuation.enabled;
    Source source;
    if (band.mode == "radial_1d" || band.mode == "crust1" ||
        band.mode == "geographic_grid") {
        SEM_CONFIG_REQUIRE(dim == 3, "material '" << band.mode << "' is a spherically "
                           "layered Earth model, which only means anything in 3D");
        // Q comes from the model itself: the 1D model's, or a file's own
        // columns, which are then a 3D attenuation model.
        source.model = EarthSampler(band, data.layer_of_attribute, elastic,
                                    attenuates, fes, models);
    } else if (band.mode == "grid") {
        SEM_CONFIG_REQUIRE(band.cartesian_grid, "grid material requires a columns file");
        const Geo::CartesianGrid& grid = *band.cartesian_grid;
        std::vector<std::string> columns = {"vp"};
        if (elastic) { columns.push_back("vs"); }
        columns.push_back("rho");
        if (attenuates) {
            for (const std::string q : {"qkappa", "qmu"}) {
                if (q == "qmu" && !elastic) { continue; }
                RequireQ(grid.Has(q), band, grid.Path() + ": no `" + q + "` column");
                columns.push_back(q);
            }
        }
        source.model = std::make_unique<CartesianModelCoefficient>(
            band.cartesian_grid, columns);
    } else if (band.mode == "adios2") {
        auto field = [&](const std::shared_ptr<MaterialField>& f, const char* name) {
            return FieldOf(f, name, fes.GetNE(), ngll, dim);
        };
        source.vp = field(band.adios2_vp, "vp");
        if (elastic) { source.vs = field(band.adios2_vs, "vs"); }
        source.rho = field(band.adios2_rho, "rho");
        if (attenuates) {
            RequireQ(band.adios2_qkappa != nullptr, band,
                     "no 1/Q file for qinv_kappa");
            source.qkappa = field(band.adios2_qkappa, "qkappa");
            if (elastic) {
                RequireQ(band.adios2_qmu != nullptr, band,
                         "no 1/Q file for qinv_mu");
                source.qmu = field(band.adios2_qmu, "qmu");
            }
        }
    } else {
        if (attenuates) {
            RequireQ(band.Qkappa > 0, band, "no `qkappa`");
            RequireQ(band.Qmu > 0 || !elastic, band, "no `qmu`");
        }
        source.constant = {band.vp, band.vs, band.rho, band.Qkappa, band.Qmu};
    }
    return source;
}

}  // namespace

template <class Material>
std::unique_ptr<Material> BuildIsotropicMaterial(const IsotropicInput& data,
                                                 ParFiniteElementSpace& fes,
                                                 const IntegrationRule& ir)
{
    constexpr int Dim = Material::kDim;
    const int ne = fes.GetNE();
    const int ngll = TensorRuleSize(ir, Dim);
    const int per = ir.GetNPoints();
    SEM_CONFIG_REQUIRE(!data.bands.empty(), "material: nothing to make it from");

    // One model per path for the whole material: a whole Earth cut band by
    // band names one gridded file from several entries, and 117 MB read twice
    // is the difference between a run that starts and one that does not. The
    // same for CRUST1.0, which every crustal band would otherwise parse again.
    // Destroyed with this call, so nothing outlives the build.
    GeographicModelCache models(fes.GetComm());
    std::vector<Source> sources;
    sources.reserve(data.bands.size());
    AttributeTable<Source> source_of;
    for (const IsotropicBand& band : data.bands) {
        sources.push_back(MakeSource(band, data, kElastic<Material>, fes, ngll,
                                     Dim, models));
        source_of.Set(band.attribute, &sources.back());
    }

    auto material = std::make_unique<Material>(ne, ngll);
    if (data.attenuation.enabled) {
        material->AllocateAttenuationFields(data.attenuation.f0,
                                            data.attenuation.n_units);
    }
    PointWriter<Material> point(*material, data.attenuation.enabled);

    for (int e = 0; e < ne; e++) {
        const int attribute = fes.GetMesh()->GetAttribute(e);
        const Source* s = data.whole ? &sources[0] : source_of[attribute];
        SEM_CONFIG_REQUIRE(s, "No material defined for attribute " << attribute);

        const int begin = e * per;
        if (s->model) {
            ElementTransformation* T = fes.GetElementTransformation(e);
            for (int q = 0; q < per; q++) {
                const IntegrationPoint& ip = ir.IntPoint(q);
                T->SetIntPoint(&ip);
                point.Write(begin + q, s->model->Sample(*T, ip));
            }
        } else if (s->vp) {
            for (int i = begin; i < begin + per; i++) {
                point.Write(i, {s->vp[i], s->vs ? s->vs[i] : 0, s->rho[i],
                                s->qkappa ? s->qkappa[i] : 0,
                                s->qmu ? s->qmu[i] : 0});
            }
        } else {
            for (int i = begin; i < begin + per; i++) {
                point.Write(i, s->constant);
            }
        }
    }

    if constexpr (kElastic<Material>) {
        point.ReportBulkModulus(fes, ir);
        material->ComputeKappaFromLambdaMu();
    }
    material->ApplyAttenuationCorrection();
    return material;
}

template std::unique_ptr<IsotropicAcousticMaterial>
BuildIsotropicMaterial(const IsotropicInput&, ParFiniteElementSpace&, const IntegrationRule&);
template std::unique_ptr<IsotropicAcousticMaterial3D>
BuildIsotropicMaterial(const IsotropicInput&, ParFiniteElementSpace&, const IntegrationRule&);
template std::unique_ptr<IsotropicElasticMaterial>
BuildIsotropicMaterial(const IsotropicInput&, ParFiniteElementSpace&, const IntegrationRule&);
template std::unique_ptr<IsotropicElasticMaterial3D>
BuildIsotropicMaterial(const IsotropicInput&, ParFiniteElementSpace&, const IntegrationRule&);

}  // namespace SEM
