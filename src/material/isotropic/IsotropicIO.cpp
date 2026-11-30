// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file IsotropicIO.cpp
 * @brief File I/O for isotropic materials
 */

#include "material/isotropic/IsotropicIO.hpp"
#include "config/ConfigError.hpp"

#include "material/ADIOS2IO.hpp"
#include "material/AcousticMaterialBase.hpp"
#include "material/ElasticMaterialBase.hpp"
#include "material/MaterialUtils.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <set>
#include <sstream>

namespace SEM {

// =============================================================================
// Attribute-based input
// =============================================================================

namespace {

/// Skip comment lines (starting with #) and empty lines
bool GetNextDataLine(std::ifstream& file, std::string& line) {
    while (std::getline(file, line)) {
        size_t first = line.find_first_not_of(" \t");
        if (first == std::string::npos) continue;  // empty line
        if (line[first] == '#') continue;          // comment
        return true;
    }
    return false;
}

/// Count values in a string
int CountValues(const std::string& line) {
    std::istringstream iss(line);
    int count = 0;
    real_t val;
    while (iss >> val) count++;
    return count;
}

}  // namespace

void ReadIsotropicAttributeMaterial(const std::string& filename, bool elastic, int dim,
                                    std::vector<IsotropicBand>& bands,
                                    bool read_Q) {
    const std::string kind = elastic ? "elastic" : "acoustic";
    std::ifstream file(filename);
    SEM_CONFIG_REQUIRE(file.is_open(), "Cannot open isotropic " << kind
                       << " attribute material file: " << filename);

    const std::string form = elastic ? "attribute vp vs rho" : "attribute vp rho";
    const std::string q_form = elastic ? "qkappa qmu" : "qkappa";
    const int form_cols = elastic ? 4 : 3, q_cols = elastic ? 2 : 1;

    bands.clear();
    std::string line;
    std::set<int> seen;

    // A first line `columns attribute vp vs rho [qkappa qmu]`, the names in any
    // order, as the anisotropic and the grid files are written: then each row
    // is read by those names. Without it the columns are the fixed order above.
    // The position of each name in a named row, -1 for one it does not carry.
    std::vector<std::string> names;
    bool named = false, first = true;
    int at_attr = -1, at_vp = -1, at_vs = -1, at_rho = -1, at_qk = -1, at_qm = -1;

    while (GetNextDataLine(file, line)) {
        if (first) {
            first = false;
            std::istringstream head(line);
            std::string word;
            head >> word;
            if (word == "columns") {
                named = true;
                std::vector<std::string> allowed = {"attribute", "vp", "rho", "qkappa"};
                if (elastic) { allowed.push_back("vs"); allowed.push_back("qmu"); }
                while (head >> word) {
                    SEM_CONFIG_REQUIRE(std::find(allowed.begin(), allowed.end(), word)
                                           != allowed.end(),
                                       filename << ": column `" << word << "` is not one of"
                                       " an isotropic " << kind << " table's (`" << form
                                       << " " << q_form << "`)");
                    SEM_CONFIG_REQUIRE(std::find(names.begin(), names.end(), word)
                                           == names.end(),
                                       filename << ": column `" << word << "` is named twice");
                    names.push_back(word);
                }
                auto where = [&](const char* name) {
                    const auto it = std::find(names.begin(), names.end(), name);
                    return it == names.end() ? -1 : static_cast<int>(it - names.begin());
                };
                at_attr = where("attribute"); at_vp = where("vp"); at_vs = where("vs");
                at_rho = where("rho"); at_qk = where("qkappa"); at_qm = where("qmu");
                SEM_CONFIG_REQUIRE(at_attr >= 0 && at_vp >= 0 && at_rho >= 0
                                       && (!elastic || at_vs >= 0),
                                   filename << ": the columns line names `" << form
                                   << "`, in any order");
                SEM_CONFIG_REQUIRE(!elastic || (at_qk >= 0) == (at_qm >= 0),
                                   filename << ": `qkappa` and `qmu` come together");
                continue;
            }
        }

        IsotropicBand band;
        bool has_q = false;
        real_t qkappa = 0.0, qmu = 0.0;
        if (named) {
            std::istringstream iss(line);
            std::vector<real_t> v;
            real_t x;
            while (iss >> x) { v.push_back(x); }
            SEM_CONFIG_REQUIRE(v.size() == names.size(),
                               filename << ": a row has " << v.size() << " numbers for "
                               << names.size() << " columns:\n  " << line);
            has_q = at_qk >= 0;
            SEM_CONFIG_REQUIRE(!read_Q || has_q,
                               "attenuation is on and the table has no `" << q_form
                               << "` columns, in: " << filename);
            band.attribute = static_cast<int>(v[at_attr]);
            band.vp = v[at_vp];
            if (elastic) { band.vs = v[at_vs]; }
            band.rho = v[at_rho];
            if (has_q) {
                qkappa = v[at_qk];
                if (elastic) { qmu = v[at_qm]; }
            }
        } else {
            // The row's shape is the row's, not the config's. Testing `ncols <
            // required` took the count from `read_Q`, so a row with one of the
            // two Q columns, or with a seventh number, loaded with the surplus
            // dropped in silence -- and a file means something different under
            // attenuation than without it, which is exactly when nobody
            // re-reads it.
            const int ncols = CountValues(line);
            has_q = (ncols == form_cols + q_cols);
            SEM_CONFIG_REQUIRE(ncols == form_cols || has_q,
                               "an isotropic " << kind << " attribute row is `"
                               << form << "` or `" << form << " " << q_form
                               << "`, and this one has " << ncols << " numbers, in: "
                               << filename << "\n  " << line);
            SEM_CONFIG_REQUIRE(!read_Q || has_q,
                               "attenuation is on and this row carries no `"
                               << q_form << "`, in: " << filename << "\n  " << line);
            std::istringstream iss(line);
            iss >> band.attribute >> band.vp;
            if (elastic) { iss >> band.vs; }
            iss >> band.rho;
            if (has_q) {
                iss >> qkappa;
                if (elastic) { iss >> qmu; }
            }
        }

        // Read and check the Q columns whenever the row carries them, and hand
        // them to the band only when they are wanted. A file written for a
        // run with attenuation is usually the same file the run without it
        // reads, so a nonsense Q in it should be refused at the first reading
        // rather than at whichever one happens to switch attenuation on.
        if (has_q && read_Q) {
            band.Qkappa = qkappa;
            band.Qmu = qmu;
        }

        std::string bad = CheckVelocityDensity(band.vp, band.rho);
        if (bad.empty() && elastic) { bad = CheckShearVelocity(band.vs, band.vp, dim); }
        if (bad.empty() && has_q) { bad = CheckQualityFactor("qkappa", qkappa); }
        if (bad.empty() && has_q && elastic) { bad = CheckQualityFactor("qmu", qmu); }
        SEM_CONFIG_REQUIRE(bad.empty(), "attribute " << band.attribute << " in "
                           << filename << ": " << bad);

        // A duplicated coordinate is refused as ambiguous everywhere else in
        // this repo; an attribute is the key of this table, and a table of
        // attributes lets the last row win without saying so.
        SEM_CONFIG_REQUIRE(seen.insert(band.attribute).second,
                           "attribute " << band.attribute
                           << " is given more than once in: " << filename
                           << ", and nothing decides which row is the material");

        bands.push_back(band);
    }

    SEM_CONFIG_REQUIRE(!bands.empty(), "No attribute material data found in: " << filename);
}

// =============================================================================
// ADIOS2 export
// =============================================================================

namespace {

/// A copy of a field's values, made on the host.
template <int Dim>
MaterialFieldT<Dim> HostCopy(const MaterialFieldT<Dim>& field) {
    MaterialFieldT<Dim> out(field.NumElements(), field.NumGLLx());
    const real_t* src = field.Data().HostRead();
    real_t* dst = out.HostWrite();
    for (int i = 0; i < field.Size(); i++) { dst[i] = src[i]; }
    return out;
}

/// Q as the 1/Q the model is parameterised in: that is what the sensitivity
/// kernel differentiates and therefore what update_model has to step.
/// Q_PARAMETERISATION.md.
template <int Dim>
MaterialFieldT<Dim> Qinv(const MaterialFieldT<Dim>& q) {
    MaterialFieldT<Dim> qinv = HostCopy(q);
    real_t* data = qinv.Data().HostReadWrite();
    for (int i = 0; i < qinv.Size(); i++) { data[i] = ReciprocalQ(data[i]); }
    return qinv;
}

/// The modulus the model file supplied. The stored moduli are unrelaxed
/// (ApplyAttenuationCorrection multiplied them by c = M_u / M_user), so
/// sqrt(M/rho) would be the omega -> infinity velocity, not the phase velocity
/// at f0 that the model file supplied. Divide c out: the exported velocity has
/// to be in the same units as the input, or the pipeline that reads these back
/// as a model drifts by sqrt(c) per round trip -- 6.3% at Q = 20. The
/// correction is null without attenuation.
template <int Dim>
MaterialFieldT<Dim> RelaxedModulus(const MaterialFieldT<Dim>& modulus,
                                   const MaterialFieldT<Dim>* correction) {
    MaterialFieldT<Dim> out = HostCopy(modulus);
    if (correction) {
        const real_t* c = correction->Data().HostRead();
        real_t* m = out.Data().HostReadWrite();
        for (int i = 0; i < out.Size(); i++) { m[i] = m[i] / c[i]; }
    }
    return out;
}

}  // namespace

template <int Dim>
void ExportFields(const AcousticMaterialBaseT<Dim>& material,
                  const ExportSink<MaterialFieldT<Dim>>& sink)
{
    MaterialFieldT<Dim> vp = RelaxedModulus(material.Kappa(),
                                      material.UnrelaxedCorrectionKappa());
    MaterialFieldT<Dim> rho = HostCopy(material.InvRho());
    real_t* vp_data = vp.Data().HostReadWrite();
    real_t* rho_data = rho.Data().HostReadWrite();
    for (int i = 0; i < vp.Size(); i++) {
        const real_t inv_rho = rho_data[i];
        rho_data[i] = 1.0 / inv_rho;
        vp_data[i] = std::sqrt(vp_data[i] * inv_rho);
    }

    sink("vp", "vp", vp);
    sink("rho", "rho", rho);
    if (material.HasAttenuation()) {
        sink("qinv_kappa", "qinv", Qinv(material.Qkappa()));
    }
}

template <int Dim>
void ExportFields(const ElasticMaterialBaseT<Dim>& material,
                  const ExportSink<MaterialFieldT<Dim>>& sink)
{
    MaterialFieldT<Dim> vp = RelaxedModulus(material.Kappa(),
                                      material.UnrelaxedCorrectionKappa());
    MaterialFieldT<Dim> vs = RelaxedModulus(material.Mu(),
                                      material.UnrelaxedCorrectionMu());
    MaterialFieldT<Dim> rho = HostCopy(material.Rho());
    real_t* vp_data = vp.Data().HostReadWrite();
    real_t* vs_data = vs.Data().HostReadWrite();
    const real_t* rho_data = rho.Data().HostRead();
    for (int i = 0; i < vp.Size(); i++) {
        const real_t kappa = vp_data[i], mu = vs_data[i];
        real_t vp2;
        // 2D plane strain: kappa = lambda + mu, so vp^2 = (kappa + mu) / rho.
        if constexpr (Dim == 2) { vp2 = (kappa + mu) / rho_data[i]; }
        else { vp2 = (kappa + (4.0 / 3.0) * mu) / rho_data[i]; }
        const real_t vs2 = mu / rho_data[i];
        vp_data[i] = std::sqrt(vp2);
        vs_data[i] = std::sqrt(vs2);
    }

    sink("vp", "vp", vp);
    sink("vs", "vs", vs);
    sink("rho", "rho", rho);
    if (material.HasAttenuation()) {
        sink("qinv_kappa", "qinv", Qinv(material.Qkappa()));
        sink("qinv_mu", "qinv", Qinv(material.Qmu()));
    }
}

template void ExportFields(const AcousticMaterialBase2D&, const ExportSink<MaterialField>&);
template void ExportFields(const AcousticMaterialBase3D&, const ExportSink<MaterialField3D>&);
template void ExportFields(const ElasticMaterialBase2D&, const ExportSink<MaterialField>&);
template void ExportFields(const ElasticMaterialBase3D&, const ExportSink<MaterialField3D>&);

}  // namespace SEM
