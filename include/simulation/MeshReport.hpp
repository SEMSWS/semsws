// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file MeshReport.hpp
 * @brief The per-element report of a mesh and its material: size, CFL step,
 *        points per wavelength, aspect ratio and det(J), per attribute.
 *
 * Shared by `semsws --check` and `evaluate_mesh`, and built on the same
 * ElementDtMax / ElementPpw the solver's checks use, so a mesh reads the same
 * everywhere it is measured. Collective; rank 0 prints.
 */

#ifndef SEM_SIMULATION_MESH_REPORT_HPP
#define SEM_SIMULATION_MESH_REPORT_HPP

#include <mfem.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "material/MaterialBase.hpp"
#include "util/ElementMetrics.hpp"

namespace SEM {

struct MeshReportOptions {
    real_t cfl_factor = 0.3;
    real_t max_freq   = 0.0;
    real_t ppw        = 5.0;
    /// "<prefix>_<metric>.csv" histograms when not empty.
    std::string histogram_prefix;
    int nbins = 50;
    /// Named in the histogram headers.
    std::string config_file;
};

namespace mesh_report {

/// min / max / mean / std of one metric over every element of every rank.
struct Stats {
    real_t min_val = std::numeric_limits<real_t>::max();
    real_t max_val = std::numeric_limits<real_t>::lowest();
    double sum = 0.0, sum_sq = 0.0;
    long long count = 0;

    void Add(real_t v) {
        min_val = std::min(min_val, v);
        max_val = std::max(max_val, v);
        sum += v;
        sum_sq += static_cast<double>(v) * v;
        count++;
    }
    Stats Reduce(MPI_Comm comm) const {
        Stats g;
        MPI_Allreduce(&min_val, &g.min_val, 1, MFEM_MPI_REAL_T, MPI_MIN, comm);
        MPI_Allreduce(&max_val, &g.max_val, 1, MFEM_MPI_REAL_T, MPI_MAX, comm);
        MPI_Allreduce(&sum, &g.sum, 1, MPI_DOUBLE, MPI_SUM, comm);
        MPI_Allreduce(&sum_sq, &g.sum_sq, 1, MPI_DOUBLE, MPI_SUM, comm);
        MPI_Allreduce(&count, &g.count, 1, MPI_LONG_LONG, MPI_SUM, comm);
        return g;
    }
    double Mean() const { return count > 0 ? sum / count : 0.0; }
    /// A uniform metric's E[x^2] - E[x]^2 rounds to a tiny negative, whose
    /// square root printed as -nan.
    double Std() const {
        if (count <= 1) return 0.0;
        const double m = Mean();
        return std::sqrt(std::max(0.0, sum_sq / count - m * m));
    }
};

inline void WriteHistogram(const std::string& path, const std::string& metric,
                           const std::vector<real_t>& vals, const Stats& g,
                           const MeshReportOptions& o, MPI_Comm comm, int rank) {
    const int n = o.nbins;
    const real_t width = g.max_val > g.min_val ? (g.max_val - g.min_val) / n : 1.0;
    std::vector<long long> local(n, 0), global(n, 0);
    for (real_t v : vals) {
        const int b = static_cast<int>((v - g.min_val) / width);
        local[std::max(0, std::min(n - 1, b))]++;
    }
    MPI_Reduce(local.data(), global.data(), n, MPI_LONG_LONG, MPI_SUM, 0, comm);
    if (rank != 0) return;
    std::ofstream ofs(path);
    ofs << "# evaluate_mesh histogram: " << metric << "\n";
    ofs << "# config: " << o.config_file << ", f_max: " << o.max_freq << " Hz\n";
    ofs << "# bins: " << n << ", total_elements: " << g.count << "\n";
    ofs << "bin_low,bin_high,count,fraction\n";
    for (int i = 0; i < n; i++) {
        const real_t low = g.min_val + i * width;
        ofs << low << "," << low + width << "," << global[i] << ","
            << (g.count > 0 ? static_cast<double>(global[i]) / g.count : 0.0) << "\n";
    }
}

}  // namespace mesh_report

/// An element's slowest or fastest wave speed, by local element number.
using ElementVelocity = std::function<real_t(int)>;

/**
 * @brief Measure every element of `mesh` and print the report, with the
 *        element velocities given per element.
 *
 * For a mesh no single material is built on: refine_mesh's coupled parent,
 * whose velocities come from each side's material.
 *
 * @param label Heading of the report: "" for a single-physics run, "fluid" or
 *              "solid" for a side of a coupled one (also the histogram suffix).
 */
template<int Dim>
void ReportMesh(mfem::ParMesh& mesh, int order, const ElementVelocity& v_min_of,
                const ElementVelocity& v_max_of, const MeshReportOptions& o,
                MPI_Comm comm, const std::string& label = "") {
    using mesh_report::Stats;
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    const int ne = mesh.GetNE();

    static mfem::IntegrationRules gll_rules(0, mfem::Quadrature1D::GaussLobatto);
    mfem::DenseMatrix jac(Dim);

    std::vector<real_t> h_v(ne), dt_v(ne), ppw_v(ne), aspr_v(ne), detj_v(ne);
    Stats h_s, dt_s, ppw_s, aspr_s, detj_s;
    long long below = 0;
    real_t worst = std::numeric_limits<real_t>::max();
    int worst_e = -1;

    int max_attr = 0;
    for (int e = 0; e < ne; e++) max_attr = std::max(max_attr, mesh.GetAttribute(e));
    MPI_Allreduce(MPI_IN_PLACE, &max_attr, 1, MPI_INT, MPI_MAX, comm);
    // Per attribute, indexed attribute-1: count, then the extremes.
    std::vector<long long> a_count(max_attr, 0);
    std::vector<real_t> a_ppw(max_attr, std::numeric_limits<real_t>::max());
    std::vector<real_t> a_dt(max_attr, std::numeric_limits<real_t>::max());
    std::vector<real_t> a_vmin(max_attr, std::numeric_limits<real_t>::max());
    std::vector<real_t> a_vmax(max_attr, 0.0);

    for (int e = 0; e < ne; e++) {
        const real_t v_max = v_max_of(e);
        const real_t v_min = v_min_of(e);
        const real_t dt = ElementDtMax<Dim>(mesh, e, order, v_max, o.cfl_factor);
        const real_t ppw = ElementPpw(mesh, e, order, v_min, o.max_freq);

        // Shape at every GLL point: the worst singular-value ratio and det(J).
        const mfem::IntegrationRule& ir =
            gll_rules.Get(mesh.GetElementBaseGeometry(e), 2 * order - 1);
        real_t aspr = 1.0, detj = std::numeric_limits<real_t>::max();
        for (int q = 0; q < ir.GetNPoints(); q++) {
            mesh.GetElementJacobian(e, jac, &ir.IntPoint(q));
            const real_t s_max = jac.CalcSingularvalue(0);
            const real_t s_min = jac.CalcSingularvalue(Dim - 1);
            aspr = std::max(aspr, s_min > 0 ? s_max / s_min : real_t(1e30));
            detj = std::min(detj, jac.Det());
        }

        h_v[e] = mesh.GetElementSize(e, 2);
        dt_v[e] = dt;
        ppw_v[e] = ppw;
        aspr_v[e] = aspr;
        detj_v[e] = detj;
        h_s.Add(h_v[e]);
        dt_s.Add(dt);
        ppw_s.Add(ppw);
        aspr_s.Add(aspr);
        detj_s.Add(detj);
        if (ppw < o.ppw) below++;
        if (ppw < worst) { worst = ppw; worst_e = e; }

        const int a = mesh.GetAttribute(e) - 1;
        a_count[a]++;
        a_ppw[a] = std::min(a_ppw[a], ppw);
        a_dt[a] = std::min(a_dt[a], dt);
        a_vmin[a] = std::min(a_vmin[a], v_min);
        a_vmax[a] = std::max(a_vmax[a], v_max);
    }

    const Stats h_g = h_s.Reduce(comm), dt_g = dt_s.Reduce(comm),
                ppw_g = ppw_s.Reduce(comm), aspr_g = aspr_s.Reduce(comm),
                detj_g = detj_s.Reduce(comm);
    MPI_Allreduce(MPI_IN_PLACE, &below, 1, MPI_LONG_LONG, MPI_SUM, comm);
    const auto reduce = [&](auto& v, MPI_Datatype t, MPI_Op op) {
        MPI_Reduce(rank == 0 ? MPI_IN_PLACE : v.data(), v.data(),
                   static_cast<int>(v.size()), t, op, 0, comm);
    };
    reduce(a_count, MPI_LONG_LONG, MPI_SUM);
    reduce(a_ppw, MFEM_MPI_REAL_T, MPI_MIN);
    reduce(a_dt, MFEM_MPI_REAL_T, MPI_MIN);
    reduce(a_vmin, MFEM_MPI_REAL_T, MPI_MIN);
    reduce(a_vmax, MFEM_MPI_REAL_T, MPI_MAX);

    // The worst element's centre, sent to rank 0 by its owner so the report
    // prints in order.
    struct { double ppw; int rank; } mine{worst, rank}, at{};
    if (worst_e < 0) mine.ppw = 1e30;
    MPI_Allreduce(&mine, &at, 1, MPI_DOUBLE_INT, MPI_MINLOC, comm);
    double centre[3] = {0.0, 0.0, 0.0};
    if (rank == at.rank && worst_e >= 0) {
        mfem::Vector c(Dim);
        mesh.GetElementCenter(worst_e, c);
        for (int d = 0; d < Dim; d++) centre[d] = c(d);
        if (rank != 0) MPI_Send(centre, 3, MPI_DOUBLE, 0, 0, comm);
    }
    if (rank == 0 && at.rank != 0) {
        MPI_Recv(centre, 3, MPI_DOUBLE, at.rank, 0, comm, MPI_STATUS_IGNORE);
    }

    if (rank == 0) {
        std::ostream& os = std::cout;
        const std::string title = label.empty() ? "Mesh report" : "Mesh report: " + label;
        os << "\n" << title << "\n" << std::string(title.size(), '=') << "\n";
        os << "Mesh: " << h_g.count << " elements, dimension " << Dim << "\n";
        os << "Order: " << order << ", CFL factor: " << o.cfl_factor
           << ", f_max: " << o.max_freq << " Hz, PPW target: " << o.ppw << "\n";
        os << "\nPer-element statistics:\n" << std::setw(18) << ""
           << std::setw(12) << "min" << std::setw(12) << "max"
           << std::setw(12) << "mean" << std::setw(12) << "std" << "\n";
        const auto row = [&](const char* name, const Stats& s) {
            os << "  " << std::setw(14) << std::left << name << std::right
               << std::scientific << std::setprecision(3)
               << std::setw(12) << s.min_val << std::setw(12) << s.max_val
               << std::setw(12) << s.Mean() << std::setw(12) << s.Std() << "\n";
        };
        row("h [m]", h_g);
        row("dt_CFL [s]", dt_g);
        row("PPW", ppw_g);
        row("Aspect ratio", aspr_g);
        row("det(J)", detj_g);
        os << "\nCFL: dt_max " << std::scientific << std::setprecision(4)
           << dt_g.min_val << " s\n";
        os << "PPW: worst " << std::fixed << std::setprecision(2) << at.ppw
           << " at (";
        for (int d = 0; d < Dim; d++) os << (d ? ", " : "") << centre[d];
        os << "); below " << std::setprecision(1) << o.ppw << ": " << below
           << " / " << h_g.count << " (" << std::setprecision(2)
           << (h_g.count > 0 ? 100.0 * below / h_g.count : 0.0) << "%)\n";
        os << "\nPer attribute:\n";
        for (int a = 0; a < max_attr; a++) {
            if (a_count[a] == 0) continue;
            // The extremes of the element velocity over the attribute, not a
            // Vp/Vs pair: an acoustic attribute has only Vp.
            os << "  Attr " << a + 1 << ": " << a_count[a] << " elems"
               << ", v_max=" << std::fixed << std::setprecision(0) << a_vmax[a]
               << ", v_min=" << a_vmin[a]
               << ", PPW_min=" << std::setprecision(1) << a_ppw[a]
               << ", dt_min=" << std::scientific << std::setprecision(2) << a_dt[a]
               << "\n";
        }
        os << std::defaultfloat << std::flush;
    }

    if (!o.histogram_prefix.empty()) {
        const std::string p = o.histogram_prefix + (label.empty() ? "" : "_" + label);
        using mesh_report::WriteHistogram;
        WriteHistogram(p + "_element_size.csv", "element_size", h_v, h_g, o, comm, rank);
        WriteHistogram(p + "_dt_cfl.csv", "dt_CFL", dt_v, dt_g, o, comm, rank);
        WriteHistogram(p + "_ppw.csv", "PPW", ppw_v, ppw_g, o, comm, rank);
        WriteHistogram(p + "_aspect_ratio.csv", "aspect_ratio", aspr_v, aspr_g, o, comm, rank);
        WriteHistogram(p + "_jacobian_det.csv", "jacobian_det", detj_v, detj_g, o, comm, rank);
        if (rank == 0) {
            std::cout << "Histograms: " << p << "_{element_size,dt_cfl,ppw,"
                         "aspect_ratio,jacobian_det}.csv\n";
        }
    }
}

/// Measure every element of `mesh` with `material` and print the report.
template<int Dim>
void ReportMesh(mfem::ParMesh& mesh, int order, const MaterialBase& material,
                const MeshReportOptions& o, MPI_Comm comm,
                const std::string& label = "") {
    ReportMesh<Dim>(
        mesh, order, [&](int e) { return material.GetElementMinVelocity(e); },
        [&](int e) { return material.GetElementMaxVelocity(e); }, o, comm, label);
}

}  // namespace SEM

#endif  // SEM_SIMULATION_MESH_REPORT_HPP
