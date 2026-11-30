// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file lbfgs_direction.cpp
 * @brief Compute L-BFGS search direction using two-loop recursion
 *
 * Given the current gradient and (optionally) L-BFGS history,
 * computes the search direction d = H^{-1} g (ascent direction).
 * The output is compatible with update_model, which does m - step * d/max|d|.
 *
 * A 1/Q field differences 1/m instead of m, because the attenuation step is
 * taken in Q -- `qinv_kappa` holds 1/Q. This is read from the current model's
 * `quantity` attribute ("qinv"), not a flag, so it cannot be set here and
 * forgotten on the update, or the reverse. It has to match what the driver
 * did to the gradient: y differences
 * dJ/d(1/m) there, so s must difference 1/m here. Pairing a gradient in one
 * variable with a displacement in another leaves y . s a mixture of two
 * spaces, and that number gates the history below and scales every rho in the
 * two-loop recursion. It does not fail loudly -- the curvature test still
 * passes, the line search still accepts, and the run simply stops making
 * progress for a reason no log records.
 *
 * With `--space log` the secant differences ln m instead, on every field and
 * whatever its quantity: s = ln m_k - ln m_{k-1}. That is the pairing for a
 * gradient in d ln m (the kernel times m, which the driver forms under
 * `optimizer.parameterization: log`), and it is what `update_model --space
 * log` steps. It replaces the 1/Q secant rather than adding to it, since
 * ln Q = -ln(1/Q). A DOF where either model is not positive has no ln and
 * contributes nought to the pair, as the 1/Q guard below does for 1/m.
 *
 * Iteration 0 (no history): outputs gradient as-is (steepest descent fallback).
 * Iteration k > 0: updates history with new {s, y} pair, then two-loop recursion.
 *
 * Usage:
 *   mpirun -np N lbfgs_direction \
 *       --config sim.yaml \
 *       --gradient g_k.bp \
 *       --prev-gradient g_{k-1}.bp \
 *       --prev-model m_{k-1}.bp \
 *       --current-model m_k.bp \
 *       --history history.bp \
 *       --output direction.bp \
 *       --output-history history.bp \
 *       --memory 10
 *
 *   For k=0, only --gradient, --output, --output-history are needed.
 *   The three --prev-gradient/--prev-model/--current-model come together or
 *   not at all. The history keeps the newest --memory pairs, so a lower
 *   --memory trims an existing one. --history and --output-history may be the
 *   same path: the new history is written beside it and renamed into place,
 *   so a run that dies mid-write leaves the old one whole.
 */

#include "material/ADIOS2IO.hpp"
#include "material/MaterialField.hpp"
#include "config/YamlConfig.hpp"
#include "integ/core/SEMGeometry.hpp"
#include "config/ConfigLoaders.hpp"
#include "material/AttributeMask.hpp"
#include "ToolArgs.hpp"
#include "ToolField.hpp"
#include "ToolMain.hpp"
#include <mfem.hpp>
#include <iostream>
#include <iomanip>
#include <string>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <vector>

using namespace SEM;
using namespace mfem;

/// Inner product of two model-space fields.
///
/// The fields contracted here are sensitivity kernels and model differences,
/// and kernels are stored as **densities** -- the accumulation carries no
/// quadrature weight, and `dJ/dm_q = w_q detJ_q K_q`. So the pairing that
/// matches them is `sum_q m_q a_q b_q`, which is what `field_dot` reports as
/// DOT_WEIGHTED; `FD_VERIFICATION.md` section 8 has the convention and the
/// finite-difference measurement that pins it.
///
/// A plain sum was used here for a long time, and on a uniform Cartesian mesh
/// it makes no difference: every scalar in the two-loop recursion is a *ratio*
/// of two inner products, so any constant rescaling of the metric cancels, and
/// with `detJ` constant the only variation left in `m_q` is the GLL weight
/// pattern, which repeats every element and averages out against a field
/// smooth on that scale. Measured -- the two directions agree to 1e-16 for
/// fields correlated over one element or more, and differ by 46 degrees only
/// for node-level white noise. On a distorted or graded mesh that argument
/// fails: `detJ` then varies at the element scale and beyond, which is exactly
/// the low-frequency component that does not cancel.
static double GlobalDot(const Vector& a, const Vector& b, MPI_Comm comm,
                        const Vector& measure) {
    RequireSameSize(b.Size(), a.Size(), "GlobalDot operand", "the other");
    RequireSameSize(a.Size(), measure.Size(), "GlobalDot operand",
                    "the config's quadrature measure");
    const real_t* a_data = a.HostRead();
    const real_t* b_data = b.HostRead();
    const real_t* m_data = measure.HostRead();
    // **Accumulated and reduced in double whatever `real_t` is.** Every term
    // carries the sign of `a_q b_q`, and `y . s` is a curvature: the
    // cancellation is what the number means, not an accident. Summing a
    // cancelling series at working precision loses digits in proportion to
    // sum|term| / |sum term|, and `rho = 1/(y . s)` and
    // `gamma = (y . s)/(y . y)` are built from the result, so the loss lands
    // straight in the search direction, while the curvature test still passes.
    //
    // A deliberate exception to "never hardcode `double`, always use `real_t`":
    // the rule is about how fields are stored and contracted, and a reduction
    // accumulator is meant to be wider than the data it sums. The operands
    // and the return value stay `real_t`; only the accumulation is widened.
    double local_dot = 0.0;
    for (int i = 0; i < a.Size(); i++) {
        local_dot += static_cast<double>(m_data[i])
                   * static_cast<double>(a_data[i])
                   * static_cast<double>(b_data[i]);
    }
    double global_dot = 0.0;
    MPI_Allreduce(&local_dot, &global_dot, 1, MPI_DOUBLE, MPI_SUM, comm);
    return global_dot;
}

static int Main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);

    std::string gradient_file, prev_gradient_file;
    std::string prev_model_file, current_model_file;
    std::string history_file, output_file, output_history_file;
    std::string config_file;
    Freeze freeze;
    std::string device_str = "cpu";
    int memory = 10;
    std::string space_str = "linear";

    ToolArgs args("lbfgs_direction", argc, argv);
    args.Usage(
        "Usage: lbfgs_direction --gradient G.bp --output D.bp "
        "--output-history H.bp\n"
        "  [--prev-gradient PG.bp --prev-model PM.bp "
        "--current-model CM.bp]\n"
        "  [--history H_in.bp] [--memory M] [--space linear|log] "
        "[--device D (ignored: host only)]\n"
        "  [--config C.yaml] [--freeze-attr IDs]  (elements of these "
        "attributes: zero in the\n"
        "      gradient, every secant pair and the direction, so they "
        "add nothing to a dot product)\n");
    args.Add({"--gradient"}, gradient_file);
    args.Add({"--prev-gradient"}, prev_gradient_file);
    args.Add({"--prev-model"}, prev_model_file);
    args.Add({"--current-model"}, current_model_file);
    args.Add({"--history"}, history_file);
    args.Add({"--output"}, output_file);
    args.Add({"--output-history"}, output_history_file);
    args.Add({"--memory"}, memory);
    args.Add({"--space"}, space_str);
    // Accepted because the driver passes --device to every tool; this one
    // runs on the host and builds no Device.
    args.Add({"--device"}, device_str);
    args.Add({"--config"}, config_file);
    args.Add({"--freeze-attr"}, freeze.Attrs());
    if (!args.Parse()) { return args.ExitCode(); }

    if (freeze.Any() && config_file.empty()) {
        return args.Fail("--freeze-attr requires --config");
    }
    if (memory < 1) {
        return args.Fail("--memory is the number of pairs kept and has to be "
                         "at least 1");
    }
    // A pair needs all three; some without the others is refused.
    const int n_prev = !prev_gradient_file.empty() + !prev_model_file.empty()
                     + !current_model_file.empty();
    if (n_prev != 0 && n_prev != 3) {
        return args.Fail("--prev-gradient, --prev-model and --current-model "
                         "come together or not at all");
    }
    const bool have_prev = (n_prev == 3);

    if (space_str != "linear" && space_str != "log") {
        if (Mpi::Root()) {
            std::cerr << "Error: --space " << space_str
                      << " is not a space the secant can be taken in "
                         "(linear | log)\n";
        }
        return 1;
    }
    const bool log_space = (space_str == "log");

    // Inner products need the quadrature measure, and the measure needs the
    // mesh. The tool contracts sensitivity kernels, which are stored as
    // densities -- `dJ/dm_q = w_q detJ_q K_q` -- so `sum_q m_q a_q b_q` is the
    // pairing that matches them, and a plain sum is a different metric, not a
    // harmless approximation to this one (FD_VERIFICATION.md section 8.3).
    //
    // There is deliberately no unweighted fallback. It would land in whichever
    // runs happened to omit --config, and the caller captures stdout and
    // stderr and discards them unless the tool fails, so a warning would never
    // be seen. Refusing is the only way this gets noticed.
    //
    // Iteration 0 is exempt because it takes no inner product at all: with no
    // history and no secant pair the gradient is copied through, so there is
    // nothing to weight and no reason to load a mesh.
    const bool takes_inner_products = !history_file.empty() || have_prev;
    if (takes_inner_products && config_file.empty()) {
        if (Mpi::Root()) {
            std::cerr << "Error: --config is required whenever there is a "
                         "history or a new secant pair.\n"
                         "       The two-loop recursion contracts density "
                         "fields, so its inner products\n"
                         "       carry the quadrature measure w*detJ, and that "
                         "needs the mesh.\n"
                         "       (Not needed on the first iteration, which "
                         "copies the gradient through.)"
                      << std::endl;
        }
        return 1;
    }

    if (gradient_file.empty() || output_file.empty() || output_history_file.empty()) {
        return args.Fail("--gradient, --output and --output-history are required");
    }


    MPI_Comm comm = MPI_COMM_WORLD;

    // Load current gradient
    if (Mpi::Root()) {
        std::cout << "Loading gradient: " << gradient_file << std::endl;
    }
    MaterialField grad_field = LoadFieldBP(gradient_file, "data", comm);
    Vector& g_k = grad_field.Data();
    const int n = g_k.Size();

    // Frozen attributes. With `--freeze-attr`, the gradient, every secant
    // pair (s, y) and the final direction are zeroed element by element in
    // the frozen elements, so they take no part in any inner product. As long
    // as update_model freezes the same list these are no-ops, but they guard
    // against a bounds clamp or floating-point noise leaking into the history.
    const bool has_freeze = freeze.Any();
    // Declared here because the masks below outlive the block that
    // builds it; SemSpace owns all three pieces so one declaration does.
    SemSpace space;
    ParFiniteElementSpace* fes_ptr = nullptr;

    auto mask_vec_inplace = [&](Vector& v) { freeze.Zero(v); };

    // The mesh is needed for the quadrature measure as well as for
    // --freeze-attr, so build it whenever a config is given.
    const bool want_mesh = has_freeze || !config_file.empty();
    Vector measure_vec;

    if (want_mesh) {
        space = LoadToolSpace(config_file, comm);
        fes_ptr = space.fes.get();

        {
            const std::vector<double> m = GllMeasure(*fes_ptr);
            measure_vec.SetSize(static_cast<int>(m.size()));
            real_t* md = measure_vec.HostWrite();
            for (size_t i = 0; i < m.size(); ++i) { md[i] = static_cast<real_t>(m[i]); }
        }
        RequireSameSize(g_k.Size(), measure_vec.Size(),
                        "gradient " + gradient_file,
                        "the space of " + config_file);
        if (has_freeze) {
            if (!freeze.Setup(*fes_ptr, "lbfgs_direction")) { return 1; }
            // Mask incoming gradient defensively (should already be masked by
            // the gradient pipeline, but guard against upstream changes).
            mask_vec_inplace(g_k);
        }
    }

    // Load or create history
    std::vector<Vector> hist_s, hist_y;
    int hist_iteration = 0;

    if (!history_file.empty()) {
        if (Mpi::Root()) {
            std::cout << "Loading history: " << history_file << std::endl;
        }
        LBFGSHistory hist = LoadLBFGSHistoryBP(history_file, comm);
        hist_s = std::move(hist.s);
        hist_y = std::move(hist.y);
        hist_iteration = hist.iteration;
        // Re-mask any history entries inherited from a run that didn't have
        // active_attributes set. Idempotent if already masked.
        if (has_freeze) {
            for (auto& s : hist_s) mask_vec_inplace(s);
            for (auto& y : hist_y) mask_vec_inplace(y);
        }
        if (Mpi::Root()) {
            std::cout << "  History pairs: " << hist_s.size()
                      << ", iteration: " << hist_iteration << std::endl;
        }
    }

    // If we have previous iteration data, compute new s and y pair
    if (have_prev) {
        if (Mpi::Root()) {
            std::cout << "Computing new s, y pair..." << std::endl;
        }

        // s_{k-1} = m_k - m_{k-1}
        MaterialField prev_model = LoadFieldBP(prev_model_file, "data", comm);
        MaterialField curr_model = LoadFieldBP(current_model_file, "data", comm);
        const Vector& m_prev = prev_model.Data();
        const Vector& m_curr = curr_model.Data();

        // A 1/Q model differences its reciprocal, so the secant is in Q --
        // see the header. The quantity attribute is what says a field is
        // 1/Q, so the choice comes from the model file, matching what
        // update_model reads on the same file.
        //
        // `--space log` replaces it with ln m on every field; see the header.
        const bool reciprocal_secant = !log_space &&
            (ReadFieldQuantityBP(current_model_file, comm) == "qinv");

        RequireSameSize(m_prev.Size(), n, prev_model_file, gradient_file);
        RequireSameSize(m_curr.Size(), n, current_model_file, gradient_file);

        Vector s_new(n);
        const real_t* m_prev_data = m_prev.HostRead();
        const real_t* m_curr_data = m_curr.HostRead();
        real_t* s_data = s_new.HostWrite();
        for (int i = 0; i < n; i++) {
            if (log_space) {
                // Same guard as the reciprocal one below, for ln.
                s_data[i] = (m_curr_data[i] > 0.0 && m_prev_data[i] > 0.0)
                    ? std::log(m_curr_data[i]) - std::log(m_prev_data[i])
                    : 0.0;
            } else if (reciprocal_secant) {
                // A DOF the step never writes to can hold a value with no
                // reciprocal -- ReciprocalQ leaves nought where the model said
                // nothing, and a frozen region is not required to be positive.
                // Such a DOF is masked out of the pair a few lines below
                // anyway, but the mask is a no-op without --freeze-attr, so
                // the guard has to be here to keep an inf out of the dot
                // products.
                s_data[i] = (m_curr_data[i] > 0.0 && m_prev_data[i] > 0.0)
                    ? 1.0 / m_curr_data[i] - 1.0 / m_prev_data[i]
                    : 0.0;
            } else {
                s_data[i] = m_curr_data[i] - m_prev_data[i];
            }
        }

        // y_{k-1} = g_k - g_{k-1}
        MaterialField prev_grad = LoadFieldBP(prev_gradient_file, "data", comm);
        const Vector& g_prev = prev_grad.Data();

        RequireSameSize(g_prev.Size(), n, prev_gradient_file, gradient_file);

        Vector y_new(n);
        const real_t* g_k_data = g_k.HostRead();
        const real_t* g_prev_data = g_prev.HostRead();
        real_t* y_data = y_new.HostWrite();
        for (int i = 0; i < n; i++) {
            y_data[i] = g_k_data[i] - g_prev_data[i];
        }

        // Mask new s, y pair so the secant pair stays zero outside the
        // active attributes. This is the primary guard: even if bounds
        // clamping or numerical noise perturbed m in frozen elements,
        // re-zeroing here keeps the L-BFGS history clean.
        mask_vec_inplace(s_new);
        mask_vec_inplace(y_new);

        // Curvature condition: y * s > 0
        double ys = GlobalDot(y_new, s_new, comm, measure_vec);
        if (Mpi::Root()) {
            std::cout << "  y * s = " << std::scientific
                      << std::setprecision(12) << ys
                      << std::defaultfloat << std::endl;
        }

        if (ys > 0.0) {
            hist_s.push_back(std::move(s_new));
            hist_y.push_back(std::move(y_new));
            if (Mpi::Root()) {
                std::cout << "  Added pair to history (total: "
                          << hist_s.size() << ")" << std::endl;
            }
        } else {
            if (Mpi::Root()) {
                std::cout << "  Skipped: curvature condition not satisfied "
                          << "(y*s = " << ys << " <= 0)" << std::endl;
            }
        }
    }

    // The newest `memory` pairs: the oldest go, whether the pair just added
    // overflowed the history or --memory is lower than when it was written.
    const std::size_t keep = static_cast<std::size_t>(memory);
    if (hist_s.size() > keep) {
        const auto drop = static_cast<std::ptrdiff_t>(hist_s.size() - keep);
        hist_s.erase(hist_s.begin(), hist_s.begin() + drop);
        hist_y.erase(hist_y.begin(), hist_y.begin() + drop);
    }

    // Compute search direction
    Vector direction(n);
    const int m_pairs = static_cast<int>(hist_s.size());

    if (m_pairs == 0) {
        // No history: steepest descent (output gradient as-is)
        if (Mpi::Root()) {
            std::cout << "No history: using gradient (steepest descent)" << std::endl;
        }
        const real_t* g_data = g_k.HostRead();
        real_t* d_data = direction.HostWrite();
        for (int i = 0; i < n; i++) {
            d_data[i] = g_data[i];
        }
    } else {
        // Two-loop recursion
        if (Mpi::Root()) {
            std::cout << "Two-loop recursion with " << m_pairs
                      << " pairs..." << std::endl;
        }

        // q = g_k (copy)
        Vector q(n);
        const real_t* g_data = g_k.HostRead();
        real_t* q_data = q.HostWrite();
        for (int i = 0; i < n; i++) {
            q_data[i] = g_data[i];
        }

        // Forward loop: newest to oldest
        // Double, like `GlobalDot` returns: `alpha[j] - beta` in the backward
        // loop is a difference of two nearly equal numbers, so the recursion
        // cancels a second time after the inner products already did.
        std::vector<double> rho(m_pairs);
        std::vector<double> alpha(m_pairs);

        for (int j = m_pairs - 1; j >= 0; j--) {
            double ys = GlobalDot(hist_y[j], hist_s[j], comm, measure_vec);
            rho[j] = (ys > 0.0) ? 1.0 / ys : 0.0;

            alpha[j] = rho[j] * GlobalDot(hist_s[j], q, comm, measure_vec);

            // q = q - alpha[j] * y[j]
            q_data = q.HostReadWrite();
            const real_t* y_data = hist_y[j].HostRead();
            for (int i = 0; i < n; i++) {
                q_data[i] = static_cast<real_t>(
                    q_data[i] - alpha[j] * static_cast<double>(y_data[i]));
            }
        }

        // Initial Hessian scaling: gamma = (y_newest * s_newest) / (y_newest * y_newest)
        double ys_newest = GlobalDot(hist_y[m_pairs - 1], hist_s[m_pairs - 1], comm, measure_vec);
        double yy_newest = GlobalDot(hist_y[m_pairs - 1], hist_y[m_pairs - 1], comm, measure_vec);
        double gamma = (yy_newest > 0.0) ? ys_newest / yy_newest : 1.0;

        if (Mpi::Root()) {
            std::cout << "  Initial Hessian scaling gamma = " << std::scientific
                      << std::setprecision(12) << gamma
                      << std::defaultfloat << std::endl;
        }

        // r = gamma * q
        real_t* r_data = direction.HostWrite();
        const real_t* q_read = q.HostRead();
        for (int i = 0; i < n; i++) {
            r_data[i] = static_cast<real_t>(
                gamma * static_cast<double>(q_read[i]));
        }

        // Backward loop: oldest to newest
        for (int j = 0; j < m_pairs; j++) {
            double beta = rho[j] * GlobalDot(hist_y[j], direction, comm, measure_vec);

            r_data = direction.HostReadWrite();
            const real_t* s_data = hist_s[j].HostRead();
            const double ab = alpha[j] - beta;
            for (int i = 0; i < n; i++) {
                r_data[i] = static_cast<real_t>(
                    r_data[i] + ab * static_cast<double>(s_data[i]));
            }
        }

        if (Mpi::Root()) {
            std::cout << "  Two-loop recursion complete" << std::endl;
        }
    }

    // Defensive final mask: if s, y, g were all masked the recursion can only
    // produce zero in frozen elements by linear combination, but accumulated
    // floating-point error can leave tiny nonzeros — eliminate them here.
    mask_vec_inplace(direction);

    // Save direction as MaterialField (reuse gradient's metadata)
    if (Mpi::Root()) {
        std::cout << "Saving direction: " << output_file << std::endl;
    }
    MaterialField dir_field = grad_field;  // copy metadata
    Vector& dir_data_vec = dir_field.Data();
    const real_t* dir_src = direction.HostRead();
    real_t* dir_dst = dir_data_vec.HostWrite();
    for (int i = 0; i < n; i++) {
        dir_dst[i] = dir_src[i];
    }
    SaveFieldLikeBP(output_file, "data", dir_field, gradient_file,
                    comm, ReadFieldQuantityBP(gradient_file, comm));

    // Save updated history
    if (Mpi::Root()) {
        std::cout << "Saving history: " << output_history_file
                  << " (" << hist_s.size() << " pairs)" << std::endl;
    }
    // The driver reads and writes the history at one path. Written beside it
    // and swapped in, so a crash cannot take the old one with it: while the
    // new one is written the old one is untouched, and between the two
    // renames the old one is whole at `.old` and the new one at `.tmp`.
    const std::string tmp = output_history_file + ".tmp";
    const std::string old = output_history_file + ".old";
    if (Mpi::Root()) { std::filesystem::remove_all(tmp); }
    MPI_Barrier(comm);
    SaveLBFGSHistoryBP(tmp, hist_s, hist_y, hist_iteration + 1, comm);
    MPI_Barrier(comm);  // every rank's part is on disk before the swap
    int renamed = 1;
    if (Mpi::Root()) {
        std::error_code ec;
        std::filesystem::remove_all(old, ec);
        const bool had = std::filesystem::exists(output_history_file);
        renamed = (!had || std::rename(output_history_file.c_str(), old.c_str()) == 0)
               && std::rename(tmp.c_str(), output_history_file.c_str()) == 0;
        if (renamed) { std::filesystem::remove_all(old, ec); }
    }
    MPI_Bcast(&renamed, 1, MPI_INT, 0, comm);
    if (!renamed) {
        if (Mpi::Root()) {
            std::cerr << "lbfgs_direction: cannot move " << tmp << " to "
                      << output_history_file << std::endl;
        }
        return 1;
    }

    if (Mpi::Root()) {
        std::cout << "Done." << std::endl;
    }

    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
