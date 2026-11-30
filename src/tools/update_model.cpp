// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file update_model.cpp
 * @brief Update model parameters using a descent direction
 *
 * Reads a model and direction (gradient or optimizer output) from ADIOS2 .bp files,
 * applies the update and saves the updated model.
 *
 * Update formula (default):
 *   m_new = m - lr * d / max|d|
 *
 * With --no-normalize:
 *   m_new = m - lr * d
 *
 * lr is the learning rate in physical units (e.g. m/s for Vp), representing
 * the maximum absolute model change per iteration (normalized mode) or a
 * direct step-size multiplier (no-normalize mode).
 *
 * When the model is an attenuation field the step is taken in 1/m rather
 * than m:
 *   1/m_new = 1/m - lr * d / max|d|,  written back as
 *   m_new   = 1 / (1/m - lr * d / max|d|)
 *
 * That is the same number as `m / (1 - lr * m * d / max|d|)`, but it is
 * computed in 1/m and **bounded in 1/m**, which the other form cannot be. A
 * step larger than 1/m itself drives the second form's denominator through
 * nought: m_new comes back negative, and a clamp on m then reads it as an
 * ordinary out-of-range value and pins it to the *opposite* bound -- a DOF
 * the data asked to make Q = 5 is written out as Q = 1000. Subtracting in
 * 1/m and clamping there lands it on the bound it was heading for. The
 * bounds arrive on m, so they swap ends on the way: `--max` on 1/Q is the
 * floor on Q.
 *
 * This is not a flag. The .bp carries a `quantity` attribute, and a 1/Q
 * field says "qinv"; the tool reads only numbers, but that one attribute
 * tells it what the numbers are, so the reciprocal step is chosen there and
 * nowhere for a reader to get wrong. Stepping the reciprocal of 1/Q steps Q
 * itself, and `lr` becomes the amount Q moves in one iteration -- the same
 * kind of number as 40 m/s on a velocity, which is the thing a reader can
 * judge. A cap on 1/Q cannot be judged that way, because the Q it buys goes
 * as Q^2: over the Nankai starting model, one cap of 0.0026 on 1/Q moves Q
 * by 3 at the seafloor and by 317 in the basement.
 *
 * With lr = 3 and d/max|d| = 1 the same cap lands everywhere:
 *   m = 0.029412 (Q = 34)  -> m_new = 0.032258 -> Q = 31.0,  dQ = -3.0
 *   m = 0.0028653 (Q = 349)-> m_new = 0.0028901 -> Q = 346.0, dQ = -3.0
 *
 * The direction has to be dJ/d(1/m) for that to descend -- the driver builds
 * it by multiplying the kernel by m twice and flipping the sign, since
 * d(m)/d(1/m) = -m^2. A run that steps the reciprocal here while feeding a
 * direction in m walks the wrong way, and nothing reports it.
 *
 * Optionally `--config` + `--freeze-attr` keeps the elements of those
 * attributes invariant, bit for bit (no update, no bounds clamp). Used by FWI to freeze regions like a water
 * layer. The normalization is then taken over the kept DOFs alone, so `lr`
 * stays the largest change the step makes to the model.
 *
 * Passing neither is not the same as freezing nothing. The bounds clamp below
 * runs on every DOF it is given, deliberately -- see the comment on the fast
 * path -- so a frozen region whose values sit outside [--min, --max] is pulled
 * to the bound even though its direction is zero and it never moved. A water
 * layer at Q = 10000 against a `vmin` of 1/400 comes out at Q = 400, which is
 * a fifth of the amplitude gone over a 4 km column, in a region the inversion
 * is not allowed to correct.
 *
 * A DOF already on a bound whose step would push it further out is dropped from
 * the max|d| that sets the step (but still stepped and clamped like any other).
 * It cannot move, so letting it set the divisor would shrink every free DOF's
 * step for nothing -- the same reasoning that keeps frozen DOFs out of the
 * scan. See PinnedOutward.
 *
 * With `--space log` the step is taken in ln m instead, for every field:
 *
 *   m_new = m * exp(-lr * d / max|d|)        (or exp(-lr * d) unnormalised)
 *
 * so `lr` is the largest change of ln m, a relative change, and a velocity, a
 * density and an attenuation field are stepped in the same unit. This is what
 * the driver's `optimizer.parameterization: log` asks for, and it is a flag
 * rather than something read off the file because the file cannot say it: a
 * vp.bp is the same file either way. It replaces the reciprocal step of a 1/Q
 * field rather than adding to it: ln Q = -ln(1/Q), so stepping ln of the file
 * already steps ln Q, and the direction it takes is dJ/d ln m of the file's
 * own quantity (the kernel times m, with no sign change). Every DOF the step
 * writes must then be positive -- ln m has to exist -- and the tool stops
 * rather than step a nought or a negative value.
 */

#include "material/ADIOS2IO.hpp"
#include "material/MaterialField.hpp"
#include "config/YamlConfig.hpp"
#include "config/ConfigLoaders.hpp"
#include "material/AttributeMask.hpp"
#include "ToolArgs.hpp"
#include "ToolField.hpp"
#include "ToolMain.hpp"
#include <mfem.hpp>
#include <iostream>
#include <string>
#include <cmath>
#include <cstdlib>
#include <memory>
#include <limits>

using namespace SEM;
using namespace mfem;

// A DOF that sits on a bound and whose step would push it further out is
// clamped straight back, so it never actually moves. If its |d| is the largest
// in the field, normalising by it shrinks every free DOF's step by
// max|d| pinned / max|d| free, as scanning a frozen region would, so the
// pinned ones are dropped from the scan too. The step and the clamp
// below still run on it; only the divisor ignores it.
//
// The sign of "pushes further out" flips with the parameterisation. The
// additive step moves m by -scale*d, so d < 0 raises m and d > 0 lowers it;
// the reciprocal step moves 1/m by -scale*d, so m moves the other way and the
// tests invert. Getting the sign wrong would drop free interior DOFs and pin
// the model instead of freeing it.
static inline bool PinnedOutward(real_t m, real_t d, bool reciprocal,
                                 bool has_min, real_t bmin,
                                 bool has_max, real_t bmax) {
    if (reciprocal) {
        if (has_max && m >= bmax && d > 0.0) return true;
        if (has_min && m <= bmin && d < 0.0) return true;
    } else {
        if (has_max && m >= bmax && d < 0.0) return true;
        if (has_min && m <= bmin && d > 0.0) return true;
    }
    return false;
}

static int Main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);

    std::string model_file, gradient_file, output_file;
    std::string config_file;
    Freeze freeze;
    std::string device_str = "cpu";
    real_t lr = -1.0;             // learning rate (physical units)
    real_t threshold_pct = 0.0;   // default: no threshold
    real_t bound_min = 0.0, bound_max = 0.0;
    // Whether a bound was given, rather than -1 standing in for "no bound".
    // `vmin` is 1/Q_max on an attenuation target, so a floor of nought is a
    // number a user writes down and means, and a sentinel that reads
    // "bound > 0" throws it away without a word.
    bool has_min = false, has_max = false;
    bool normalize = true;
    // The space the step is taken in: `linear` (m itself, or 1/m on a 1/Q
    // field) or `log` (ln m, every field). See the header.
    std::string space_str = "linear";

    ToolArgs args("update_model", argc, argv);
    args.Usage(
        "Usage: update_model --model M.bp --gradient G.bp --output O.bp --lr LR\n"
        "  --lr LR             (max absolute model change, required)\n"
        "  --threshold T       (zero |d| < T% of max|d|, default 0)\n"
        "  --no-normalize      (skip d/max|d| normalization)\n"
        "  --min MIN --max MAX (bounds clamp, optional)\n"
        "  --space linear|log  (log: m * exp(-lr * d), lr a change of ln m;\n"
        "                       default linear)\n"
        "  --config C.yaml     (required only with --freeze-attr)\n"
        "  --freeze-attr IDs   (elements of these attributes: no update, no\n"
        "                       clamp, and out of the max|d| scan)\n"
        "  --device cpu|cuda   (default: cpu)\n");
    args.Add({"--model"}, model_file);
    args.Add({"--gradient"}, gradient_file);
    args.Add({"--output"}, output_file);
    args.Add({"--lr"}, lr);
    args.Add({"--threshold"}, threshold_pct);
    args.Add({"--min"}, bound_min);
    args.Add({"--max"}, bound_max);
    args.Flag({"--no-normalize"}, normalize, false);
    args.Add({"--space"}, space_str);
    args.Add({"--device"}, device_str);
    args.Add({"--config"}, config_file);
    args.Add({"--freeze-attr"}, freeze.Attrs());
    if (!args.Parse()) { return args.ExitCode(); }
    has_min = args.Given("--min");
    has_max = args.Given("--max");

    if (space_str != "linear" && space_str != "log") {
        return args.Fail("--space " + space_str + " is not a space the step "
                         "can be taken in (linear | log)");
    }
    const bool log_space = (space_str == "log");

    if (model_file.empty() || gradient_file.empty() || output_file.empty()) {
        return args.Fail("--model, --gradient and --output are required");
    }
    if (lr <= 0.0) {
        return args.Fail("--lr must be given and positive");
    }

    if (freeze.Any() && config_file.empty()) {
        return args.Fail("--freeze-attr requires --config");
    }

    if (has_min && has_max && bound_min > bound_max) {
        if (Mpi::Root()) {
            std::cerr << "Error: --min " << bound_min << " is above --max "
                      << bound_max << ", which is an empty interval; every "
                         "value would be clamped to one end and then the "
                         "other\n";
        }
        return 1;
    }

    Device device(device_str);

    MPI_Comm comm = MPI_COMM_WORLD;

    // Load model and direction
    if (Mpi::Root()) {
        std::cout << "Loading model: " << model_file << std::endl;
    }
    MaterialField model = LoadFieldBP(model_file, "data", comm);
    // The updated model is still the same quantity as the one stepped, and
    // the solver refuses a Q model that does not say so. Carrying this across
    // is what keeps the inversion loop able to read back its own output.
    const std::string quantity = ReadFieldQuantityBP(model_file, comm);
    // A 1/Q field is stepped in Q -- see the header. The quantity attribute is
    // the only thing that says a field is 1/Q, so the choice is made here from
    // the file itself rather than from a flag the caller could forget or
    // mismatch against the direction.
    //
    // `--space log` overrides it: ln Q = -ln(1/Q), so the log step of the file
    // is already the log step of Q, and taking the reciprocal as well would
    // step something else.
    const bool reciprocal = (quantity == "qinv") && !log_space;
    // Both steps need a positive model on every DOF they write: 1/m and ln m
    // do not exist at nought.
    const bool needs_positive = reciprocal || log_space;

    // On 1/Q the bounds become bounds on Q by their reciprocals: --max is the
    // floor 1/max and has no reciprocal at nought, and a negative --min would
    // be a negative ceiling on Q. --min 0 is no ceiling at all, which is a
    // bound a user writes and means.
    if (reciprocal && has_max && !(bound_max > 0.0)) {
        return args.Fail("--max on a 1/Q field is the floor 1/max on Q and has "
                         "to be positive, got " + std::to_string(bound_max));
    }
    if (reciprocal && has_min && bound_min < 0.0) {
        return args.Fail("--min on a 1/Q field is the ceiling 1/min on Q and "
                         "cannot be negative, got " + std::to_string(bound_min));
    }

    if (Mpi::Root()) {
        std::cout << "Loading direction: " << gradient_file << std::endl;
    }
    MaterialField gradient = LoadFieldBP(gradient_file, "data", comm);

    Vector& m = model.Data();
    const Vector& g = gradient.Data();
    const int n = m.Size();

    RequireSameSize(g.Size(), n, "direction " + gradient_file,
                    "model " + model_file);

    // Frozen attributes: a per-value active mask over the model's
    // element-local layout. Values in frozen elements are skipped (no update, no bounds clamp) so e.g. a water layer stays
    // exactly at its initial value.
    //
    // Built here, before the scan below, and not beside the update it guards:
    // the scale the update is normalized by has to come from the same set of
    // DOFs the update writes to.
    const bool has_freeze = freeze.Any();

    if (has_freeze) {
        SemSpace space = LoadToolSpace(config_file, comm);
        if (!freeze.Setup(*space.fes, "update_model")) { return 1; }

        // Element by element, on the model's own element-local values: an
        // entry moves when its element is not frozen and not otherwise, so a
        // frozen element is left exactly as it was even where the model jumps
        // (water against rock).
        freeze.CheckSize(n);
    }

    // Find global max |direction| across all ranks (host-side reduction).
    // With --freeze-attr the scan runs over the unfrozen DOFs only. `--lr` is
    // the largest change the step may make to the model, so its divisor has
    // to be the largest direction on the part of the model that moves. A
    // frozen region is where the gradient spikes -- a water layer carries the
    // free surface and the solid contrast and neither is being inverted -- so
    // scanning it too shrinks every step by max|d| outside / max|d| inside.
    //
    // For a 1/Q field the smallest model value on those same DOFs is
    // collected as well, because 1/m is what gets stepped and a value of
    // nought has no reciprocal to step (MaterialUtils::ReciprocalQ writes
    // nought for a point the model never specified). The plain additive step
    // has no such requirement and does not pay for the scan. Frozen DOFs are
    // excluded along with everything else
    // the step does not write, which is what lets a water layer hold whatever
    // it likes.
    //
    // A DOF pinned on a bound and pushed further out is dropped from the max
    // (see PinnedOutward) so a value that cannot move does not set the step for
    // the ones that can. The 1/Q positive-floor scan still sees it: a pinned
    // DOF is a real model value, and whether it moves has no bearing on whether
    // its reciprocal exists.
    const real_t* g_host = g.HostRead();
    const real_t* m_host = m.HostRead();
    const real_t global_max_abs_g = GlobalMaxAbs(g_host, n, comm,
        "direction " + gradient_file, [&](int i) {
            return !freeze.Frozen(i) &&
                   !PinnedOutward(m_host[i], g_host[i], reciprocal, has_min,
                                  bound_min, has_max, bound_max);
        });

    if (needs_positive) {
        real_t local_min_m = std::numeric_limits<real_t>::max();
        for (int i = 0; i < n; i++) {
            if (!freeze.Frozen(i) && m_host[i] < local_min_m) {
                local_min_m = m_host[i];
            }
        }
        real_t global_min_m = 0.0;
        MPI_Allreduce(&local_min_m, &global_min_m, 1,
                      MFEM_MPI_REAL_T, MPI_MIN, comm);
        if (global_min_m <= 0.0) {
            if (Mpi::Root()) {
                std::cerr << "Error: the model holds " << global_min_m
                          << " on a DOF this step updates. "
                          << (log_space
                              ? "The step is taken in ln m (--space log), "
                                "which that DOF does not have.\n"
                              : "It is a 1/Q field, so the step is taken in "
                                "1/m, which that DOF does not have.\n")
                          << "  model: " << model_file << "\n"
                             "  Give the field a positive floor before "
                             "inverting it -- a Q of 10000 rather than an "
                             "unset one, say -- or freeze the region it lives "
                             "in with --freeze-attr (a coupled run's water, "
                             "where vs is nought, is one).\n";
            }
            return 1;
        }
    }

    const real_t scale = normalize ? (global_max_abs_g > 0.0 ? lr / global_max_abs_g : 0.0)
                                   : lr;
    const real_t thresh = threshold_pct / 100.0 * global_max_abs_g;

    // The bounds arrive on m and the reciprocal step is clamped in 1/m, so
    // they swap ends: --max on 1/Q is the floor on Q. Reading them the other
    // way round would pin every overshooting DOF to the far bound without
    // saying so, which is the bug this clamp exists to stop.
    const real_t recip_lo = (reciprocal && has_max) ? 1.0 / bound_max : 0.0;
    const real_t recip_hi = (reciprocal && has_min && bound_min > 0.0)
                          ? 1.0 / bound_min : std::numeric_limits<real_t>::max();

    // A step larger than 1/m itself would take 1/m through nought. The update
    // below subtracts in 1/m and clamps there, so `--max` (the floor on 1/Q's
    // reciprocal) catches it and the DOF lands on that floor -- which is where
    // the step was heading. Without that bound there is nothing to land on:
    // 1/m comes out negative or zero and m is then a negative number or an
    // infinity, so the run stops here instead. It needs `scale`, so it cannot
    // ride along with the scan above.
    if (reciprocal && !has_max) {
        long local_bad = 0;
        real_t local_min_denom = std::numeric_limits<real_t>::max();
        for (int i = 0; i < n; i++) {
            if (freeze.Frozen(i)) continue;
            const real_t gi = g_host[i];
            if (std::abs(gi) < thresh) continue;
            const real_t mi = m_host[i];
            const real_t denom = 1.0 - scale * gi * mi;
            if (denom < local_min_denom) local_min_denom = denom;
            if (denom <= 0.0) local_bad++;
        }

        long global_bad = 0;
        MPI_Allreduce(&local_bad, &global_bad, 1, MPI_LONG, MPI_SUM, comm);
        if (global_bad > 0) {
            real_t global_min_denom = 0.0;
            MPI_Allreduce(&local_min_denom, &global_min_denom, 1,
                          MFEM_MPI_REAL_T, MPI_MIN, comm);
            if (Mpi::Root()) {
                std::cerr << "Error: the 1/Q step takes 1/m through zero "
                             "on " << global_bad << " DOF(s); the smallest "
                             "1 - lr*m*d/max|d| is " << global_min_denom
                          << ".\n"
                             "  lr = " << lr << " is at or beyond 1/m on those "
                             "points, so one iteration would move 1/m by more "
                             "than all of it.\n"
                             "  Give --max, which is the floor on 1/m's "
                             "reciprocal: the step is then clamped there "
                             "instead. Or lower --lr.\n";
            }
            return 1;
        }
    }

    if (Mpi::Root()) {
        std::cout << "Model update:" << std::endl;
        std::cout << "  max |direction| = " << global_max_abs_g << std::endl;
        std::cout << "  lr = " << lr << std::endl;
        std::cout << "  normalize = " << (normalize ? "yes" : "no") << std::endl;
        std::cout << "  space = " << space_str << std::endl;
        if (threshold_pct > 0.0) {
            std::cout << "  threshold = " << threshold_pct << "% of max -> "
                      << thresh << std::endl;
        }
    }

    // One update for every DOF, on the device when there is one. A value in a
    // frozen element is skipped -- no step and no clamp -- so a water layer
    // stays exactly at its initial value.
    //
    // Not guarded on a non-zero direction: `scale` is already 0 when there is
    // nothing to step along, and the bounds clamp still has to run.
    mfem::Array<char> frozen;
    if (has_freeze) {
        frozen.SetSize(n);
        for (int i = 0; i < n; i++) { frozen[i] = freeze.Frozen(i) ? 1 : 0; }
    }
    const char* fz = has_freeze ? frozen.Read() : nullptr;
    const real_t s = scale;
    const real_t t = thresh;
    const real_t bmin = bound_min;
    const real_t bmax = bound_max;
    const bool use_min = has_min;
    const bool use_max = has_max;
    const bool recip = reciprocal;
    const bool logs = log_space;
    real_t* m_data = m.ReadWrite();
    const real_t* g_data = g.Read();
    const real_t rlo = recip_lo;
    const real_t rhi = recip_hi;
    mfem::forall(n, [=] MFEM_HOST_DEVICE (int i) {
        if (fz && fz[i]) { return; }
        if (fabs(g_data[i]) >= t) {
            if (recip) {
                // Subtract and clamp in 1/m. See the header: the other form
                // has a pole, and a clamp after it lands on the wrong bound.
                real_t r = 1.0 / m_data[i] - s * g_data[i];
                if (use_max && r < rlo) r = rlo;
                if (use_min && r > rhi) r = rhi;
                m_data[i] = 1.0 / r;
            } else if (logs) {
                m_data[i] = m_data[i] * exp(-s * g_data[i]);
            } else {
                m_data[i] = m_data[i] - s * g_data[i];
            }
        }
        if (use_min && m_data[i] < bmin) m_data[i] = bmin;
        if (use_max && m_data[i] > bmax) m_data[i] = bmax;
    });

    // Save updated model
    if (Mpi::Root()) {
        std::cout << "Saving updated model: " << output_file << std::endl;
    }
    SaveFieldLikeBP(output_file, "data", model, model_file, comm, quantity);

    if (Mpi::Root()) {
        std::cout << "Done." << std::endl;
    }

    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
