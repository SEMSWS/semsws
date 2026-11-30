// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file AdjointSide.cpp
 * @brief One wave field's part of an adjoint run; see AdjointSide.hpp.
 */

#include "simulation/AdjointSide.hpp"
#include "config/H5Read.hpp"
#include "config/HDF5SourceReceiverReader.hpp"
#include "config/ObservationSchema.hpp"
#include "srcrecv/ObservedResampler.hpp"
#include "simulation/LinearizedResidualIO.hpp"
#include "simulation/SimulationIO.hpp"
#include "simulation/SpongeCheck.hpp"
#include "util/Profiler.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <utility>

namespace SEM {

namespace {

bool OnDevice() { return Device::Allows(Backend::DEVICE_MASK); }

/// Stop an inversion that lost any of its stations.
///
/// A station outside the mesh is dropped, and its observed counterpart is then
/// non-local on every rank -- so the misfit skips it at the locality check and
/// never reaches the guard that would have said the synthetic was missing.
/// Lose all of them and the misfit is 0.0, which an optimizer reads as a
/// perfect fit and a line search accepts outright.
///
/// A forward run may reasonably record only the stations that are inside the
/// mesh. An inversion may not: the misfit would be over a subset nobody chose,
/// and the gradient with it.
void RefuseIfStationsWereLost(const AdjointSide& side, const std::string& dir,
                              MPI_Comm comm) {
    const ReceiverArray& receivers = *side.receivers;
    long long lost = receivers.HasFilteredReceivers()
                         ? static_cast<long long>(receivers.GetFilteredLog().size())
                         : 0;
    long long lost_any = 0;
    MPI_Allreduce(&lost, &lost_any, 1, MPI_LONG_LONG, MPI_MAX, comm);
    if (lost_any == 0) { return; }

    const std::string path = dir + "/" + side.Tagged("filtered_receivers") + ".txt";
    if (Mpi::Root()) { receivers.SaveFilteredLog(path); }
    MFEM_ABORT("inversion: " << lost_any << " " << side.name
               << (side.name.empty() ? "" : " ") << "station(s) could not be placed "
               "in the " << side.name << (side.name.empty() ? "" : " sub")
               << "mesh and were dropped, listed in " << path << ". The "
               "misfit would be taken over the rest, which is not the set the "
               "config asked for -- and had every one gone it would have come "
               "back 0.0, which reads as a perfect fit. Check the station "
               "coordinates against the mesh, whether `receivers."
               "relative_to` is being applied to positions that are already "
               "absolute, and, in a coupled run, that a PS channel sits in the "
               "water and a motion channel in the solid.");
}

/// A station whose observed weights are zero throughout weighs nothing; the
/// sponge check passes it by.
void WeighStations(const ObservedData& observed, ReceiverArray& receivers) {
    auto& all = receivers.GetAllReceivers();
    for (const ObservedReceiver& obs : observed.GetReceivers()) {
        if (!obs.is_local) continue;
        const real_t* w = obs.weight.Data();
        if (std::any_of(w, w + obs.weight.Height() * obs.weight.Width(),
                        [](real_t x) { return x != real_t(0); })) {
            continue;
        }
        for (ReceiverData& r : all[obs.type]) {
            if (r.Name() == obs.source_receiver) { r.SetWeight(0.0); }
        }
    }
}

/// The same for cc_pair, whose weights are the pairs': a station all of whose
/// pairs weigh nothing -- weight_CC zero throughout, and no noise model, which
/// takes the weight's place -- takes no part in J. The owner of a station
/// holds every pair touching it (FetchOwnedRows), so after that call.
void WeighStations(const CCObservedData& cc, ReceiverArray& receivers) {
    const auto& endpoints = cc.Endpoints();
    std::set<std::pair<std::string, ReceiverType>> weighed;
    for (const CCPair& p : cc.Pairs()) {
        if (!p.is_local) continue;
        if (!p.noise && std::all_of(p.weight.begin(), p.weight.end(),
                                    [](real_t x) { return x == real_t(0); })) {
            continue;
        }
        for (int e : {p.a, p.b}) {
            weighed.insert({endpoints[e].receiver, endpoints[e].channel});
        }
    }
    for (auto& kv : receivers.GetAllReceivers()) {
        for (ReceiverData& r : kv.second) {
            if (r.IsLocal() && !weighed.count({r.Name(), kv.first})) { r.SetWeight(0.0); }
        }
    }
}

/// A fibre lies in a solid: a side that is a fluid alone has no displacement
/// for a DAS channel to difference.
void RefuseFibresInAFluid(const ObservedData& observed, const AdjointSide& side) {
    if (side.Solid()) return;
    for (const ObservedReceiver& obs : observed.GetReceivers()) {
        MFEM_VERIFY(!obs.das, "inversion: the observed bundle holds DAS channel "
            << obs.Describe() << ", and a fibre records the strain of the solid it "
            "lies in: an acoustic medium has no shear strain, and its unknown is a "
            "potential, not a displacement. Invert DAS data with a solid, or with a "
            "coupled model whose fibre lies on or below the seafloor.");
    }
}

/// DAS is a box's only: on a geographic run a bundle's DAS channel is refused
/// as a config's fibre is (ConfigSchema), whichever misfit reads it.
void RefuseFibresOnAGlobe(const YamlConfig& cfg, bool any, const std::string& which) {
    MFEM_VERIFY(!any || !cfg.GeoTransformOrNull(), "inversion: the observed bundle "
        "holds DAS channel " << which << ", and DAS is not supported on a global or "
        "regional (geographic) run: a fibre's gauge is laid out in a box's x/y/z "
        "only. Invert DAS data on a box mesh.");
}

/// The channels a side reads of a bundle the sides share.
std::set<ReceiverType> OwnTypes(const AdjointSide& side) {
    const std::vector<ReceiverType> own = RecordedReceiverTypes(!side.Solid());
    return {own.begin(), own.end()};
}

}  // namespace

// =============================================================================
// Data
// =============================================================================

void AdjointRun::SetupData(bool record) {
    const std::string obs_file = cfg.GetSourceFile();
    const int shot_id = cfg.GetSourceShotId();
    MFEM_VERIFY(!obs_file.empty(),
        "sources.file is empty; required for inversion / misfit_only mode");
    if (cfg.GetMisfitType() == "cc_pair") {
        // The bundle's receivers are geometry-only, so ObservedData's reader
        // must not run: it aborts on a receiver group with no channel dataset.
        MFEM_VERIFY(CCObservedData::HasCCGroup(obs_file, shot_id, comm),
            "inversion.misfit_type is 'cc_pair' but " << obs_file
            << " has no /shots/" << shot_id << "/cc group for this shot.");
        cc = std::make_unique<CCObservedData>();
        cc->Load(obs_file, shot_id, dim, comm);
        for (const auto& e : cc->Endpoints()) {
            RefuseFibresOnAGlobe(cfg, static_cast<bool>(e.das), e.receiver);
        }
        // What the bundle's positions are measured from, before anything
        // reads them. Nothing happens unless a config said. A globe's
        // vertical is radial and points a different way at every station, so
        // it cannot be an axis; which this mesh is is what the geographic
        // transform answers.
        cc->PlaceOn(cfg.GetReceiverDatum(), station_mesh,
                    cfg.GeoTransformOrNull() ? Ray::Radial : Ray::LastAxis,
                    cfg.GetReceiverDepthBelow());
        const std::string err = cc->ValidateCompatibility(nt, dt, t0);
        MFEM_VERIFY(err.empty(), err);
    }
    std::vector<const ReceiverArray*> arrays;
    for (AdjointSide* s : sides) {
        s->SetupData(*this, record);
        if (s->receivers) arrays.push_back(s->receivers.get());
    }
    MFEM_VERIFY(!arrays.empty(),
        "the observed bundle has no channel either side can use: PS for the "
        "fluid, DISP / VEL / ACC for the solid");
    // Per-rank rows of the pairs touching a local station. No lag-axis
    // resampling exists, and none is wanted (C2, C6).
    if (!cc) return;
    cc->FetchOwnedRows(arrays, comm);
    // The pairs' weights are in only now, so their stations are checked here.
    for (AdjointSide* s : sides) {
        if (!s->receivers) continue;
        WeighStations(*cc, *s->receivers);
        s->adjoint_source->CheckCCObserved();
        s->CheckSponge(*this);
    }
}

void AdjointRun::ApplyDataWeights() {
    const std::string mode = cfg.GetDataWeighting();
    if (mode == "none") return;
    MFEM_VERIFY(!cc,
        "inversion.data_weighting: observed_energy weighs observed traces, and "
        "a cc_pair bundle carries correlations, not traces");
    MFEM_VERIFY(mode == "observed_energy",
        "inversion.data_weighting must be none or observed_energy, got '"
        << mode << "'");
    for (AdjointSide* side : sides) {
        if (!side->HasData()) continue;
        for (ReceiverType type : RecordedReceiverTypes(!side->Solid())) {
            const double e = side->adjoint_source->ObservedEnergy(type);
            if (e > 0.0) {
                side->adjoint_source->SetTypeScale(type, real_t(1.0 / e));
            }
        }
    }
}

void AdjointSide::SetupData(const AdjointRun& run, bool record) {
    const YamlConfig& cfg = run.cfg;
    if (run.cc) {
        bool any = !run.Split();
        for (const auto& e : run.cc->Endpoints()) any |= RecordsIn(e, domain);
        if (!any) return;
    } else {
        observed = std::make_unique<ObservedData>();
        observed->Load(cfg.GetSourceFile(), cfg.GetSourceShotId(), run.dim, run.comm);
        if (run.Split()) {
            // Pressure is recorded in the fluid, motion in the solid; each
            // side keeps only its own, so no station is handed to a submesh
            // that cannot hold it.
            observed->KeepTypes(OwnTypes(*this));
            if (observed->NumReceivers() == 0) return;
        }
        for (const ObservedReceiver& obs : observed->GetReceivers()) {
            RefuseFibresOnAGlobe(cfg, static_cast<bool>(obs.das), obs.Describe());
        }
        RefuseFibresInAFluid(*observed, *this);
        observed->PlaceOn(cfg.GetReceiverDatum(), run.station_mesh,
                          cfg.GeoTransformOrNull() ? Ray::Radial : Ray::LastAxis,
                          cfg.GetReceiverDepthBelow());
    }
    adjoint_source = std::make_unique<AdjointSource>(fes, run.comm, domain,
                                                     cfg.GetMisfitType());
    adjoint_source->SetAdjointTaper(cfg.GetAdjointTaperEnabled(),
                                    cfg.GetAdjointTaperFraction());
    adjoint_source->SetVanRossum(cfg.GetVanRossumTau(), cfg.GetVanRossumPolaritySplit(),
                                 cfg.GetVanRossumSelfNormalized(),
                                 cfg.GetVanRossumAmplitudeWeight(),
                                 cfg.GetVanRossumPerWindow());
    adjoint_source->SetEnvelopeNormalize(cfg.GetEnvelopeNormalize());
    adjoint_source->SetEnergyFloor(cfg.GetEnergyFloorRel());
    adjoint_source->SetCCPairNormalize(run.cc && cfg.GetCCPairNormalize());
    adjoint_source->SetMisfitScale(cfg.GetMisfitScale());
    if (run.cc) {
        adjoint_source->SetCCObservedData(*run.cc, /*split_by_domain=*/run.Split());
    } else {
        adjoint_source->SetObservedData(*observed);
    }
    receivers = adjoint_source->CreateForwardReceivers(*fes, run.comm, domain, run.nt, run.dt);
    RefuseIfStationsWereLost(*this, run.report_dir, run.comm);
    // Synthetics are written on the data's own grid, comparable sample by sample.
    const real_t data_dt = observed ? observed->Dt() : run.cc ? run.cc->Dt() : real_t(0);
    if (observed) {
        receivers->SetOutputGrid(observed->T0(), observed->Dt(), observed->NumSamples());
    } else if (run.cc) {
        receivers->SetOutputGrid(run.cc->T0(), run.cc->Dt(), run.cc->NumSamples());
    }
    // The resampler keeps a tone to 1.2% up to 0.8 of the data's Nyquist and
    // folds back at most 1.2% of one past 1.2 of it; between, 0.9 keeps 90%
    // and 1.05 folds 27% (observed_resampler_alias_test). The synthetics hold
    // the band of the sources' time functions and nothing above it (the wave
    // equation is linear), so a source whose STF does not survive a trip to
    // the data's grid and back writes synthetics that are cut and folded.
    if (data_dt > 0 && Mpi::Root()) {
        const std::string file = run.cfg.GetSourceFile();
        const HDF5SourceCatalog cat = HDF5SourceReceiverReader::ReadSources(
            file, run.cfg.GetSourceShotId(), run.cfg.GetDimension());
        for (const HDF5SourceEntry& src : cat.sources) {
            const real_t sdt = src.stf_dt > 0 ? src.stf_dt : cat.dt;
            if (src.stf.size() < 2 || !(sdt < data_dt)) { continue; }
            const int n = static_cast<int>(src.stf.size());
            const int m = static_cast<int>(std::floor((n - 1) * sdt / data_dt)) + 1;
            std::vector<real_t> coarse(static_cast<size_t>(m)), back(static_cast<size_t>(n));
            ObservedResampler::Resample(src.stf.data(), n, sdt, 0, coarse.data(), m, data_dt, 0,
                                        ObservedResampler::Method::Lanczos, 8);
            ObservedResampler::Resample(coarse.data(), m, data_dt, 0, back.data(), n, sdt, 0,
                                        ObservedResampler::Method::Lanczos, 8);
            double err = 0.0, ref = 0.0;
            for (int i = 0; i < n; ++i) {
                err += (back[i] - src.stf[i]) * static_cast<double>(back[i] - src.stf[i]);
                ref += src.stf[i] * static_cast<double>(src.stf[i]);
            }
            const double rel = ref > 0 ? std::sqrt(err / ref) : 0.0;
            if (rel > 1e-2) {
                std::cerr << "WARNING: source " << src.id << " of " << file << ": its time "
                          << "function has band past 0.8 of the observation grid's Nyquist "
                          << 0.5 / data_dt << " Hz (dt " << data_dt << " s) -- put on that grid "
                          << "and back it changes by " << rel * 100 << "% -- so the synthetics "
                          << "written on that grid lose it, partly folded back. Low-pass the "
                          << "time function below " << 0.4 / data_dt << " Hz or sample the "
                          << "observations finer.\n";
            }
        }
    }
    if (observed) {
        observed->FetchOwnedData(*receivers, run.comm);
        observed->AlignToSimulation(run.nt, run.dt, run.t0);
        WeighStations(*observed, *receivers);
    }
    receivers->SetFields(u, v, a);
    SetUnits(run, *receivers);
    if (record && OnDevice()) { receivers->DeviceInit(cfg.GetReceiverBufferSteps()); }
    if (!run.cc) { CheckSponge(run); }
}

void AdjointSide::CheckSponge(const AdjointRun& run) const {
    CheckPointsOutsideSponge(*op, *fes->GetParMesh(), nullptr, receivers.get(),
                             run.cfg.GetABCConfig().allow_points_inside, run.comm, name);
}

void AdjointSide::SetUnits(const AdjointRun& run, ReceiverArray& r) const {
    if (!run.scales.enabled) return;
    r.SetUnits(real_t(run.scales.FieldUnit(Solid())), real_t(run.scales.time));
}

void AdjointSide::MakeBornReceivers(const AdjointRun& run, ParGridFunction* bu,
                                    ParGridFunction* bv, ParGridFunction* ba) {
    if (!HasData()) return;
    born_receivers = adjoint_source->CreateForwardReceivers(*fes, run.comm, domain,
                                                            run.nt, run.dt);
    if (!bu) return;
    born_receivers->SetFields(bu, bv, ba);
    SetUnits(run, *born_receivers);
    if (OnDevice()) { born_receivers->DeviceInit(run.cfg.GetReceiverBufferSteps()); }
}

// =============================================================================
// Misfit
// =============================================================================

void AdjointRun::Record(int step) {
    const int buffer = cfg.GetReceiverBufferSteps();
    for (AdjointSide* s : sides) {
        if (s->receivers) s->receivers->Record(step, buffer);
        if (s->born_receivers) s->born_receivers->Record(step, buffer);
    }
}

void AdjointRun::EvaluateMisfit() {
    misfit = l2_misfit = 0.0;
    const int shot_id = cfg.GetSourceShotId();
    const bool write = !cfg.GnHvpProductOnly();
    // What the device recorded, to the host, where the residual is taken -- of
    // every side first: a pair across the sides reads the other one's traces.
    // A DAS channel's parts, recorded on the ranks that hold its gauge, go
    // into its owner's trace, which the misfit reads.
    for (AdjointSide* s : sides) {
        if (s->receivers) s->receivers->SumChannelParts();
        if (s->born_receivers) s->born_receivers->SumChannelParts();
    }
    for (AdjointSide* s : sides) {
        if (!s->HasData()) continue;
        if (write) {
            const auto t_write = std::chrono::steady_clock::now();
            SaveShotTraces(*s->receivers, kernel_dir, s->Tagged("synthetic"), shot_id, t0);
            synthetic_write_s += std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t_write).count();
            synthetic_writes++;
        }
        if (cc && Split()) {
            // A pair across the sides takes its partner trace from the other's.
            const AdjointSide& other = *(s == sides[0] ? sides[1] : sides[0]);
            s->adjoint_source->SetCCPeer(other.receivers.get(),
                                         other.born_receivers.get());
        }
        if (s->born_receivers) {
            if (write) {
                SaveShotTraces(*s->born_receivers, kernel_dir, s->Tagged("born"), shot_id, t0);
            }
            misfit += s->adjoint_source->ComputeLinearizedResidual(*s->receivers,
                                                                   *s->born_receivers);
        } else {
            misfit += s->adjoint_source->ComputeResidual(*s->receivers);
        }
        l2_misfit += s->adjoint_source->L2MisfitValue();
    }
    const bool linearized = std::any_of(sides.begin(), sides.end(),
                                        [](const AdjointSide* s) { return s->born_receivers != nullptr; });
    if (cc && write && !linearized) { WriteSyntheticCC(shot_id); }
}

void AdjointRun::WriteSyntheticCC(int shot_id) {
    namespace OS = ObservationSchema;
    const std::string obs_path = cfg.GetSourceFile();
    if (!HDF5SourceReceiverReader::IsObservationFile(obs_path)) { return; }
    const auto& pairs = cc->Pairs();
    const int L = cc->NumLags();
    std::vector<double> local(pairs.size() * static_cast<size_t>(L), 0.0), all(local.size());
    for (AdjointSide* s : sides) {
        if (!s->HasData()) { continue; }
        const auto& res = s->adjoint_source->CCResiduals();
        for (size_t m = 0; m < pairs.size(); ++m) {
            if (res[m].empty() || !s->adjoint_source->CCCounted(static_cast<int>(m))) { continue; }
            for (int k = 0; k < L; ++k) {
                local[m * L + k] = static_cast<double>(res[m][k] + pairs[m].cc[k]);
            }
        }
    }
    MPI_Reduce(local.data(), all.data(), static_cast<int>(all.size()), MPI_DOUBLE, MPI_SUM, 0,
               comm);
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    if (rank != 0) { return; }
    using namespace H5Read;
    H5Id obs(H5Fopen(obs_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Id::File);
    const std::string cc_path = std::string(OS::kGroupShots) + "/" + std::to_string(shot_id)
                                + "/" + OS::kGroupCc;
    H5Id ocg(H5Gopen2(obs, cc_path.c_str(), H5P_DEFAULT), H5Id::Group);
    auto synthetic_path = [&](const AdjointSide* s) {
        return kernel_dir + "/" + s->Tagged("synthetic") + MakeSourceIdString(shot_id) + ".h5";
    };
    // Every receiver some side's file holds, by name and channel: a cc pair's
    // end has to be in one of them.
    std::set<std::pair<std::string, long long>> held;
    for (const AdjointSide* s : sides) {
        if (!s->HasData()) { continue; }
        H5Id f(H5Fopen(synthetic_path(s).c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Id::File);
        MFEM_VERIFY(f.id >= 0, "cannot open " << synthetic_path(s));
        H5Id src(H5Gopen2(f, OS::kGroupReceivers, H5P_DEFAULT), H5Id::Group);
        MFEM_VERIFY(src.id >= 0, synthetic_path(s) << " has no /" << OS::kGroupReceivers);
        const auto sn = Texts(src, OS::kDatasetName);
        const auto sc = Longs(src, OS::kDatasetChannel);
        for (size_t i = 0; i < sn.size(); ++i) { held.emplace(sn[i], sc[i]); }
    }
    for (AdjointSide* s : sides) {
        if (!s->HasData()) { continue; }
        const std::string path = synthetic_path(s);
        H5Id f(H5Fopen(path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Id::File);
        MFEM_VERIFY(f.id >= 0, "cannot open " << path << " to add its correlations");
        H5Id shot(H5Gopen2(f, (std::string(OS::kGroupShots) + "/" + std::to_string(shot_id)).c_str(),
                           H5P_DEFAULT), H5Id::Group);
        H5Id cg = H5CreateGroup(shot, OS::kGroupCc);
        // The references as the observation file gives them, so the two cc
        // groups pair row by row.
        for (const char* field : {"a_name", "a_key", "a_sub", "b_name", "b_key", "b_sub"}) {
            const auto v = Texts(ocg, field);
            H5Id t = H5StringType(cg, field);
            std::vector<const char*> c;
            for (const auto& x : v) { c.push_back(x.c_str()); }
            H5WriteDatasetAndClose(cg, field, t, {static_cast<hsize_t>(v.size())}, c.data());
        }
        for (const char* field : {"a_comp", "b_comp"}) {
            const auto v = Longs(ocg, field);
            H5WriteDatasetAndClose(cg, field, H5T_NATIVE_LLONG, {static_cast<hsize_t>(v.size())},
                                   v.data());
        }
        // Each side's rows, into this file's /receivers: the same receiver,
        // by name and channel, as the observation file's row names. A pair
        // across the fluid and the solid has one end in each side's file, so
        // the end this file does not hold is -1; its name, key and sub above
        // still say which receiver it is.
        {
            H5Id orc(H5Gopen2(obs, OS::kGroupReceivers, H5P_DEFAULT), H5Id::Group);
            H5Id src(H5Gopen2(f, OS::kGroupReceivers, H5P_DEFAULT), H5Id::Group);
            MFEM_VERIFY(src.id >= 0, path << " has no /" << OS::kGroupReceivers);
            const auto on = Texts(orc, OS::kDatasetName);
            const auto oc = Longs(orc, OS::kDatasetChannel);
            const auto sn = Texts(src, OS::kDatasetName);
            const auto sc = Longs(src, OS::kDatasetChannel);
            std::map<std::pair<std::string, long long>, long long> row_of;
            for (size_t i = 0; i < sn.size(); ++i) { row_of.emplace(std::make_pair(sn[i], sc[i]), i); }
            for (const char* field : {"a_row", "b_row"}) {
                std::vector<long long> v = Longs(ocg, field);
                for (long long& r : v) {
                    const auto it = row_of.find({on[static_cast<size_t>(r)], oc[static_cast<size_t>(r)]});
                    if (it != row_of.end()) {
                        r = it->second;
                        continue;
                    }
                    const std::pair<std::string, long long> key{on[static_cast<size_t>(r)],
                                                                 oc[static_cast<size_t>(r)]};
                    MFEM_VERIFY(held.count(key), path << ": no receiver " << key.first
                                << " channel " << key.second << " for a cc pair, in this"
                                " file or another side's");
                    r = -1;
                }
                H5WriteDatasetAndClose(cg, field, H5T_NATIVE_LLONG,
                                       {static_cast<hsize_t>(v.size())}, v.data());
            }
        }
        H5WriteAttr(cg, OS::kAttrFirstLag, AttrDouble(ocg, OS::kAttrFirstLag));
        std::vector<float> c32(all.begin(), all.end());
        H5WriteDatasetAndClose(cg, OS::kDatasetCc, H5T_NATIVE_FLOAT,
                               {static_cast<hsize_t>(pairs.size()), static_cast<hsize_t>(L)},
                               c32.data());
    }
}

void AdjointRun::LinearizedResidual() {
    // Each side's stations, weights and misfit settings as an inversion reads
    // them; the background and the perturbation J v from `linearized:`, each
    // side reading its own channels.
    MFEM_VERIFY(!cc, "simulation.mode: linearized_residual needs a trace misfit");
    std::vector<std::pair<const ObservedData*, const AdjointSource*>> written;
    for (AdjointSide* s : sides) {
        if (!s->HasData()) continue;
        s->MakeBornReceivers(*this, nullptr, nullptr, nullptr);
        const std::set<ReceiverType> own = OwnTypes(*s);
        const std::set<ReceiverType>* keep = Split() ? &own : nullptr;
        FillReceiversFromBundle(*s->receivers, cfg.GetLinearizedPath("background"),
                                dim, nt, dt, t0, comm, keep);
        FillReceiversFromBundle(*s->born_receivers,
                                cfg.GetLinearizedPath("perturbation"),
                                dim, nt, dt, t0, comm, keep);
        misfit += s->adjoint_source->ComputeLinearizedResidual(*s->receivers,
                                                               *s->born_receivers);
        l2_misfit += s->adjoint_source->L2MisfitValue();
        written.emplace_back(s->observed.get(), s->adjoint_source.get());
    }
    WriteDataGradient(cfg.GetLinearizedPath("output"), comm, nt, dt, misfit, written);
}

void AdjointRun::RefuseNonFiniteMisfit() const {
    // A forward sweep past the CFL limit does not fail: the CFL check warns and
    // the time loop runs to the end, the wavefield overflows, and the misfit is
    // nan or inf. Written out unguarded that lands in `misfit_shot####.txt` as a
    // number, with exit status 0 behind it, and nothing downstream can tell it
    // from a converged evaluation -- a line search reads it back and a trial that
    // blew up can win on it. Both parts are MPI_Allreduced, so this aborts
    // collectively.
    if (std::isfinite(misfit) && std::isfinite(l2_misfit)) { return; }
    MFEM_ABORT("shot " << cfg.GetSourceShotId() << ": misfit is " << misfit
               << " (L2 diagnostic " << l2_misfit << "), which is not a "
               "number and so not a result. The forward sweep diverged -- "
               "check the CFL warning in this run's output: `dt` past the "
               "limit the setup reported gets a warning, not a refusal, and "
               "the sweep runs to the end regardless. No misfit and no kernel "
               "are written for this shot; a misfit file holding nan or inf "
               "would be read back downstream as if the run had converged.");
}

void AdjointRun::WriteMisfit() const {
    char shot_str[8];
    snprintf(shot_str, sizeof(shot_str), "%04d", cfg.GetSourceShotId());
    std::ofstream(kernel_dir + "/misfit_shot" + shot_str + ".txt")
        << std::scientific << std::setprecision(12) << misfit << std::endl;
    std::ofstream(kernel_dir + "/misfit_l2_shot" + shot_str + ".txt")
        << std::scientific << std::setprecision(12) << l2_misfit << std::endl;
}

// =============================================================================
// Adjoint sources
// =============================================================================

Scales AdjointRun::BuildAdjointSources() {
    Scales adj = scales;
    adj.amplitude = 1.0;
    double peak = 0.0;
    for (AdjointSide* s : sides) {
        if (!s->HasData()) continue;
        s->adjoint_source->BuildAdjointSources(nt, dt, *s->receivers);
        if (!scales.enabled) continue;
        peak = std::max(peak, double(s->adjoint_source->GetSourceCollection()->PeakLoad())
                                  / adj.LoadUnit(s->Solid()));
    }
    if (!scales.enabled) return adj;
    adj.amplitude = AmplitudeScale(peak, comm);
    for (AdjointSide* s : sides) {
        if (!s->HasData()) continue;
        s->adjoint_source->GetSourceCollection()->ScaleAmplitude(
            real_t(1.0 / adj.LoadUnit(s->Solid())));
    }
    return adj;
}

// =============================================================================
// Checkpoints
// =============================================================================

int AdjointRun::AllocateCheckpoints() {
    int n = cfg.GetNumCheckpoints();
    const double budget_mb = cfg.GetCheckpointMemoryMB();
    if (budget_mb > 0.0) {
        double per = 0.0;
        for (const AdjointSide* s : sides) {
            per += 3.0 * s->u->Size() + s->op->AttenuationStateSize();
        }
        per *= static_cast<double>(sizeof(real_t));
        long long fit = static_cast<long long>(budget_mb * 1048576.0 / per);
        MPI_Allreduce(MPI_IN_PLACE, &fit, 1, MPI_LONG_LONG, MPI_MIN, comm);
        MFEM_VERIFY(fit >= 1,
            "inversion.checkpoints.memory_mb: " << budget_mb << " MB holds "
            "no checkpoint of " << per / 1048576.0 << " MB on some rank");
        n = static_cast<int>(std::min<long long>(fit, nt));
        if (Mpi::Root()) {
            std::cout << "  checkpoints: " << n << " in " << budget_mb
                      << " MB per rank (" << per / 1048576.0 << " MB each)" << std::endl;
        }
    }
    for (AdjointSide* s : sides) {
        s->storage = std::make_unique<InMemoryStorage>(n, cfg.GetCheckpointsOnHost());
    }
    return n;
}

void AdjointSide::SaveCheckpoint(int slot, int step) {
    PROFILE_REGION_GPU("Checkpoint:Save");
    // The operator's live attenuation state, as it stands: no staging copy.
    const Vector* att = op->AttenuationState();
    storage->Save(slot, *u, *v, *a, att ? *att : no_att_, step);
}

int AdjointSide::RestoreCheckpoint(int slot) {
    PROFILE_REGION_GPU("Checkpoint:Restore");
    int step = 0;
    Vector* att = op->AttenuationState();
    storage->Load(slot, *u, *v, *a, att ? *att : no_att_, step);
    return step;
}

void AdjointRun::Release() {
    for (AdjointSide* s : sides) {
        s->storage.reset();
        s->born_receivers.reset();
        s->receivers.reset();
        s->adjoint_source.reset();
        s->observed.reset();
        s->adj_u.reset();
        s->adj_v.reset();
        s->adj_a.reset();
        for (Vector* x : {&s->fwd_a_corrected, &s->adj_att}) {
            x->Destroy();
        }
    }
    cc.reset();
}

// =============================================================================
// Adjoint state and kernel
// =============================================================================

void AdjointSide::AllocateAdjoint() {
    // On the device as well: a host-only vector would hand a forall a host
    // pointer.
    auto zeroed = [](Vector& x) {
        if (OnDevice()) { x.UseDevice(true); }
        x = 0.0;
        if (OnDevice()) { x.Read(); }
    };
    for (auto* gf : {&adj_u, &adj_v, &adj_a}) {
        *gf = std::make_unique<ParGridFunction>(fes);
        zeroed(**gf);
    }
    const int na = op->AttenuationStateSize();
    if (na == 0) return;
    adj_att.SetSize(na);
    zeroed(adj_att);
}

void AdjointSide::TakeForward(const AdjointRun& run, int forward_step) {
    PROFILE_REGION_GPU("Adjoint:ForwardSnapshots");
    // An acoustic source has its shape divided by kappa, so F depends on the
    // model and dJ/dkappa contracts against the internal force, not M a. The
    // two differ by M^{-1}F, and kappa cancels in it (Q_KERNEL.md section 10):
    //
    //     M_jj = m_j/kappa,  F_j = N_j s/kappa  =>  (M^-1 F)_j = N_j s/m_j
    //
    // Correcting the snapshot rather than the kernel array is deliberate. The
    // kernel is an E-vector, so a shared GLL node has one copy per element and
    // a nodal correction would have to be distributed to satisfy
    // sum_e (w detJ)_e dK_e = d(dJ/dm_j) by hand; the accumulation already
    // reads this vector through the gather map once per element copy and does
    // that for free. Section 10.7.
    // The STF index has to be the one the forward RHS used, and
    // WaveOperator::CurrentStep() is NOT it. The adjoint sweep drives the
    // same operator, so every adjoint step overwrites `current_step_` with
    // the adjoint's own reverse-time index; and a restore never updates it,
    // while the sweep goes straight from a restore to the adjoint step whenever
    // it reaches the step after a checkpoint. Measured: 1769 of 7600 snapshots
    // disagreed, the first at forward step 7666 where the operator held 13.
    //
    // `forward_step` is the replay's own bookkeeping, so it is the forward
    // step of the state taken. Mapped through the operator's own expression,
    // `round(t/dt)` on absolute time, so the two agree for any T0 rather than
    // only T0 = 0.
    const int src_step = static_cast<int>(
        std::lround((run.t0 + forward_step * run.dt) / run.dt));
    fwd_a = sources ? &sources->InternalAcceleration(src_step, op->InverseMassDiagonalPtr(),
                                                     *a, fwd_a_corrected)
                    : a;
}

void AdjointSide::Accumulate(const Vector& adj, real_t dt, bool contract) {
    // The forward memory and the adjoint pair it is contracted with are at the
    // same step: the stress of step n reads the memory of step n, so the
    // discrete gradient pairs M^n with lambda^n and N^n with e(u^n). After the
    // swap the operator holds the adjoint memory and adj_att the forward one.
    const bool memory = adj_att.Size() > 0;
    if (memory) { op->SwapAttenuationState(adj_att); }
    if (!contract) { return; }
    PROFILE_REGION_GPU("Adjoint:Accumulate");
    if (!memory) {
        kernel->Accumulate(*u, *fwd_a, adj, dt, nullptr);
        return;
    }
    const AttenuationFields att{adj_att, *adj_u, *op->AttenuationState()};
    kernel->Accumulate(*u, *fwd_a, adj, dt, &att);
}

void AdjointSide::ReturnMemory() {
    if (adj_att.Size() == 0) return;
    op->SwapAttenuationState(adj_att);
}

}  // namespace SEM
