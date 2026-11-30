// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file ReceiverIO.cpp
 * @brief ReceiverArray file I/O methods (SaveTo*, GatherTraces)
 */

#include "srcrecv/Receiver.hpp"

#include <string>

#include "geo/GeoCoords.hpp"
#include "config/H5Util.hpp"
#include "config/ObservationSchema.hpp"
#include "srcrecv/ObservedResampler.hpp"
#include "srcrecv/HDF5SourceReceiverWriter.hpp"
#include "srcrecv/SUFormat.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <climits>
#include <map>
#include <set>
#include <iomanip>
#include <limits>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <hdf5.h>

namespace SEM {

// =============================================================================
// ReceiverArray - File I/O
// =============================================================================

void ReceiverArray::SetOutputConfig(const std::vector<std::string>& formats,
                                    const std::string& outdir,
                                    const std::string& filename) {
    output_formats_ = formats;
    output_dir_ = outdir;
    output_filename_ = filename;
}

void ReceiverArray::SetOutputConfig(const std::string& format,
                                    const std::string& outdir,
                                    const std::string& filename) {
    SetOutputConfig(std::vector<std::string>{format}, outdir, filename);
}

void ReceiverArray::SetOutputSourceContext(
    std::vector<HDF5SourceWriteEntry> sources) {
    output_sources_ = std::move(sources);
}

void ReceiverArray::Save(int source_id, real_t t0,
                         const Vector* source_pos) {
    // Hoist GPU→host flush and MPI gather out of each format-specific helper
    // so they run at most once per Save() call, regardless of how many
    // formats are requested.
    FlushDeviceBuffer();
    SumChannelParts();

    bool needs_gather = false;
    for (const auto& f : output_formats_) {
        if (f == "hdf5" || f == "su") { needs_gather = true; break; }
    }
    // Held only for the writes below, and shared by both formats.
    const GatheredTraces traces = needs_gather ? GatherTraces() : GatheredTraces{};

    for (const auto& fmt : output_formats_) {
        if (fmt == "ascii") {
            SaveToTextFiles(output_dir_, source_id, t0);
        } else if (fmt == "hdf5") {
            SaveToHDF5(traces, output_dir_, output_filename_, source_id, true, t0);
        } else if (fmt == "su") {
            SaveToSU(traces, output_dir_, output_filename_, source_id, t0,
                     source_pos);
        } else {
            MFEM_ABORT("receivers.output.formats: no writer for '" << fmt << "'");
        }
    }
}


namespace {

/**
 * @brief One component of a trace, rotated into up/north/east when asked.
 *
 * The rotation is applied at output rather than at recording, so the stored
 * data stays in the solver's frame and nothing upstream -- the adjoint source,
 * the misfit, the checkpointed state -- has to know about it.
 */
bool WrittenInZNE(const ReceiverData& rec, bool zne, int space_dim) {
    return zne && space_dim == 3 && rec.NumComponents() == 3;
}

Geo::LocalFrame StationFrame(const ReceiverData& rec) {
    const Vector& p = rec.Position();
    return Geo::FrameAt(Geo::Point3{p(0), p(1), p(2)});
}

/// `d` is one receiver's nt x 3 samples, component-major: a DenseMatrix's
/// column-major data, or a TraceBundle block -- the two are the same layout.
real_t RotatedComponent(const real_t* d, int nt, const Geo::LocalFrame& frame,
                        int it, int c) {
    const Geo::Point3 v{d[it], d[nt + it], d[2 * nt + it]};
    switch (c) {
        case 0: return static_cast<real_t>(Geo::Dot(v, frame.up));
        case 1: return static_cast<real_t>(Geo::Dot(v, frame.north));
        default: return static_cast<real_t>(Geo::Dot(v, frame.east));
    }
}

/// One receiver's gathered block, nt samples per component.
const real_t* GatheredTrace(const std::map<ReceiverType, TraceBundle>& traces,
                            const ReceiverData& rec) {
    const auto it = traces.find(rec.Type());
    const real_t* d = it == traces.end() ? nullptr : it->second.Trace(rec.Id(), 0);
    MFEM_VERIFY(d != nullptr && it->second.NumSamples() == rec.NumTimeSteps(),
        "receiver output: no gathered trace of " << rec.NumTimeSteps()
        << " samples for receiver " << rec.Name());
    return d;
}

}  // namespace

void ReceiverArray::SaveToTextFiles(const std::string& outdir,
                                    int source_id,
                                    real_t t0) {
    // Precondition: Save() has already called FlushDeviceBuffer().
    for (auto& entry : receivers_) {
        for (auto& rec : entry.second) {
            if (local_rank_ != rec.OwnerRank()) continue;

            int ncomp = rec.NumComponents();
            // The station's frame once, not once a sample.
            const bool zne = WrittenInZNE(rec, output_zne_, space_dim_);
            const Geo::LocalFrame frame = zne ? StationFrame(rec) : Geo::LocalFrame{};
            for (int c = 0; c < ncomp; c++) {
                std::string filename = GetSingleTraceName(outdir, rec, c, source_id);
                std::ofstream ofile(filename);
                if (!ofile) {
                    MFEM_ABORT("Cannot open file: " << filename);
                }
                // Full round-trip precision for real_t (otherwise the default
                // 6-digit stream precision silently drops ~10 digits).
                ofile << std::setprecision(
                            std::numeric_limits<real_t>::max_digits10);

                for (int it = 0; it < nt_; it++) {
                    ofile << t0 + it * dt_ << " "
                          << (zne ? RotatedComponent(rec.Data().GetData(),
                                                     rec.Data().Height(),
                                                     frame, it, c)
                                  : rec.Data()(it, c)) << "\n";
                }
                ofile.close();
            }
        }
    }
}

std::string ReceiverArray::GetSingleTraceName(const std::string& outdir,
                                               const ReceiverData& rec,
                                               int comp, int source_id) const {
    std::string comp_name;

    const ReceiverTypeInfo& info = ReceiverTypeInfoOf(rec.Type());

    static const char* kAxis[3] = {"x", "y", "z"};
    if (info.components == ReceiverComponents::Vector) {
        // Vertical, north, east -- the names a seismologist expects, and the
        // order the rotation produces. Only a 3D run has a north.
        static const char* kZne[3] = {"z", "n", "e"};
        comp_name = (space_dim_ == 3 && output_zne_) ? kZne[comp] : kAxis[comp];
    } else if (info.components == ReceiverComponents::Tensor) {
        // A gradient has one component per pair of axes -- four in 2D, nine in
        // 3D -- and they were all being written to the same path, because the
        // component was left out of the name and each channel overwrote the
        // last. Named for the pair, row first: `xy` is d(u_x)/dy. Always the
        // Cartesian axes: a gradient is not rotated into ZNE.
        comp_name = std::string(kAxis[comp / space_dim_]) +
                    kAxis[comp % space_dim_];
    }

    const std::string prefix = info.ascii_suffix;
    std::string id_str = MakeSourceIdString(source_id);

    if (info.components == ReceiverComponents::Scalar) {
        return outdir + "/" + rec.Name() + "_" + id_str + "." + prefix;
    } else {
        return outdir + "/" + rec.Name() + "_" + comp_name + "_" + id_str + "." + prefix;
    }
}

void ReceiverArray::SaveToHDF5(const GatheredTraces& traces,
                               const std::string& outdir,
                               const std::string& filename,
                               int source_id,
                               bool overwrite,
                               real_t t0) {
    // An observation file (format 4.0, include/config/ObservationSchema.hpp)
    // of this one shot, under /shots/<shot id>/: the receivers placed as the
    // run placed them (/receivers, /receivers/das), the sources, and the
    // records per key on the output grid. The driver merges per-shot files
    // into one with semsws_driver.io.observation.merge_shots.
    std::string base_filename = filename;
    if (base_filename.size() > 3 &&
        base_filename.substr(base_filename.size() - 3) == ".h5") {
        base_filename = base_filename.substr(0, base_filename.size() - 3);
    }
    std::string full_filename = outdir + "/" + base_filename
                                + MakeSourceIdString(source_id) + ".h5";

    if (local_rank_ != 0) return;

    H5Id file(H5Fcreate(full_filename.c_str(),
                        overwrite ? H5F_ACC_TRUNC : H5F_ACC_EXCL,
                        H5P_DEFAULT, H5P_DEFAULT), H5Id::File);
    if (file.id < 0 && !overwrite) {
        file = H5Id(H5Fopen(full_filename.c_str(), H5F_ACC_RDWR, H5P_DEFAULT),
                    H5Id::File);
    }
    MFEM_VERIFY(file.id >= 0, "Cannot open HDF5 file: " << full_filename);

    namespace OS = ObservationSchema;
    const hsize_t dim = static_cast<hsize_t>(space_dim_);
    H5WriteAttr(file, OS::kAttrFormatVersion, OS::kFormatVersion);
    // The grid the records are written on: an observation file's when one
    // was given (SetOutputGrid), so synthetics sit on the data's samples.
    const bool regrid = out_n_ > 0;
    const real_t w_dt = regrid ? out_dt_ : dt_, w_t0 = regrid ? out_t0_ : t0;
    const int w_n = regrid ? out_n_ : nt_;
    H5WriteAttr(file, OS::kAttrDt, static_cast<double>(w_dt));
    H5WriteAttr(file, OS::kAttrT0, static_cast<double>(w_t0));
    H5WriteAttr(file, OS::kAttrNSamples, int64_t{w_n});
    H5WriteAttr(file, OS::kAttrSpaceDim, int64_t{space_dim_});

    // The receivers table: each station once, then each DAS channel, in the
    // order they were added; a fibre channel's number is its name's.
    struct Row { std::string name; long long channel = 0; const ReceiverData* rec = nullptr; };
    std::vector<Row> rows;
    std::map<std::string, size_t> row_of;   // receiver name -> row
    for (auto& entry : receivers_) {
        for (auto& rec : entry.second) {
            if (row_of.count(rec.Name())) { continue; }
            Row r;
            r.rec = &rec;
            r.name = rec.Name();
            if (const DasChannel* das = rec.Das()) {
                r.name = das->fibre;
                const auto cut = rec.Name().find_last_of(":_");
                r.channel = std::stoll(rec.Name().substr(cut + 1));
            }
            row_of[rec.Name()] = rows.size();
            rows.push_back(std::move(r));
        }
    }
    {
        std::vector<std::string> names, kinds, st_names, st_datum;
        std::vector<long long> chan, das_row, gauge_ptr{0};
        std::vector<double> pos, st_pos, pts, w, dir, arc, len, nominal, offset;
        for (size_t i = 0; i < rows.size(); i++) {
            const Row& r = rows[i];
            names.push_back(r.name);
            chan.push_back(r.channel);
            const Vector& x = r.rec->Position();
            for (int d = 0; d < space_dim_; ++d) { pos.push_back(x[d]); }
            const DasChannel* das = r.rec->Das();
            kinds.push_back(das ? OS::kKindDas : OS::kKindStation);
            if (!das) {
                st_names.push_back(r.name);
                st_datum.push_back("absolute");
                for (int d = 0; d < space_dim_; ++d) { st_pos.push_back(x[d]); }
                continue;
            }
            das_row.push_back(static_cast<long long>(i));
            pts.insert(pts.end(), das->points.begin(), das->points.end());
            w.insert(w.end(), das->weights.begin(), das->weights.end());
            gauge_ptr.push_back(static_cast<long long>(pts.size()) / space_dim_);
            dir.insert(dir.end(), das->direction.begin(), das->direction.end());
            arc.push_back(das->arc_length);
            len.push_back(das->gauge_length);
            nominal.push_back(das->gauge_length_nominal);
            offset.push_back(das->gauge_offset);
        }
        auto texts = [&](hid_t g, const std::string& n, const std::vector<std::string>& v) {
            H5Id t = H5StringType(g, n);
            std::vector<const char*> c;
            for (const auto& x : v) { c.push_back(x.c_str()); }
            H5WriteDatasetAndClose(g, n, t, {static_cast<hsize_t>(v.size())}, c.data());
        };
        auto longs = [&](hid_t g, const std::string& n, const std::vector<long long>& v) {
            H5WriteDatasetAndClose(g, n, H5T_NATIVE_LLONG, {static_cast<hsize_t>(v.size())},
                                   v.data());
        };
        auto doubles = [&](hid_t g, const std::string& n, const std::vector<double>& v,
                           std::vector<hsize_t> dims) {
            H5WriteDatasetAndClose(g, n, H5T_NATIVE_DOUBLE, dims, v.data());
        };
        // What a run placed is its description: absolute positions.
        H5Id inp = H5CreateGroup(file, OS::kGroupInput);
        H5Id ist = H5CreateGroup(inp, OS::kGroupStations);
        texts(ist, OS::kDatasetName, st_names);
        doubles(ist, OS::kDatasetPosition, st_pos, {st_names.size(), dim});
        texts(ist, OS::kDatasetDatum, st_datum);
        H5Id ifb = H5CreateGroup(inp, OS::kGroupFibres);

        H5Id rg = H5CreateGroup(file, OS::kGroupReceivers);
        texts(rg, OS::kDatasetName, names);
        longs(rg, OS::kDatasetChannel, chan);
        doubles(rg, OS::kDatasetPosition, pos, {names.size(), dim});
        texts(rg, OS::kDatasetKind, kinds);
        H5Id dg = H5CreateGroup(rg, OS::kGroupDas);
        longs(dg, OS::kDatasetRow, das_row);
        longs(dg, OS::kDatasetGaugePtr, gauge_ptr);
        const hsize_t np = pts.size() / dim, nd = das_row.size();
        doubles(dg, OS::kDatasetGaugePoints, pts, {np, dim});
        doubles(dg, OS::kDatasetGaugeWeights, w, {np, dim});
        doubles(dg, OS::kDatasetDirection, dir, {nd, dim});
        doubles(dg, OS::kDatasetArcLength, arc, {nd});
        doubles(dg, OS::kDatasetGaugeLength, len, {nd});
        doubles(dg, OS::kDatasetGaugeLengthNominal, nominal, {nd});
        doubles(dg, OS::kDatasetGaugeOffset, offset, {nd});
    }

    {
    H5Id shots_root = H5CreateGroup(file, OS::kGroupShots);
    H5Id shot_group = H5CreateGroup(shots_root, std::to_string(shot_id_));
    if (!output_sources_.empty()) {
        H5Id sg = H5CreateGroup(shot_group, OS::kGroupSources);
        for (const HDF5SourceWriteEntry& e : output_sources_) {
            H5Id g = H5CreateGroup(sg, std::to_string(e.id));
            H5WriteAttr(g, OS::kAttrType, e.type);
            H5WriteAttr(g, OS::kAttrDatum, "absolute");
            const std::vector<double> x(e.position.begin(), e.position.begin() + space_dim_);
            H5WriteDatasetAndClose(g, OS::kDatasetPosition, H5T_NATIVE_DOUBLE, {dim}, x.data());
            H5WriteAttr(g, OS::kAttrPlacedPosition, x);
            if (e.type == "force") {
                const std::vector<double> f(e.direction.begin(), e.direction.begin() + space_dim_);
                H5WriteDatasetAndClose(g, OS::kDatasetF, H5T_NATIVE_DOUBLE, {dim}, f.data());
            }
            if (!e.moment_tensor.empty()) {
                const std::vector<double> m(e.moment_tensor.begin(), e.moment_tensor.end());
                H5WriteDatasetAndClose(g, OS::kDatasetM, H5T_NATIVE_DOUBLE, {m.size()}, m.data());
            }
            const std::vector<double> stf(e.stf.begin(), e.stf.end());
            H5WriteDatasetAndClose(g, OS::kDatasetStf, H5T_NATIVE_DOUBLE, {stf.size()}, stf.data());
            H5WriteAttr(g, OS::kAttrStfDt, static_cast<double>(dt_));
            H5WriteAttr(g, OS::kAttrStfT0, static_cast<double>(t0));
        }
    }

    // The records, one dataset per quantity, a row per receiver.
    H5Id data = H5CreateGroup(shot_group, OS::kGroupData);
    std::map<std::string, std::vector<const ReceiverData*>> by_key;
    for (auto& entry : receivers_) {
        for (auto& rec : entry.second) {
            const std::string key = ReceiverTypeToObservedChannel(rec.Type());
            if (key.empty()) { continue; }
            by_key[key].push_back(&rec);
        }
    }
    for (const auto& [key, recs] : by_key) {
        const int ncomp = recs.front()->NumComponents();
        const int nt = recs.front()->NumTimeSteps();
        std::vector<std::string> nm;
        std::vector<long long> ch, rw, zne_rows;
        std::vector<float> buf;
        buf.reserve(recs.size() * static_cast<size_t>(ncomp) * w_n);
        std::vector<real_t> out(static_cast<size_t>(w_n));
        for (const ReceiverData* rec : recs) {
            const size_t r = row_of.at(rec->Name());
            nm.push_back(rows[r].name);
            ch.push_back(rows[r].channel);
            rw.push_back(static_cast<long long>(r));
            const real_t* src = GatheredTrace(traces, *rec);
            // Rotated as the ASCII writer does (frame: zne), and said per row:
            // a reader turns such a row back with the station's frame.
            const bool zne = WrittenInZNE(*rec, output_zne_, space_dim_);
            zne_rows.push_back(zne ? 1 : 0);
            std::vector<real_t> rotated;
            if (zne) {
                const Geo::LocalFrame frame = StationFrame(*rec);
                rotated.resize(static_cast<size_t>(ncomp) * nt);
                for (int c = 0; c < ncomp; ++c) {
                    for (int it = 0; it < nt; ++it) {
                        rotated[static_cast<size_t>(c) * nt + it] = RotatedComponent(src, nt, frame, it, c);
                    }
                }
                src = rotated.data();
            }
            for (int c = 0; c < ncomp; ++c) {
                const real_t* comp = src + static_cast<size_t>(c) * nt;
                if (regrid) {
                    ObservedResampler::Resample(comp, nt, dt_, t0, out.data(), w_n, w_dt, w_t0,
                                                ObservedResampler::Method::Lanczos, 8);
                    for (real_t x : out) { buf.push_back(static_cast<float>(x)); }
                } else {
                    for (int i = 0; i < nt; ++i) { buf.push_back(static_cast<float>(comp[i])); }
                }
            }
        }
        H5Id kg = H5CreateGroup(data, key);
        {
            H5Id t = H5StringType(kg, OS::kDatasetName);
            std::vector<const char*> c;
            for (const auto& x : nm) { c.push_back(x.c_str()); }
            H5WriteDatasetAndClose(kg, OS::kDatasetName, t, {nm.size()}, c.data());
        }
        H5WriteDatasetAndClose(kg, OS::kDatasetChannel, H5T_NATIVE_LLONG, {ch.size()}, ch.data());
        H5WriteDatasetAndClose(kg, OS::kDatasetRow, H5T_NATIVE_LLONG, {rw.size()}, rw.data());
        std::vector<hsize_t> dims = {static_cast<hsize_t>(recs.size())};
        if (ncomp > 1) { dims.push_back(static_cast<hsize_t>(ncomp)); }
        dims.push_back(static_cast<hsize_t>(w_n));
        H5WriteDatasetAndClose(kg, OS::kDatasetData, H5T_NATIVE_FLOAT, dims, buf.data());
        const std::vector<float> ones(buf.size(), 1.0f);
        H5WriteDatasetAndClose(kg, OS::kDatasetWeight, H5T_NATIVE_FLOAT, dims, ones.data());
        if (std::find(zne_rows.begin(), zne_rows.end(), 1) != zne_rows.end()) {
            std::vector<signed char> z(zne_rows.begin(), zne_rows.end());
            H5WriteDatasetAndClose(kg, OS::kDatasetZne, H5T_NATIVE_SCHAR, {z.size()}, z.data());
        }
    }
    }
    H5CloseFile(file, full_filename);
}

// =============================================================================
// SU Format Output
// =============================================================================

std::string ReceiverArray::GetSUFileName(const std::string& outdir,
                                          const std::string& filename,
                                          ReceiverType type,
                                          int comp,
                                          int source_id) const {
    const ReceiverTypeInfo& info = ReceiverTypeInfoOf(type);
    const std::string type_str = info.name;

    std::string comp_str;
    if (info.components == ReceiverComponents::Scalar) {
        // Scalar: no component suffix
    } else if (info.components == ReceiverComponents::Vector) {
        const char* names[] = {"x", "y", "z"};
        comp_str = std::string("_") + names[comp];
    } else {
        const char* dim_names[] = {"x", "y", "z"};
        int row = comp / space_dim_;
        int col_idx = comp % space_dim_;
        comp_str = std::string("_") + dim_names[row] + dim_names[col_idx];
    }

    std::string id_str = MakeSourceIdString(source_id);
    return outdir + "/" + filename + "_" + type_str + comp_str + "_" + id_str + ".su";
}

void ReceiverArray::SaveToSU(const GatheredTraces& traces,
                              const std::string& outdir,
                              const std::string& filename,
                              int source_id,
                              real_t t0,
                              const Vector* source_pos) {
    // Precondition: Save() has already called FlushDeviceBuffer(); `traces`
    // holds every receiver's samples on rank 0.
    // Only rank 0 writes
    if (local_rank_ != 0) return;

    // The SU trace header holds ns and dt (in microseconds) as 16-bit
    // integers. A run past either limit wrote a header that disagrees with its
    // own samples -- the time axis of every trace wrong -- after a warning
    // nobody reads; refuse instead, before anything is written.
    const double dt_us = static_cast<double>(dt_) * 1.0e6;
    MFEM_VERIFY(nt_ <= 65535,
        "SU output: " << nt_ << " samples per trace, and the SU header holds at "
        "most 65535; write hdf5 instead (receivers.output.formats)");
    MFEM_VERIFY(dt_us >= 1.0 && dt_us <= 65535.0,
        "SU output: dt = " << dt_ << " s, and the SU header holds dt in "
        "microseconds from 1 to 65535; write hdf5 instead "
        "(receivers.output.formats)");

    for (auto& entry : receivers_) {
        ReceiverType type = entry.first;
        auto& receivers = entry.second;
        if (receivers.empty()) continue;

        int ncomp = receivers[0].NumComponents();

        for (int c = 0; c < ncomp; c++) {
            std::string su_filename = GetSUFileName(outdir, filename,
                                                     type, c, source_id);
            std::ofstream ofile(su_filename, std::ios::binary);
            if (!ofile) {
                MFEM_ABORT("Cannot open SU file: " << su_filename);
            }

            int num_traces = static_cast<int>(receivers.size());
            std::vector<float> trace_buf(nt_);

            for (int tr = 0; tr < num_traces; tr++) {
                auto& rec = receivers[tr];

                // Build SU trace header
                SUTraceHeader hdr;
                std::memset(&hdr, 0, sizeof(hdr));

                hdr.tracl = tr + 1;
                hdr.tracr = tr + 1;
                hdr.fldr  = source_id + 1;
                hdr.tracf = tr + 1;
                hdr.ep    = source_id + 1;
                hdr.trid  = 1;  // seismic data
                hdr.ns    = static_cast<uint16_t>(nt_);
                hdr.dt    = static_cast<uint16_t>(dt_ * 1.0e6);

                // Coordinates (scalco = -1000 for mm precision)
                hdr.scalco = -1000;
                hdr.counit = 1;  // meters
                const Vector& pos = rec.Position();
                hdr.gx = static_cast<int32_t>(pos[0] * 1000.0);
                if (space_dim_ >= 2) {
                    hdr.gy = static_cast<int32_t>(pos[1] * 1000.0);
                }

                // Source coordinates and offset
                if (source_pos) {
                    hdr.sx = static_cast<int32_t>((*source_pos)[0] * 1000.0);
                    if (space_dim_ >= 2) {
                        hdr.sy = static_cast<int32_t>((*source_pos)[1] * 1000.0);
                    }
                    // Compute offset (source-receiver distance)
                    real_t dist2 = 0.0;
                    //in 2D, compute using x only
                    if (space_dim_ == 2) {
                        real_t diff = pos[0] - (*source_pos)[0];
                        dist2 = diff * diff;
                    } 
                    else {
                        for (int d = 0; d < space_dim_; d++) {
                            real_t diff = pos[d] - (*source_pos)[d];
                            dist2 += diff * diff;
                        }
                    }
                    hdr.offset = static_cast<int32_t>(std::sqrt(dist2));
                }

                // CWP local fields
                hdr.d1  = static_cast<float>(dt_);
                hdr.f1  = static_cast<float>(t0);
                hdr.ntr = static_cast<int32_t>(num_traces);

                // Write header (240 bytes)
                ofile.write(reinterpret_cast<const char*>(&hdr),
                            sizeof(SUTraceHeader));

                // Write data as float32; component c starts c * nt_ into the
                // receiver's gathered block.
                const real_t* col = GatheredTrace(traces, rec) + c * nt_;
                for (int i = 0; i < nt_; i++) {
                    trace_buf[i] = static_cast<float>(col[i]);
                }

                ofile.write(reinterpret_cast<const char*>(trace_buf.data()),
                            nt_ * sizeof(float));
            }
            ofile.close();
        }
    }
}

ReceiverArray::GatheredTraces ReceiverArray::GatherTraces() const {
    // Rank 0 asks for every trace; the others ask for none. The bundles are
    // what the writers read: copying them on into rank 0's receivers would
    // hold every trace twice while copying, and keep the copy -- storage in
    // receivers rank 0 does not own -- for the life of the array.
    GatheredTraces traces;
    for (const auto& entry : receivers_) {
        if (entry.second.empty()) continue;
        TraceBundle all = ExchangeTraces(
            entry.first, local_rank_ == 0 ? Ids(entry.first) : std::vector<int>{});
        if (local_rank_ == 0) traces.emplace(entry.first, std::move(all));
    }
    return traces;
}

std::vector<int> ReceiverArray::Ids(ReceiverType type) const {
    std::vector<int> ids;
    const auto entry = receivers_.find(type);
    if (entry == receivers_.end()) return ids;
    for (const auto& rec : entry->second) ids.push_back(rec.Id());
    return ids;
}

TraceBundle ReceiverArray::ExchangeTraces(ReceiverType type,
                                          const std::vector<int>& want) const {
    // Each rank names the traces it needs; their owners send exactly those,
    // point to point through one Alltoallv. Nothing is replicated that no rank
    // asked for, so a rank holds its wants and, while sending, copies of its
    // own traces once per asker. The result is a separate buffer and this
    // method is const: filling non-local ReceiverData would break the
    // "allocated storage means ownership" invariant (TraceBundle.hpp).
    const auto entry = receivers_.find(type);
    const std::vector<ReceiverData> none;
    const std::vector<ReceiverData>& receivers =
        entry == receivers_.end() ? none : entry->second;

    // ncomp is a property of the type, but only ranks holding a receiver know
    // it from the data; every rank knows it from the type and the dimension.
    const int ncomp = receivers.empty() ? 0 : receivers[0].NumComponents();
    const int per = nt_ * ncomp;
    // A DAS channel's trace is whole only once its parts are in its owner's.
    MFEM_VERIFY(!IsFibreReceiverType(type) || !parts_pending_,
        "ReceiverArray::ExchangeTraces: DAS channels have parts on other ranks "
        "not yet added to their owners' traces; call SumChannelParts() first");

    std::map<int, const ReceiverData*> by_id;
    for (const auto& rec : receivers) by_id[rec.Id()] = &rec;

    std::vector<std::vector<int>> ask(num_procs_);
    for (int id : std::set<int>(want.begin(), want.end())) {
        const auto it = by_id.find(id);
        MFEM_VERIFY(it != by_id.end(),
            "ReceiverArray::ExchangeTraces: receiver id " << id
            << " is not in this array");
        ask[it->second->OwnerRank()].push_back(id);
    }

    std::vector<int> n_ask(num_procs_), n_asked(num_procs_);
    for (int r = 0; r < num_procs_; ++r) n_ask[r] = static_cast<int>(ask[r].size());
    MPI_Alltoall(n_ask.data(), 1, MPI_INT, n_asked.data(), 1, MPI_INT, comm_);

    auto displs = [&](const std::vector<int>& n, int scale) {
        std::vector<int> d(num_procs_ + 1, 0);
        for (int r = 0; r < num_procs_; ++r) {
            const long long next = static_cast<long long>(d[r])
                                   + static_cast<long long>(n[r]) * scale;
            MFEM_VERIFY(next <= INT_MAX,
                "ReceiverArray::ExchangeTraces: more than INT_MAX values in "
                "one exchange");
            d[r + 1] = static_cast<int>(next);
        }
        return d;
    };
    const std::vector<int> ask_d = displs(n_ask, 1), asked_d = displs(n_asked, 1);

    std::vector<int> ask_ids, asked_ids(asked_d[num_procs_]);
    for (const auto& a : ask) ask_ids.insert(ask_ids.end(), a.begin(), a.end());
    MPI_Alltoallv(ask_ids.data(), n_ask.data(), ask_d.data(), MPI_INT,
                  asked_ids.data(), n_asked.data(), asked_d.data(), MPI_INT,
                  comm_);

    std::vector<real_t> out(static_cast<size_t>(asked_ids.size()) * per);
    for (size_t i = 0; i < asked_ids.size(); ++i) {
        const ReceiverData& rec = *by_id.at(asked_ids[i]);
        MFEM_VERIFY(rec.IsLocal() && rec.HasDataStorage(),
            "ReceiverArray::ExchangeTraces: receiver " << rec.Name()
            << " was asked of the rank that owns it, which holds no trace; "
               "call Setup() and record before exchanging");
        std::memcpy(out.data() + i * per, rec.Data().GetData(),
                    per * sizeof(real_t));
    }

    std::vector<int> n_out(num_procs_), n_in(num_procs_);
    for (int r = 0; r < num_procs_; ++r) {
        n_out[r] = n_asked[r] * per;
        n_in[r] = n_ask[r] * per;
    }
    const std::vector<int> out_d = displs(n_asked, per), in_d = displs(n_ask, per);
    std::vector<real_t> in(static_cast<size_t>(in_d[num_procs_]));
    MPI_Alltoallv(out.data(), n_out.data(), out_d.data(), MPITypeMap<real_t>::mpi_type,
                  in.data(), n_in.data(), in_d.data(), MPITypeMap<real_t>::mpi_type,
                  comm_);

    // TraceBundle sorts by id and rejects duplicates.
    return TraceBundle(type, nt_, ncomp, std::move(ask_ids), std::move(in));
}

void ReceiverArray::ReportFilteredReceivers(const std::string& filepath) const {
    if (local_rank_ != 0 || filtered_log_.empty()) { return; }

    // Count the two reasons apart. One of them is ordinary -- a coupled run
    // locates each side on its own submesh, so a station in the water is
    // outside the solid one -- and the other means a station is simply gone.
    std::size_t outside = 0;
    for (const auto& entry : filtered_log_) {
        if (entry.reason.rfind("outside mesh", 0) == 0) { outside++; }
    }

    std::cout << "  Receivers filtered: " << filtered_log_.size();
    if (outside > 0) {
        std::cout << " (" << outside << " outside the mesh)";
    }
    std::cout << ", listed in " << filepath << std::endl;
}

void ReceiverArray::SaveFilteredLog(const std::string& filepath) const {
    // Only rank 0 writes the log
    if (local_rank_ != 0) return;

    if (filtered_log_.empty()) return;

    std::ofstream file(filepath);
    if (!file.is_open()) {
        MFEM_WARNING("Unable to open filtered receivers log file: " << filepath);
        return;
    }

    file << "# Filtered Receivers Log\n";
    file << "# Receivers excluded by domain type mismatch or because their\n";
    file << "# position lies outside the mesh / submesh.\n";
    file << "# Format: name, type, reason\n";
    file << "#\n";
    file << "# Total filtered: " << filtered_log_.size() << "\n";
    file << "#\n";

    for (const auto& entry : filtered_log_) {
        file << entry.name << ", " << entry.type << ", " << entry.reason << "\n";
    }

    file.close();
}

}  // namespace SEM
