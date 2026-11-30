// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file make_observation.cpp
 * @brief Place an observation file's description on a mesh, before any run.
 *
 *   make_observation --config sim.yaml --in input.h5 --out observation.h5
 *
 * The input is what semsws_driver.io.observation writes: stations, fibres and
 * sources with the datum each position is measured from, and the observed
 * records. This places them with the solver's own placement -- PlaceOnDatum
 * for points, LayFibres for fibres -- on the mesh, order and media the config
 * names (its simulation, mesh and material sections; nothing else is read),
 * and writes the input again with what was placed beside it:
 *
 *   /receivers/         name, channel (0 for a station), position (placed),
 *                       kind; das/ row, gauge_ptr, gauge_points, gauge_weights
 *   /shots/<id>/sources/<k>/@placed_position
 *   /shots/<id>/data/<key>/row      the receivers' rows of its records
 *   /shots/<id>/cc/a_row a_comp b_row b_comp
 *   /@mesh_id
 *
 * The input stays in the file, so a new mesh needs only this tool again, with
 * the observation file as its input. Any rank count; the result is the same.
 */

#include <mfem.hpp>

#include "simulation/MeshRecordCheck.hpp"
#include "config/ConfigLoaders.hpp"
#include "config/ConfigTypes.hpp"
#include "config/H5Read.hpp"
#include "config/H5Util.hpp"
#include "config/ObservationSchema.hpp"
#include "config/YamlConfig.hpp"
#include "srcrecv/DasFibre.hpp"
#include "srcrecv/DatumPlacement.hpp"
#include "srcrecv/FibreLayout.hpp"
#include "geo/GeoCoords.hpp"
#include "ToolArgs.hpp"
#include "ToolMain.hpp"

#include <hdf5.h>

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace mfem;
using namespace SEM;
namespace OS = SEM::ObservationSchema;

namespace {

using namespace SEM::H5Read;

/// A datum word of the file, as the run's `relative_to` would read it.
VerticalReference Datum(const std::string& word, bool sea_is_a_load, const std::string& what) {
    VerticalReference r;
    r.text = word;
    if (word == "absolute") { r.datum = VerticalDatum::Model; r.text.clear(); }
    else if (word == "surface") { r.datum = VerticalDatum::Surface; }
    else if (word == "ground") { r.datum = VerticalDatum::Ground; }
    else if (word == "seafloor") { r.datum = VerticalDatum::Seafloor; r.sea_is_a_load = sea_is_a_load; }
    else { Refuse(what + ": datum '" + word + "' is not absolute, surface, seafloor or ground"); }
    return r;
}

Placed PointOf(const double* x, int dim, const VerticalReference& datum) {
    Placed p;
    p.location.assign(x, x + dim);
    p.location.resize(3, 0.0);
    p.relative_to = datum;
    p.height_above_boundary = static_cast<real_t>(x[dim - 1]);
    p.has_height_above_boundary = datum.IsProjected();
    return p;
}

// --- the input, as read ------------------------------------------------------

struct InputFile {
    int dim = 0;
    bool geographic = false;         ///< positions are latitude, longitude, depth
    bool geocentric = false;
    std::vector<std::string> station_names;
    std::vector<Placed> stations;
    std::vector<FibreGeometry> fibres;
};

InputFile ReadInput(hid_t file, const YamlConfig& config) {
    const bool sea_is_a_load = config.GetOceanLoadConfig().enabled;
    InputFile in;
    const std::string version = AttrText(file, OS::kAttrFormatVersion);
    if (version.substr(0, version.find('.')) != OS::kFormatVersionMajor) {
        Refuse("observation input: format_version '" + version + "', expected "
               + OS::kFormatVersion);
    }
    in.dim = static_cast<int>(AttrLong(file, OS::kAttrSpaceDim));
    in.geographic = HasAttr(file, OS::kAttrCoords)
                    && AttrText(file, OS::kAttrCoords) == OS::kCoordsGeographic;
    in.geocentric = in.geographic && HasAttr(file, OS::kAttrGeocentricLatitude)
                    && AttrLong(file, OS::kAttrGeocentricLatitude) != 0;
    if (in.geographic && in.dim != 3) { Refuse("observation input: geographic positions are 3D"); }
    H5Id inp(H5Gopen2(file, OS::kGroupInput, H5P_DEFAULT), H5Id::Group);
    if (inp.id < 0) { Refuse("observation input: no /input group"); }
    {
        H5Id st(H5Gopen2(inp, OS::kGroupStations, H5P_DEFAULT), H5Id::Group);
        if (st.id >= 0 && Has(st, OS::kDatasetName)) {
            in.station_names = Texts(st, OS::kDatasetName);
            const auto pos = Doubles(st, OS::kDatasetPosition);
            const auto datum = Texts(st, OS::kDatasetDatum);
            if (pos.size() != in.station_names.size() * in.dim
                || datum.size() != in.station_names.size()) {
                Refuse("observation input: /input/stations has unequal columns");
            }
            for (size_t i = 0; i < in.station_names.size(); i++) {
                const std::string what = "station '" + in.station_names[i] + "'";
                const double* x = &pos[i * in.dim];
                in.stations.push_back(in.geographic
                    ? config.GeographicPoint(x[0], x[1], x[2], in.geocentric, datum[i])
                    : PointOf(x, in.dim, Datum(datum[i], sea_is_a_load, what)));
            }
        }
    }
    H5Id fg(H5Gopen2(inp, OS::kGroupFibres, H5P_DEFAULT), H5Id::Group);
    if (fg.id < 0) { return in; }
    if (in.geographic && !Children(fg).empty()) {
        Refuse("observation input: DAS is not supported on a global or regional "
               "(geographic) run; a fibre is laid out in a box's x/y/z only");
    }
    for (const std::string& name : Children(fg)) {
        H5Id g(H5Gopen2(fg, name.c_str(), H5P_DEFAULT), H5Id::Group);
        FibreGeometry fib;
        fib.name = name;
        fib.channels_at_points = Has(g, OS::kDatasetChannels);
        const auto pts = Doubles(g, fib.channels_at_points ? OS::kDatasetChannels
                                                           : OS::kDatasetPath);
        const auto datum = Texts(g, OS::kDatasetDatum);
        if (pts.size() != datum.size() * in.dim || datum.size() < 2) {
            Refuse("fibre '" + name + "': two or more points, one datum each");
        }
        for (size_t i = 0; i < datum.size(); i++) {
            fib.points.push_back(PointOf(&pts[i * in.dim], in.dim,
                                         Datum(datum[i], sea_is_a_load, "fibre '" + name + "'")));
        }
        fib.gauge_length = AttrDouble(g, OS::kAttrGaugeLength);
        fib.anchor = ParseGaugeAnchor(AttrText(g, OS::kAttrGaugeAnchor));
        if (!fib.channels_at_points) {
            fib.channel_spacing = AttrDouble(g, OS::kAttrChannelSpacing);
            fib.n_channels = static_cast<int>(AttrLong(g, OS::kAttrNChannels));
            fib.first_channel_at = AttrDouble(g, OS::kAttrFirstChannelAt);
        }
        if (HasAttr(g, OS::kAttrPulseLength)) {
            fib.response.pulse_length = AttrDouble(g, OS::kAttrPulseLength);
        }
        if (HasAttr(g, OS::kAttrSpatialAverage)) {
            fib.response.average_points = static_cast<int>(AttrLong(g, OS::kAttrSpatialAverage));
            fib.response.average_spacing = AttrDouble(g, OS::kAttrAverageSpacing);
            if (fib.response.average_points < 1 || !(fib.response.average_spacing > 0.0)) {
                Refuse("fibre '" + name + "': spatial_average >= 1 and average_spacing > 0");
            }
        }
        if (fib.response.pulse_length < 0.0) {
            Refuse("fibre '" + name + "': pulse_length >= 0");
        }
        if (Has(g, OS::kDatasetOrigin)) {
            const auto o = Doubles(g, OS::kDatasetOrigin);
            fib.has_origin = true;
            fib.origin = PointOf(o.data(), in.dim,
                                 Datum(AttrText(g, OS::kAttrOriginDatum), sea_is_a_load,
                                       "fibre '" + name + "' origin"));
        }
        in.fibres.push_back(std::move(fib));
    }
    return in;
}

// --- writing ------------------------------------------------------------------

void WriteDoubles(hid_t loc, const std::string& name, const std::vector<double>& v,
                  const std::vector<hsize_t>& dims) {
    if (Has(loc, name)) { H5Ldelete(loc, name.c_str(), H5P_DEFAULT); }
    H5WriteDatasetAndClose(loc, name, H5T_NATIVE_DOUBLE, dims, v.data());
}

void WriteLongs(hid_t loc, const std::string& name, const std::vector<long long>& v) {
    if (Has(loc, name)) { H5Ldelete(loc, name.c_str(), H5P_DEFAULT); }
    H5WriteDatasetAndClose(loc, name, H5T_NATIVE_LLONG, {static_cast<hsize_t>(v.size())},
                           v.data());
}

void WriteTexts(hid_t loc, const std::string& name, const std::vector<std::string>& v) {
    if (Has(loc, name)) { H5Ldelete(loc, name.c_str(), H5P_DEFAULT); }
    H5Id t = H5StringType(loc, name);
    std::vector<const char*> c;
    for (const auto& s : v) { c.push_back(s.c_str()); }
    H5WriteDatasetAndClose(loc, name, t, {static_cast<hsize_t>(v.size())}, c.data());
}

/// What identifies the mesh to a later run: its size and the sum of its
/// elements' volumes and centroids, the same however it is partitioned.
template <int Dim>
int Run(const YamlConfig& config, const std::string& in_path, const std::string& out_path) {
    SemSpace space = LoadSemSpace(config, MPI_COMM_WORLD);
    ParMesh& mesh = *space.mesh;
    const bool sea_is_a_load = config.GetOceanLoadConfig().enabled;
    std::map<std::string, std::unique_ptr<SurfaceProjector>> projectors;

    H5Id in(H5Fopen(in_path.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT), H5Id::File);
    if (in.id < 0) { Refuse("cannot open " + in_path); }
    InputFile desc = ReadInput(in, config);
    // A globe drops a point along its radius, a box along its last axis.
    const Ray ray = desc.geographic ? Ray::Radial : Ray::LastAxis;
    // A radial ray's height is a number of its own; a box's is the coordinate.
    auto height_of = [&](Vector& p, real_t& h) -> const real_t* {
        return (ray == Ray::Radial || h != p(Dim - 1)) ? &h : nullptr;
    };
    if (desc.dim != Dim) {
        Refuse(in_path + ": space_dim " + std::to_string(desc.dim) + ", the run is "
               + std::to_string(Dim) + "D");
    }

    // The table of receivers: the stations, then every fibre's channels.
    std::vector<Vector> station_pos(desc.stations.size());
    std::vector<real_t> station_h(desc.stations.size());
    std::vector<DatumRequest> requests;
    for (size_t i = 0; i < desc.stations.size(); i++) {
        station_pos[i].SetSize(Dim);
        for (int d = 0; d < Dim; d++) { station_pos[i](d) = desc.stations[i].location[d]; }
        station_h[i] = desc.stations[i].height_above_boundary;
        if (desc.stations[i].relative_to.IsProjected()) {
            requests.push_back({&station_pos[i], &desc.stations[i].relative_to,
                                "station '" + desc.station_names[i] + "'",
                                height_of(station_pos[i], station_h[i])});
        }
    }
    PlaceOnDatum(requests, mesh, projectors, ray);
    const auto channels = LayFibres(desc.fibres, Dim, FibreStep(mesh, MPI_COMM_WORLD),
                                    mesh, projectors, ray);

    std::map<std::pair<std::string, long long>, long long> row_of;
    std::vector<std::string> names, kinds;
    std::vector<long long> chan;
    std::vector<double> pos, gauge_pts, gauge_w;
    std::vector<long long> das_row, gauge_ptr{0};
    std::vector<double> das_dir, das_arc, das_len, das_nominal, das_offset;
    for (size_t i = 0; i < desc.stations.size(); i++) {
        row_of[{desc.station_names[i], 0}] = static_cast<long long>(names.size());
        names.push_back(desc.station_names[i]);
        chan.push_back(0);
        kinds.push_back(OS::kKindStation);
        for (int d = 0; d < Dim; d++) { pos.push_back(station_pos[i](d)); }
    }
    for (size_t f = 0; f < desc.fibres.size(); f++) {
        for (size_t k = 0; k < channels[f].size(); k++) {
            const DasChannel& ch = channels[f][k];
            const long long row = static_cast<long long>(names.size());
            row_of[{desc.fibres[f].name, static_cast<long long>(k + 1)}] = row;
            names.push_back(desc.fibres[f].name);
            chan.push_back(static_cast<long long>(k + 1));
            kinds.push_back(OS::kKindDas);
            for (int d = 0; d < Dim; d++) { pos.push_back(ch.position[d]); }
            das_row.push_back(row);
            for (int d = 0; d < Dim; d++) { das_dir.push_back(ch.direction[d]); }
            das_arc.push_back(ch.arc_length);
            das_len.push_back(ch.gauge_length);
            das_nominal.push_back(ch.gauge_length_nominal);
            das_offset.push_back(ch.gauge_offset);
            for (size_t p = 0; p < ch.points.size(); p++) {
                gauge_pts.push_back(ch.points[p]);
                gauge_w.push_back(ch.weights[p]);
            }
            gauge_ptr.push_back(static_cast<long long>(gauge_pts.size() / Dim));
        }
    }

    // Every rank placed the same; rank 0 writes.
    std::vector<std::pair<std::string, std::vector<double>>> source_pos;   // path, placed
    std::map<std::string, std::vector<double>> source_m;   // path, x/y/z tensor from m_rtp
    {
        // Sources: points placed on their datum, or a fibre channel's position.
        H5Id shots(H5Gopen2(in, OS::kGroupShots, H5P_DEFAULT), H5Id::Group);
        if (shots.id < 0) { Refuse(in_path + ": no shots"); }
        std::vector<std::string> paths;
        std::vector<Vector> spos;
        std::vector<VerticalReference> sdatum;
        std::vector<real_t> sh;
        for (const std::string& shot : Children(shots)) {
            H5Id sg(H5Gopen2(shots, (shot + "/" + OS::kGroupSources).c_str(), H5P_DEFAULT),
                    H5Id::Group);
            if (sg.id < 0) { Refuse("shot " + shot + " has no source"); }
            for (const std::string& k : Children(sg)) {
                H5Id g(H5Gopen2(sg, k.c_str(), H5P_DEFAULT), H5Id::Group);
                const std::string where = "shot " + shot + " source " + k;
                paths.push_back(shot + "/" + OS::kGroupSources + "/" + k);
                Vector v(Dim);
                if (HasAttr(g, OS::kAttrChannel)) {
                    const std::string ref = AttrText(g, OS::kAttrChannel);
                    const auto colon = ref.rfind(':');
                    const auto it = row_of.find({ref.substr(0, colon),
                                                 std::stoll(ref.substr(colon + 1))});
                    if (colon == std::string::npos || it == row_of.end()) {
                        Refuse(where + ": no fibre channel '" + ref + "'");
                    }
                    for (int d = 0; d < Dim; d++) { v(d) = pos[it->second * Dim + d]; }
                    sdatum.emplace_back();
                    sh.push_back(v(Dim - 1));
                } else if (desc.geographic) {
                    const auto x = Doubles(g, OS::kDatasetPosition);
                    const Placed p = config.GeographicPoint(x[0], x[1], x[2], desc.geocentric,
                                                            AttrText(g, OS::kAttrDatum));
                    for (int d = 0; d < Dim; d++) { v(d) = p.location[d]; }
                    sdatum.push_back(p.relative_to);
                    sh.push_back(p.height_above_boundary);
                    if (Has(g, OS::kDatasetMRtp)) {
                        // A catalogue's r/theta/phi tensor, at the source's
                        // latitude and longitude, in the mesh's x/y/z.
                        const auto m = Doubles(g, OS::kDatasetMRtp);
                        Geo::MomentTensorRTP rtp{m[0], m[1], m[2], m[3], m[4], m[5]};
                        const Geo::SymTensor3 c = config.GeoTransformOrNull()->MomentTensorToCartesian(
                            rtp, x[0], x[1], desc.geocentric);
                        source_m[paths.back()] = {c.xx, c.yy, c.zz, c.xy, c.xz, c.yz};
                    }
                } else {
                    const auto x = Doubles(g, OS::kDatasetPosition);
                    for (int d = 0; d < Dim; d++) { v(d) = x[d]; }
                    sdatum.push_back(Datum(AttrText(g, OS::kAttrDatum), sea_is_a_load, where));
                    sh.push_back(v(Dim - 1));
                }
                spos.push_back(v);
            }
        }
        requests.clear();
        for (size_t i = 0; i < spos.size(); i++) {
            if (sdatum[i].IsProjected()) {
                requests.push_back({&spos[i], &sdatum[i], "source at " + paths[i],
                                    height_of(spos[i], sh[i])});
            }
        }
        PlaceOnDatum(requests, mesh, projectors, ray);
        for (size_t i = 0; i < spos.size(); i++) {
            source_pos.emplace_back(paths[i], std::vector<double>(spos[i].GetData(),
                                                                  spos[i].GetData() + Dim));
        }
    }

    // Every station and source must be in the mesh: an absolute one above the
    // ground is the user's to move. (A fibre's channels lie on chords of its
    // placed curve, a sagitta off the boundary, and are checked by the run as
    // its gauges are.)
    {
        std::vector<double> all(pos.begin(), pos.begin() + desc.stations.size() * Dim);
        for (const auto& s : source_pos) { all.insert(all.end(), s.second.begin(), s.second.end()); }
        const int n = static_cast<int>(all.size() / Dim);
        DenseMatrix pts(Dim, n);
        for (int i = 0; i < n; i++) {
            for (int d = 0; d < Dim; d++) { pts(d, i) = all[static_cast<size_t>(i) * Dim + d]; }
        }
        Array<int> elem;
        Array<IntegrationPoint> ips;
        mesh.FindPoints(pts, elem, ips, false);
        for (int i = 0; i < n; i++) {
            if (elem[i] >= 0) { continue; }
            std::ostringstream what;
            const int ns = static_cast<int>(desc.stations.size());
            what << (i < ns ? "station '" + names[i] + "'"
                            : "source at " + source_pos[i - ns].first)
                 << " is outside the mesh at (";
            for (int d = 0; d < Dim; d++) { what << (d ? ", " : "") << pts(d, i); }
            what << ")";
            Refuse(what.str() + ". A point given with datum 'absolute' is used as given; "
                   "give it below the ground, or give it a datum.");
        }
    }

    const std::string mesh_id = MeshIdentity(mesh);
    if (Mpi::Root()) {
        in.reset();
        std::filesystem::copy_file(in_path, out_path,
                                   std::filesystem::copy_options::overwrite_existing);
        H5Id out(H5Fopen(out_path.c_str(), H5F_ACC_RDWR, H5P_DEFAULT), H5Id::File);
        if (out.id < 0) { Refuse("cannot write " + out_path); }
        H5WriteAttr(out, OS::kAttrMeshId, mesh_id);
        if (Has(out, OS::kGroupReceivers)) { H5Ldelete(out, OS::kGroupReceivers, H5P_DEFAULT); }
        H5Id rg = H5CreateGroup(out, OS::kGroupReceivers);
        WriteTexts(rg, OS::kDatasetName, names);
        WriteLongs(rg, OS::kDatasetChannel, chan);
        WriteDoubles(rg, OS::kDatasetPosition, pos, {static_cast<hsize_t>(names.size()),
                                                     static_cast<hsize_t>(Dim)});
        WriteTexts(rg, OS::kDatasetKind, kinds);
        H5Id dg = H5CreateGroup(rg, OS::kGroupDas);
        WriteLongs(dg, OS::kDatasetRow, das_row);
        WriteLongs(dg, OS::kDatasetGaugePtr, gauge_ptr);
        const hsize_t np = gauge_pts.size() / Dim;
        WriteDoubles(dg, OS::kDatasetGaugePoints, gauge_pts, {np, static_cast<hsize_t>(Dim)});
        WriteDoubles(dg, OS::kDatasetGaugeWeights, gauge_w, {np, static_cast<hsize_t>(Dim)});
        const hsize_t nd = das_row.size();
        WriteDoubles(dg, OS::kDatasetDirection, das_dir, {nd, static_cast<hsize_t>(Dim)});
        WriteDoubles(dg, OS::kDatasetArcLength, das_arc, {nd});
        WriteDoubles(dg, OS::kDatasetGaugeLength, das_len, {nd});
        WriteDoubles(dg, OS::kDatasetGaugeLengthNominal, das_nominal, {nd});
        WriteDoubles(dg, OS::kDatasetGaugeOffset, das_offset, {nd});

        H5Id shots(H5Gopen2(out, OS::kGroupShots, H5P_DEFAULT), H5Id::Group);
        for (const auto& s : source_pos) {
            H5Id g(H5Gopen2(shots, s.first.c_str(), H5P_DEFAULT), H5Id::Group);
            if (HasAttr(g, OS::kAttrPlacedPosition)) { H5Adelete(g, OS::kAttrPlacedPosition); }
            H5WriteAttr(g, OS::kAttrPlacedPosition, s.second);
            const auto m = source_m.find(s.first);
            if (m != source_m.end()) { WriteDoubles(g, OS::kDatasetM, m->second, {6}); }
        }
        auto row = [&](const std::string& name, long long channel, const std::string& where) {
            const auto it = row_of.find({name, channel});
            if (it == row_of.end()) {
                Refuse(where + ": no receiver '" + name + "'"
                       + (channel ? " channel " + std::to_string(channel) : std::string()));
            }
            return it->second;
        };
        for (const std::string& shot : Children(shots)) {
            const std::string data = shot + "/" + OS::kGroupData;
            if (Has(shots, shot) && Has(shots, data)) {
                H5Id dgp(H5Gopen2(shots, data.c_str(), H5P_DEFAULT), H5Id::Group);
                for (const std::string& key : Children(dgp)) {
                    H5Id kg(H5Gopen2(dgp, key.c_str(), H5P_DEFAULT), H5Id::Group);
                    const auto rn = Texts(kg, OS::kDatasetName);
                    const auto rc = Longs(kg, OS::kDatasetChannel);
                    std::vector<long long> rows;
                    for (size_t i = 0; i < rn.size(); i++) {
                        rows.push_back(row(rn[i], rc[i], "shot " + shot + " " + key));
                    }
                    WriteLongs(kg, OS::kDatasetRow, rows);
                }
            }
            const std::string cc = shot + "/" + OS::kGroupCc;
            if (!Has(shots, cc)) { continue; }
            H5Id cg(H5Gopen2(shots, cc.c_str(), H5P_DEFAULT), H5Id::Group);
            for (const char* side : {"a", "b"}) {
                const std::string s(side);
                const auto n = Texts(cg, s + "_name");
                const auto sub = Texts(cg, s + "_sub");
                std::vector<long long> rows, comps;
                for (size_t i = 0; i < n.size(); i++) {
                    const bool is_channel = !sub[i].empty() && std::isdigit(
                        static_cast<unsigned char>(sub[i][0]));
                    rows.push_back(row(n[i], is_channel ? std::stoll(sub[i]) : 0,
                                       "shot " + shot + " cc"));
                    comps.push_back(sub[i] == "y" ? 1 : sub[i] == "z" ? 2 : 0);
                }
                WriteLongs(cg, s + "_row", rows);
                WriteLongs(cg, s + "_comp", comps);
            }
        }
        H5CloseFile(out, out_path);
        std::cout << "make_observation: " << desc.stations.size() << " stations, "
                  << das_row.size() << " DAS channels, " << source_pos.size()
                  << " sources placed; wrote " << out_path << std::endl;
    }
    return 0;
}

}  // namespace

static int Main(int argc, char* argv[]) {
    Mpi::Init(argc, argv);
    Hypre::Init();
    std::string config_file, in_path, out_path;
    ToolArgs args("make_observation", argc, argv);
    args.Usage("Usage: make_observation --config <sim.yaml> --in <input.h5> --out <observation.h5>\n"
               "  --config  the run's YAML: its simulation, mesh and material are read\n"
               "  --in      the description (semsws_driver.io.observation), or an\n"
               "            observation file to place again on a new mesh\n"
               "  --out     the observation file\n");
    args.Add({"--config"}, config_file);
    args.Add({"--in"}, in_path);
    args.Add({"--out"}, out_path);
    if (!args.Parse()) { return args.ExitCode(); }
    if (config_file.empty() || in_path.empty() || out_path.empty()) {
        return args.Fail("--config, --in and --out are required");
    }
    YamlConfig config(config_file, YamlConfig::Scope::Mesh);
    if (!config.IsValid()) {
        if (Mpi::Root()) { std::cerr << "Error validating config: " << config.GetValidationError() << "\n"; }
        return 1;
    }
    return config.GetDimension() == 2 ? Run<2>(config, in_path, out_path)
                                      : Run<3>(config, in_path, out_path);
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
