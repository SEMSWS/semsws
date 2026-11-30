// SPDX-License-Identifier: GPL-3.0-or-later
#include "mesher/box/BoxConfig.hpp"

#include "mesher/common/BoxRules.hpp"

#include <algorithm>
#include <stdexcept>

namespace mesher::box {

namespace {

[[noreturn]] void Refuse(const std::string& why) { throw std::invalid_argument(why); }

/// A mapping of the description, under the name messages use for it.
struct Block {
    YAML::Node node;
    std::string path;

    std::string Name(const std::string& key) const {
        return path.empty() ? key : path + "." + key;
    }
    bool Has(const std::string& key) const { return node.IsMap() && node[key].IsDefined(); }
    Block At(const std::string& key) const {
        Block below{Has(key) ? node[key] : YAML::Node(), Name(key)};
        if (Has(key) && !below.node.IsMap() && !below.node.IsNull()) {
            Refuse(below.path + " must be a mapping");
        }
        return below;
    }
    /// `value` from the key, left as it is when the key is absent.
    template <typename T>
    void Read(const std::string& key, T& value, const char* what) const {
        if (!Has(key)) { return; }
        try {
            value = node[key].as<T>();
        } catch (const YAML::Exception&) {
            Refuse(Name(key) + " must be " + what);
        }
    }
    void Need(const std::string& key, const std::string& why = "") const {
        if (!Has(key)) {
            Refuse("Missing required parameter: " + Name(key)
                   + (why.empty() ? "" : " (" + why + ")"));
        }
    }
    /// The entries of a list of mappings.
    std::vector<Block> Entries(const std::string& key) const {
        std::vector<Block> out;
        if (!Has(key) || node[key].IsNull()) { return out; }
        if (!node[key].IsSequence()) { Refuse(Name(key) + " must be a list"); }
        for (std::size_t i = 0; i < node[key].size(); i++) {
            out.push_back({node[key][i], Name(key) + "[" + std::to_string(i) + "]"});
            if (!out.back().node.IsMap()) { Refuse(out.back().path + " must be a mapping"); }
        }
        return out;
    }
};

constexpr const char* kNumber = "a number";
constexpr const char* kWhole = "a whole number";
constexpr const char* kText = "a text";
constexpr const char* kSwitch = "true or false";

/// Reads one description, at mesh.box or at the old top-level `box:`.
class Reader {
public:
    Reader(BoxConfig& out, bool old_place) : out_(out), old_(old_place) {}

    void ReadBox(const Block& box, int dim) {
        std::vector<std::string> keys = BoxKeys();
        keys.push_back("ppw");
        if (old_) { keys.push_back("dimension"); }
        CheckKeys(box, keys);

        BoxSpec& spec = out_.spec;
        spec.dim = dim;
        if (dim != 2 && dim != 3) {
            Refuse((old_ ? box.Name("dimension") : "simulation.dimension") + " must be 2 or 3");
        }

        spec.origin.assign(dim, 0.0);
        box.Read("origin", spec.origin, "a list of numbers");
        Length(box.Name("origin"), spec.origin.size(), dim, "an entry for each dimension");

        std::vector<real_t> size(1, 1.0);
        std::vector<int> elements(1, 1);
        if (!old_) {
            box.Need("size");
            box.Need("elements");
        }
        box.Read("size", size, "a list of numbers");
        box.Read("elements", elements, "a list of whole numbers");
        const char* lateral = "dimension - 1 entries, the lateral directions";
        Length(box.Name("size"), size.size(), dim - 1, lateral);
        Length(box.Name("elements"), elements.size(), dim - 1, lateral);
        for (real_t s : size) { Positive(box.Name("size"), s); }
        for (int n : elements) { AtLeastOne(box.Name("elements"), n); }
        spec.sx = size[0];
        spec.nx = elements[0];
        if (dim == 3) {
            spec.sy = size[1];
            spec.ny = elements[1];
        }

        box.Read("geometry_order", spec.geometry_order, kWhole);
        AtLeastOne(box.Name("geometry_order"), spec.geometry_order);

        if (box.Has("ppw") && box.Has("topography_nodes")) {
            Refuse(box.Name("ppw") + " is the old name of " + box.Name("topography_nodes")
                   + " and both are given; keep topography_nodes");
        }
        if (box.Has("ppw") && !old_) {
            Warn(box.Name("ppw") + " is now " + box.Name("topography_nodes")
                 + "; the old name is still read");
        }
        box.Read("ppw", out_.topography_nodes, kNumber);
        box.Read("topography_nodes", out_.topography_nodes, kNumber);
        Positive(box.Name("topography_nodes"), out_.topography_nodes);

        ReadBands(box);
        ReadSurfaces(box);
        ReadDry(box);
        const std::string why = ValidateBoxSpec(spec);
        if (!why.empty()) { Refuse(box.path + ": " + why); }
    }

private:
    void ReadBands(const Block& box) {
        const std::vector<Block> bands = box.Entries("bands");
        if (bands.empty()) {
            Refuse(box.Name("bands") + " must be a non-empty list, from the surface downward");
        }
        for (const Block& b : bands) {
            CheckKeys(b, BandKeys());
            BoxBand band;
            b.Need("thickness");
            b.Need("elements");
            b.Read("thickness", band.thickness, kNumber);
            b.Read("elements", band.elements, kWhole);
            b.Read("attribute", band.attribute, kWhole);
            b.Read("fluid", band.is_fluid, kSwitch);
            b.Read("double_below", band.double_below, kSwitch);
            b.Read("name", band.name, kText);
            Positive(b.Name("thickness"), band.thickness);
            AtLeastOne(b.Name("elements"), band.elements);
            AtLeastOne(b.Name("attribute"), band.attribute);
            out_.spec.bands.push_back(band);
        }
    }

    void ReadSurfaces(const Block& box) {
        const BoxSpec& spec = out_.spec;
        std::vector<BandShape> bands(spec.bands.size());
        for (std::size_t i = 0; i < bands.size(); i++) { bands[i].name = spec.bands[i].name; }
        for (const Block& s : box.Entries("surfaces")) {
            CheckKeys(s, SurfaceKeys());
            BoxSurface surface;
            s.Need("at", "`top` or the name of a band");
            s.Need("file");
            s.Read("name", surface.name, kText);
            s.Read("at", surface.at, kText);
            s.Read("file", surface.file, kText);
            s.Read("taper_depth", surface.taper_depth, kNumber);
            s.Read("taper_above", surface.taper_above, kNumber);
            const std::string why = CheckSurfaceAt(surface.at, bands);
            if (!why.empty()) { Refuse(s.Name("at") + ": " + why); }

            const real_t top = spec.origin.back() + spec.TotalThickness();
            surface.level = top;
            for (std::size_t i = 0; surface.at != "top" && i < spec.bands.size(); i++) {
                surface.level -= spec.bands[i].thickness;   // top-down
                if (spec.bands[i].name == surface.at) { break; }
            }
            out_.surfaces.push_back(surface);
        }
    }

    void ReadDry(const Block& box) {
        BoxSpec& spec = out_.spec;
        out_.dry_min.assign(spec.bands.size(), 0.0);
        std::vector<std::string> at;
        for (const BoxSurface& s : out_.surfaces) { at.push_back(s.at); }
        const std::vector<Block> bands = box.Entries("bands");
        for (std::size_t i = 0; i < spec.bands.size(); i++) {
            if (!bands[i].Has("dry")) { continue; }
            const Block dry = bands[i].At("dry");
            CheckKeys(dry, DryKeys());
            dry.Need("attribute", "the solid band the land columns become");
            dry.Need("min_thickness", "[m]");
            BoxBand& band = spec.bands[i];
            dry.Read("attribute", band.dry_attribute, kWhole);
            dry.Read("min_thickness", out_.dry_min[i], kNumber);
            BandShape shape;
            shape.name = band.name;
            shape.thickness = band.thickness;
            const std::string why = CheckDry(shape, out_.dry_min[i], at);
            if (!why.empty()) { Refuse(dry.path + ": " + why); }
            band.dry.assign(spec.nx, 0);
        }
    }

    void CheckKeys(const Block& block, const std::vector<std::string>& allowed) {
        if (!block.node.IsMap()) { return; }
        for (const auto& kv : block.node) {
            const std::string key = kv.first.as<std::string>();
            if (std::find(allowed.begin(), allowed.end(), key) != allowed.end()) { continue; }
            std::string list;
            for (const std::string& a : allowed) { list += (list.empty() ? "" : ", ") + a; }
            const std::string why = "Unknown key `" + key + "` in " + block.path + " (allowed: "
                                  + list + ")";
            // The old place never looked, and goes on reading what it read.
            if (!old_) { Refuse(why); }
            Warn(why + "; it is not read");
        }
    }

    void Warn(const std::string& what) { out_.warnings.push_back(what); }

    static void Length(const std::string& name, std::size_t n, int want, const char* what) {
        if (static_cast<int>(n) != want) { Refuse(name + " must have " + what); }
    }
    static void Positive(const std::string& name, real_t v) {
        if (!(v > 0.0)) { Refuse(name + " must be positive"); }
    }
    static void AtLeastOne(const std::string& name, int n) {
        if (n < 1) { Refuse(name + " must be a whole number of at least 1"); }
    }

    BoxConfig& out_;
    bool old_;
};

void ReadInto(const YAML::Node& root, BoxConfig& out) {
    const Block top{root, ""};
    const Block mesh = top.At("mesh");
    if (top.Has("box") && mesh.Has("box")) {
        Refuse("both mesh.box and a top-level `box:` describe the mesh; keep mesh.box");
    }
    if (top.Has("box")) {
        out.warnings.push_back(
            "a top-level `box:` is now mesh.box of the run's own YAML (with mesh.type: box,"
            " mesh.file and simulation.dimension beside it); the old place is still read");
        const Block box = top.At("box");
        int dim = 2;
        box.Read("dimension", dim, kWhole);
        Reader(out, true).ReadBox(box, dim);
        return;
    }

    std::string type;
    mesh.Need("type");
    mesh.Read("type", type, kText);
    if (type != "box") {
        Refuse("mesh.type = " + type + "; box_mesh builds mesh.type = box");
    }
    mesh.Need("file", "where the mesh is written, and the run reads it");
    mesh.Read("file", out.mesh_file, kText);
    mesh.Need("box", "the geometry");
    const Block simulation = top.At("simulation");
    int dim = 0;
    simulation.Need("dimension");
    simulation.Read("dimension", dim, kWhole);
    Reader(out, false).ReadBox(mesh.At("box"), dim);
}

}  // namespace

std::string ReadBoxConfig(const YAML::Node& root, BoxConfig& out) {
    out = BoxConfig();
    try {
        ReadInto(root, out);
    } catch (const std::invalid_argument& refusal) {
        return refusal.what();
    }
    return {};
}

}  // namespace mesher::box
