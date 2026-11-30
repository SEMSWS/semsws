// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file LayeredModel.cpp
 * @brief Reading a radial model from a file
 */

#include "geo/LayeredModel.hpp"

#include "geo/GeoConstants.hpp"

#include <yaml-cpp/yaml.h>

#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace SEM {
namespace Geo {

namespace {

[[noreturn]] void Invalid(const std::string& path, const std::string& what) {
    throw std::invalid_argument(path + ": " + what);
}

/// Every key a layer may carry. Anything else is a typo, and saying so is
/// cheaper than letting it be silently ignored -- the same rule YamlConfig
/// applies to every block of a run.
const std::set<std::string>& LayerKeys() {
    static const std::set<std::string> keys = {
        "name",   "bottom",
        "vp",     "vs",     "rho",
        "vp_top", "vs_top", "rho_top",
        "vp_bottom", "vs_bottom", "rho_bottom",
        "qkappa", "qmu"
    };
    return keys;
}

void CheckKeys(const YAML::Node& node, const std::set<std::string>& allowed,
               const std::string& path, const std::string& context) {
    if (!node || !node.IsMap()) { return; }
    for (const auto& entry : node) {
        const std::string key = entry.first.as<std::string>();
        if (allowed.count(key) == 0) {
            std::ostringstream oss;
            oss << "unknown key `" << key << "` in " << context << " (allowed: ";
            bool first = true;
            for (const std::string& k : allowed) {
                if (!first) { oss << ", "; }
                oss << k;
                first = false;
            }
            oss << ")";
            Invalid(path, oss.str());
        }
    }
}

/**
 * @brief One property as a linear polynomial in x = r / surface_radius.
 *
 * A constant is `vp`; a gradient is `vp_top` and `vp_bottom`, which is the
 * degree-one form PREM's own layers use, so a gradient costs nothing anywhere
 * downstream. Giving both is a contradiction rather than a preference.
 */
void ReadProperty(const YAML::Node& layer, const std::string& what,
                  double r_bottom, double r_top, double surface_radius,
                  const std::string& path, const std::string& context,
                  bool required, double out[4]) {
    const YAML::Node flat = layer[what];
    const YAML::Node top = layer[what + "_top"];
    const YAML::Node bottom = layer[what + "_bottom"];

    if (flat && (top || bottom)) {
        Invalid(path, context + ": `" + what + "` and `" + what +
                          "_top`/`" + what + "_bottom` both given; a layer is "
                          "either constant or a gradient");
    }
    if (static_cast<bool>(top) != static_cast<bool>(bottom)) {
        Invalid(path, context + ": a gradient needs both `" + what +
                          "_top` and `" + what + "_bottom`");
    }

    out[0] = out[1] = out[2] = out[3] = 0.0;
    if (flat) {
        out[0] = flat.as<double>();
        return;
    }
    if (!top) {
        if (required) {
            Invalid(path, context + ": no `" + what + "`");
        }
        return;
    }

    // v(x) = a + b x with x = r / surface_radius, matched at the two edges.
    const double v_top = top.as<double>();
    const double v_bottom = bottom.as<double>();
    const double x_top = r_top / surface_radius;
    const double x_bottom = r_bottom / surface_radius;
    if (x_top <= x_bottom) {
        Invalid(path, context + ": the layer has no thickness");
    }
    out[1] = (v_top - v_bottom) / (x_top - x_bottom);
    out[0] = v_bottom - out[1] * x_bottom;
}

}  // namespace

LayeredModel::LayeredModel(std::vector<RadialLayer> layers,
                           double surface_radius, std::string name)
    : layers_(std::move(layers)),
      surface_radius_(surface_radius),
      name_(std::move(name)) {}

std::unique_ptr<LayeredModel> ReadLayeredModel(const std::string& path) {
    {
        std::ifstream probe(path);
        if (!probe) { Invalid(path, "cannot be opened"); }
    }

    YAML::Node root;
    try {
        root = YAML::LoadFile(path);
    } catch (const YAML::Exception& e) {
        Invalid(path, std::string("is not valid YAML: ") + e.what());
    }

    CheckKeys(root, {"surface_radius", "layers", "name"}, path, "the file");

    const double surface_radius = root["surface_radius"]
                                      ? root["surface_radius"].as<double>()
                                      : kEarthRadius;
    if (!(surface_radius > 0.0)) {
        Invalid(path, "surface_radius must be positive");
    }

    const YAML::Node layers = root["layers"];
    if (!layers || !layers.IsSequence() || layers.size() == 0) {
        Invalid(path, "needs a `layers` list, written from the top down");
    }

    // Depths from the top down, which is how a section is drawn. The bottom of
    // one layer is the top of the next, so only the bottoms are written.
    std::vector<RadialLayer> table;
    std::vector<GriddedBottom> gridded;
    double previous_depth = 0.0;
    for (std::size_t i = 0; i < layers.size(); i++) {
        const YAML::Node entry = layers[i];
        std::ostringstream context;
        context << "layer " << i;
        if (entry["name"]) { context << " (" << entry["name"].as<std::string>() << ")"; }
        const std::string where = context.str();

        if (!entry.IsMap()) { Invalid(path, where + " is not a mapping"); }
        CheckKeys(entry, LayerKeys(), path, where);

        if (!entry["bottom"]) {
            Invalid(path, where + ": no `bottom`, the depth its base sits at");
        }
        // A depth, or a grid and the depth to hang it on.
        double depth = 0.0;
        std::string grid_path;
        const YAML::Node bottom = entry["bottom"];
        if (bottom.IsMap()) {
            CheckKeys(bottom, {"grid", "nominal"}, path, where + " bottom");
            if (!bottom["grid"] || !bottom["nominal"]) {
                Invalid(path, where + ": a bottom given as a mapping needs "
                                      "both `grid` and `nominal`, the depth the "
                                      "grid varies about");
            }
            grid_path = bottom["grid"].as<std::string>();
            depth = bottom["nominal"].as<double>();
        } else {
            depth = bottom.as<double>();
        }
        if (!(depth > previous_depth)) {
            std::ostringstream oss;
            oss << where << ": bottom " << depth << " m is not below the layer "
                << "above it, which ends at " << previous_depth << " m";
            Invalid(path, oss.str());
        }
        if (depth >= surface_radius) {
            std::ostringstream oss;
            oss << where << ": bottom " << depth
                << " m is at or below the centre";
            Invalid(path, oss.str());
        }

        RadialLayer layer;
        layer.name = entry["name"] ? entry["name"].as<std::string>() : where;
        layer.r_top = surface_radius - previous_depth;
        layer.r_bottom = surface_radius - depth;

        ReadProperty(entry, "vp", layer.r_bottom, layer.r_top, surface_radius,
                     path, where, /*required=*/true, layer.vp);
        ReadProperty(entry, "rho", layer.r_bottom, layer.r_top, surface_radius,
                     path, where, /*required=*/true, layer.rho);
        // A layer with no shear velocity is a fluid, which is a thing a model
        // may legitimately say, so vs is the one property that may be absent.
        ReadProperty(entry, "vs", layer.r_bottom, layer.r_top, surface_radius,
                     path, where, /*required=*/false, layer.vs);

        layer.qkappa = entry["qkappa"] ? entry["qkappa"].as<double>() : 0.0;
        layer.qmu = entry["qmu"] ? entry["qmu"].as<double>() : 0.0;

        if (!grid_path.empty()) {
            gridded.push_back(GriddedBottom{layer.name, grid_path,
                                            layer.r_bottom});
        }
        table.push_back(layer);
        previous_depth = depth;
    }

    // The table is ordered from the centre outward everywhere else in this
    // codebase, and the file is written the other way round.
    std::reverse(table.begin(), table.end());

    const std::string name =
        root["name"] ? root["name"].as<std::string>() : path;
    // Written top down, so `gridded` is already outermost first, which is the
    // order the fits have to run in.
    std::unique_ptr<LayeredModel> model(
        new LayeredModel(std::move(table), surface_radius, name));
    model->SetGridded(std::move(gridded));
    return model;
}

std::unique_ptr<RadialModel1D> MakeRadialModelOrFile(const std::string& name) {
    std::unique_ptr<RadialModel1D> built_in = MakeRadialModel(name);
    if (built_in) { return built_in; }
    if (!std::ifstream(name)) {
        Invalid("1D model '" + name + "'", "neither built in (" + BuiltinRadialModelList()
                + ") nor a file that can be opened");
    }
    return ReadLayeredModel(name);
}

}  // namespace Geo
}  // namespace SEM
