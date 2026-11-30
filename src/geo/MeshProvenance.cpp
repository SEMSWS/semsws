// SPDX-License-Identifier: GPL-3.0-or-later
#include "geo/MeshProvenance.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ostream>
#include <sstream>
#include <stdexcept>

namespace SEM {

namespace {

/// The line that opens the record, and the marker the reader keys on.
const char* kMarker = "# how this mesh was built";

/// Paths may hold spaces, so a value runs to the end of the line. An empty
/// value would leave the key alone on its line and read back as a missing key,
/// so it is written explicitly.
const char* kNone = "-";

std::string ReadValue(const std::string& line, std::size_t key_length) {
    std::size_t i = key_length;
    while (i < line.size() && (line[i] == ' ' || line[i] == '\t')) { i++; }
    std::size_t end = line.size();
    while (end > i && (line[end - 1] == '\r' || line[end - 1] == ' ')) { end--; }
    const std::string value = line.substr(i, end - i);
    return value == kNone ? std::string() : value;
}

bool Match(const std::string& line, const char* key, std::string& value) {
    const std::string k(key);
    if (line.compare(0, k.size(), k) != 0) { return false; }
    if (line.size() > k.size() && line[k.size()] != ' ' &&
        line[k.size()] != '\t') {
        return false;
    }
    value = ReadValue(line, k.size());
    return true;
}

}  // namespace

void WriteMeshProvenance(std::ostream& out, const MeshProvenance& p) {
    out << "\n" << kMarker << "\n";
    out << "# Repeated in the solver config and not recoverable from the mesh,\n";
    out << "# so a run that disagrees is stopped rather than quietly biased.\n";
    out << "built_model " << (p.model.empty() ? kNone : p.model) << "\n";
    out << "built_ellipticity " << (p.ellipticity ? 1 : 0) << "\n";
    out << "built_order " << p.order << "\n";
    out << "built_geometry_order " << p.geometry_order << "\n";
    out << "built_domain " << (p.domain.empty() ? kNone : p.domain) << "\n";
    out << "built_topography "
        << (p.topography.empty() ? kNone : p.topography) << "\n";
    out << "built_crust1 " << (p.crust1.empty() ? kNone : p.crust1) << "\n";
    if (!p.layer_of_attribute.empty()) {
        out << "#\n";
        out << "# Which of the model's layers each element attribute is. The\n";
        out << "# mesher had the layering in front of it; nothing downstream\n";
        out << "# does. An attribute the mesh does not use has no line.\n";
        out << "#            attribute  layer\n";
        for (std::size_t i = 0; i < p.layer_of_attribute.size(); i++) {
            if (p.layer_of_attribute[i].empty()) { continue; }
            std::ostringstream number;
            number << i + 1;
            out << "built_layer  " << std::setw(9) << number.str() << "  "
                << p.layer_of_attribute[i] << "\n";
        }
    }
}

MeshProvenance ReadMeshProvenance(const std::string& path) {
    std::ifstream in(path.c_str());
    if (!in) {
        throw std::runtime_error("ReadMeshProvenance: cannot read " + path);
    }

    MeshProvenance p;
    std::string line, value;
    while (std::getline(in, line)) {
        if (Match(line, "built_model", value)) {
            p.model = value;
            p.recorded = true;
        } else if (Match(line, "built_ellipticity", value)) {
            p.ellipticity = (value == "1");
            p.recorded = true;
        } else if (Match(line, "built_order", value)) {
            p.order = std::stoi(value);
            p.recorded = true;
        } else if (Match(line, "built_geometry_order", value)) {
            p.geometry_order = std::stoi(value);
            p.recorded = true;
        } else if (Match(line, "built_domain", value)) {
            p.domain = value;
            p.recorded = true;
        } else if (Match(line, "built_topography", value)) {
            p.topography = value;
            p.recorded = true;
        } else if (Match(line, "built_crust1", value)) {
            p.crust1 = value;
            p.recorded = true;
        } else if (Match(line, "built_layer", value)) {
            std::istringstream in_layer(value);
            int attribute = 0;
            std::string layer;
            if (in_layer >> attribute >> layer && attribute >= 1) {
                if (p.layer_of_attribute.size() <
                    static_cast<std::size_t>(attribute)) {
                    p.layer_of_attribute.resize(attribute);
                }
                p.layer_of_attribute[attribute - 1] = layer;
            }
            p.recorded = true;
        }
    }
    return p;
}

std::string PlanPathForMesh(const std::string& mesh_path) {
    return mesh_path + ".plan";
}

bool SameDirectory(const std::string& a, const std::string& b) {
    if (a == b) { return true; }
    if (a.empty() || b.empty()) { return false; }

    std::error_code ec_a, ec_b;
    const auto ra = std::filesystem::weakly_canonical(a, ec_a);
    const auto rb = std::filesystem::weakly_canonical(b, ec_b);
    if (ec_a || ec_b) { return false; }
    return ra == rb;
}

std::vector<std::string> MeshProvenanceMismatch(const MeshProvenance& built,
                                                const MeshProvenance& wanted) {
    std::vector<std::string> out;

    auto Say = [&out](const char* field, const std::string& has,
                      const std::string& asked) {
        std::ostringstream line;
        line << field << ": the mesh was built with " << has
             << ", this run asks for " << asked;
        out.push_back(line.str());
    };

    if (built.model != wanted.model) {
        // The bands were cut at this model's discontinuities. Evaluate a
        // different one at the quadrature points and the jumps land inside
        // elements, where a spectral element cannot represent them.
        Say("mesh.model", built.model, wanted.model);
    }
    if (built.ellipticity != wanted.ellipticity) {
        // The one that misplaces every station by up to 14 km.
        Say("mesh.ellipticity", built.ellipticity ? "true" : "false",
            wanted.ellipticity ? "true" : "false");
    }
    if (!SameDirectory(built.crust1, wanted.crust1)) {
        Say("material.crust1.directory",
            built.crust1.empty() ? std::string("none") : built.crust1,
            wanted.crust1.empty() ? std::string("none") : wanted.crust1);
    }
    return out;
}

std::string MeshOrderMismatch(const MeshProvenance& built,
                              const MeshProvenance& wanted) {
    // Not fatal -- the mesh is the same mesh -- but it was sized to resolve at
    // that order, so a run at another resolves something else.
    if (built.order == wanted.order) { return std::string(); }
    std::ostringstream line;
    line << "simulation.order: the mesh was built with " << built.order
         << ", this run asks for " << wanted.order;
    return line.str();
}

bool CarryMeshProvenance(const std::string& from_mesh,
                         const std::string& to_mesh,
                         const std::string& what_happened) {
    // With nothing to carry, a plan already beside the target is another
    // mesh's -- one written there earlier -- and the solver would read it as
    // this one's. It goes, unless the target is the source itself.
    const std::string from_plan = PlanPathForMesh(from_mesh);
    const std::string to_plan = PlanPathForMesh(to_mesh);
    auto nothing = [&] {
        if (from_mesh.empty() || !SameDirectory(from_plan, to_plan)) {
            std::remove(to_plan.c_str());
        }
        return false;
    };
    if (from_mesh.empty()) { return nothing(); }
    MeshProvenance p;
    try {
        p = ReadMeshProvenance(from_plan);
    } catch (const std::runtime_error&) {
        return nothing();  // no plan beside it, which is not this tool's business
    }
    if (!p.recorded) { return nothing(); }

    std::ofstream out(PlanPathForMesh(to_mesh).c_str());
    if (!out) {
        throw std::runtime_error("CarryMeshProvenance: cannot write " +
                                 PlanPathForMesh(to_mesh));
    }
    out << "# semsws mesh plan\n";
    out << "# Derived from " << from_mesh << "\n";
    out << "# " << what_happened << "\n";
    out << "# What that mesh was built to resolve is not repeated here: the\n";
    out << "# counts it describes are not this mesh's counts any more.\n";
    WriteMeshProvenance(out, p);
    return true;
}

}  // namespace SEM
