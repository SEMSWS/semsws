// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file tag_interface.cpp
 * @brief Mark the seam between two groups of element attributes as a named boundary.
 *
 * The meshers do this for the meshes they build (mesher/common/
 * InterfaceMarking.hpp, which this uses too): every band interface gets a boundary element and
 * a name, so a config can name it, a station can be placed on it, and a coupled
 * run finds one attribute on both sides of the cut instead of two invented ones.
 *
 * A mesh from elsewhere often cannot say any of that. MFEM's GMSH reader turns
 * $PhysicalNames into named attribute sets, so a seam its generator tagged and
 * named arrives named; but a mesh whose generator gave the seam no boundary
 * element of its own has nothing to name. So such a mesh is converted here,
 * once, offline: read it, find the faces with one group's attribute on one
 * side and the other group's on the other, give each a boundary element, name
 * them, and write MFEM v1.3, the format that keeps the names.
 *
 * The geometry is untouched -- no vertex moves and no element is added or
 * split -- which is what lets a mesh that was built to match another code's run
 * keep matching it.
 *
 * Usage:
 *   tag_interface --between 1:2 probe.msh probe.mesh
 *   tag_interface --between 1,3:2,4 --name fluid_solid in.msh out.mesh
 */

#include "ToolArgs.hpp"
#include "ToolMain.hpp"
#include "geo/MeshProvenance.hpp"
#include "mesher/common/InterfaceMarking.hpp"
#include "util/MeshPartWriter.hpp"

#include <mfem.hpp>

#include <fstream>
#include <iostream>
#include <set>
#include <string>
#include <vector>

using namespace mfem;

namespace {

const char* const kUsage =
    "Usage: tag_interface [options] <mesh_in> <mesh_out>\n"
    "\n"
    "Marks the faces between two groups of element attributes as\n"
    "boundary elements and names them, writing MFEM mesh v1.3.\n"
    "\n"
    "Required:\n"
    "  --between <attrs>:<attrs>  Element attributes on either side,\n"
    "                             e.g. 1:2 or 1,3:2,4\n"
    "\n"
    "Optional:\n"
    "  --name <name>              Boundary set name (default: fluid_solid)\n"
    "  --attribute <n>            Boundary attribute to use\n"
    "                             (default: one past the largest in use)\n"
    "  -h, --help                 Show this help\n"
    "\n"
    "Examples:\n"
    "  # A GMSH mesh whose fluid is attribute 1 and solid attribute 2\n"
    "  tag_interface --between 1:2 probe.msh probe.mesh\n"
    "\n"
    "  # Name something other than the fluid-solid interface\n"
    "  tag_interface --between 2:3 --name moho crust.msh crust.mesh\n";

/// "1,3" -> {1, 3}. Returns false on anything that is not a comma-separated
/// list of positive integers, because a silently-empty group would mark
/// nothing and report success.
bool ParseAttributes(const std::string& text, std::set<int>& out) {
    if (text.empty()) { return false; }
    size_t pos = 0;
    while (pos <= text.size()) {
        const size_t comma = text.find(',', pos);
        const std::string item = text.substr(
            pos, comma == std::string::npos ? std::string::npos : comma - pos);
        if (item.empty()) { return false; }
        int value = 0;
        if (!SEM::ToolArgs::ToInt(item, value) || value <= 0) { return false; }
        out.insert(value);
        if (comma == std::string::npos) { break; }
        pos = comma + 1;
    }
    return !out.empty();
}

/// "1,3:2,4" -> ({1,3}, {2,4}).
bool ParseBetween(const std::string& text, std::set<int>& left,
                  std::set<int>& right) {
    const size_t colon = text.find(':');
    if (colon == std::string::npos) { return false; }
    if (!ParseAttributes(text.substr(0, colon), left)) { return false; }
    if (!ParseAttributes(text.substr(colon + 1), right)) { return false; }
    for (int a : left) {
        if (right.count(a)) { return false; }   // a group cannot border itself
    }
    return true;
}

std::string Join(const std::set<int>& attrs) {
    std::string s;
    for (int a : attrs) {
        if (!s.empty()) { s += ","; }
        s += std::to_string(a);
    }
    return s;
}

/// Write the tagged mesh, every digit of its coordinates, with the record of
/// how it was built: a name on a boundary is not a different mesh.
void WriteTagged(const Mesh& mesh, const std::string& in_path,
                 const std::string& out_path, const std::string& name) {
    SEM::WriteMesh(mesh, out_path);
    if (SEM::CarryMeshProvenance(in_path, out_path,
                                 "Boundary '" + name + "' named by tag_interface")) {
        std::cout << "Carried the build record to: "
                  << SEM::PlanPathForMesh(out_path) << "\n";
    }
}

}  // namespace

static int Main(int argc, char* argv[]) {
    std::string between_text;
    std::string name = "fluid_solid";
    int attribute = 0;
    std::vector<std::string> positional;

    SEM::ToolArgs args("tag_interface", argc, argv);
    args.Usage(kUsage);
    args.Add({"--between"}, between_text);
    args.Add({"--name"}, name);
    args.Add({"--attribute"}, attribute);
    args.Positional(positional);
    if (!args.Parse()) { return args.ExitCode(); }

    if (positional.size() != 2 || between_text.empty()) {
        return args.Fail("--between and both mesh paths are required");
    }

    std::set<int> left, right;
    if (!ParseBetween(between_text, left, right)) {
        return args.Fail("--between wants two disjoint groups of positive "
                         "attributes separated by a colon, as in 1:2 or 1,3:2,4; "
                         "got '" + between_text + "'");
    }
    // Boundary attributes start at 1; 0 is what the face search answers for
    // a face that is not on the seam, so it would mark nothing.
    if (args.Given("--attribute") && attribute < 1) {
        return args.Fail("--attribute must be 1 or more (got " +
                         std::to_string(attribute) + ")");
    }

    const std::string& in_path = positional[0];
    const std::string& out_path = positional[1];

    std::ifstream probe(in_path);
    if (!probe.good()) {
        std::cerr << "Error: cannot read mesh: " << in_path << "\n";
        return 1;
    }
    probe.close();

    Mesh mesh(in_path.c_str(), 1, 1);

    // A mesh that already names the boundary is the answer, not an error: this
    // runs unconditionally ahead of meshes that may or may not carry the name,
    // and adding a second attribute for the same surface is the state naming it
    // ends. GMSH physical names reach MFEM's attribute sets, so a mesh whose
    // generator tags the seam arrives here already done.
    if (mesh.bdr_attribute_sets.AttributeSetExists(name)) {
        const Array<int>& have = mesh.bdr_attribute_sets.GetAttributeSet(name);
        WriteTagged(mesh, in_path, out_path, name);
        std::cout << in_path << " already names '" << name << "' (attribute "
                  << (have.Size() == 1 ? std::to_string(have[0])
                                       : std::to_string(have.Size()) + " attrs")
                  << "); wrote " << out_path << " unchanged.\n";
        return 0;
    }

    if (!args.Given("--attribute")) {
        attribute = 0;
        for (int b = 0; b < mesh.GetNBE(); b++) {
            attribute = std::max(attribute, mesh.GetBdrAttribute(b));
        }
        attribute++;
    } else {
        for (int b = 0; b < mesh.GetNBE(); b++) {
            if (mesh.GetBdrAttribute(b) == attribute) {
                std::cerr << "Error: attribute " << attribute
                          << " is already in use by another boundary.\n";
                return 1;
            }
        }
    }

    // The seam, by the attributes on either side -- the meshers' own loop
    // (mesher/common/InterfaceMarking.hpp), asked for one attribute over the
    // whole seam. A face that already carries a boundary element is not given
    // a second one; the interface would then be two boundaries at the same
    // place, with whichever attribute a lookup happened to reach.
    int skipped_bounded = 0;
    const int marked = mesher::common::MarkFacesBetween(
        mesh,
        [&](int a1, int a2) {
            const bool on_seam = (left.count(a1) && right.count(a2)) ||
                                 (right.count(a1) && left.count(a2));
            return on_seam ? attribute : 0;
        },
        &skipped_bounded);

    if (skipped_bounded > 0) {
        std::cerr << "Error: " << skipped_bounded << " of the faces between "
                  << Join(left) << " and " << Join(right)
                  << " already carry a boundary element. Name that boundary "
                     "instead of adding a second one at the same place.\n";
        return 1;
    }
    if (marked == 0) {
        std::cerr << "Error: no face has an attribute from " << Join(left)
                  << " on one side and one from " << Join(right)
                  << " on the other. The two groups do not meet in this "
                     "mesh.\n";
        return 1;
    }

    mesh.bdr_attribute_sets.SetAttributeSet(name, Array<int>({attribute}));

    WriteTagged(mesh, in_path, out_path, name);

    std::cout << "Marked " << marked << " faces between " << Join(left)
              << " and " << Join(right) << " as boundary attribute "
              << attribute << ", named '" << name << "'.\n"
              << "Wrote " << out_path << " (MFEM mesh v1.3).\n";
    return 0;
}

int main(int argc, char* argv[]) {
    return SEM::RunToolMain(argc, argv, Main);
}
