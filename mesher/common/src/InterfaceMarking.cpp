// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file InterfaceMarking.cpp
 * @brief Marking and naming interfaces -- see the header for why.
 */

#include "mesher/common/InterfaceMarking.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <utility>

namespace mesher::common {

namespace {

mfem::Array<int> AsArray(const std::set<int>& values) {
    mfem::Array<int> out(static_cast<int>(values.size()));
    int i = 0;
    for (int v : values) { out[i++] = v; }
    return out;
}

}  // namespace

int MarkFacesBetween(mfem::Mesh& mesh,
                     const std::function<int(int, int)>& attribute_for,
                     int* already_bounded) {
    std::set<int> bounded;
    for (int b = 0; b < mesh.GetNBE(); b++) {
        bounded.insert(mesh.GetBdrElementFaceIndex(b));
    }

    int marked = 0;
    int skipped = 0;
    for (int f = 0; f < mesh.GetNumFaces(); f++) {
        int e1 = -1, e2 = -1;
        mesh.GetFaceElements(f, &e1, &e2);
        if (e1 < 0 || e2 < 0) { continue; }             // an outside face
        const int a1 = mesh.GetAttribute(e1);
        const int a2 = mesh.GetAttribute(e2);
        if (a1 == a2) { continue; }                     // inside one layer

        const int attr = attribute_for(std::min(a1, a2), std::max(a1, a2));
        if (attr == 0) { continue; }
        if (bounded.count(f)) { skipped++; continue; }

        mfem::Array<int> v;
        mesh.GetFaceVertices(f, v);
        mfem::Element* be = mesh.NewElement(mesh.GetFaceGeometry(f));
        be->SetVertices(v.GetData());
        be->SetAttribute(attr);
        mesh.AddBdrElement(be);
        marked++;
    }
    if (already_bounded != nullptr) { *already_bounded = skipped; }
    if (marked == 0) { return 0; }

    mesh.FinalizeTopology();
    mesh.Finalize(/*refine=*/false, /*fix_orientation=*/true);
    mesh.SetAttributes();
    return marked;
}

int MarkLayerInterfaces(mfem::Mesh& mesh,
                        const std::vector<InterfaceLayer>& top_down) {
    int next = 0;
    for (int b = 0; b < mesh.GetNBE(); b++) {
        next = std::max(next, mesh.GetBdrAttribute(b));
    }

    std::map<std::pair<int, int>, int> attribute_of;
    std::vector<std::pair<int, int>> in_order;
    const int marked = MarkFacesBetween(mesh, [&](int a, int b) {
        const std::pair<int, int> pair(a, b);
        auto it = attribute_of.find(pair);
        if (it == attribute_of.end()) {
            it = attribute_of.emplace(pair, ++next).first;
            in_order.push_back(pair);
        }
        return it->second;
    });
    if (marked == 0) { return 0; }

    // Which layer an attribute is, for the fluid test: the last that carries it.
    std::map<int, const InterfaceLayer*> layer_of;
    for (const InterfaceLayer& l : top_down) { layer_of[l.attribute] = &l; }

    std::set<int> fluid_solid;
    std::map<std::string, std::set<int>> named;   // name -> its attributes
    for (const std::pair<int, int>& pair : in_order) {
        const int attr = attribute_of[pair];
        // The layer immediately above: the first that carries either side.
        // Its name or none -- not the next named layer down, which is
        // another surface, the base of that layer. A layer can sit on more
        // than one attribute (a coast: the seafloor and the step up to the
        // land), and each is its base, so the name gathers them.
        for (const InterfaceLayer& l : top_down) {
            if (l.attribute != pair.first && l.attribute != pair.second) {
                continue;
            }
            if (!l.name.empty()) { named["base of " + l.name].insert(attr); }
            break;
        }

        // The boundary between what has shear strength and what does not.
        const auto a = layer_of.find(pair.first);
        const auto b = layer_of.find(pair.second);
        if (a != layer_of.end() && b != layer_of.end() &&
            a->second->is_fluid != b->second->is_fluid) {
            fluid_solid.insert(attr);
        }
    }
    for (const auto& [name, attrs] : named) {
        mesh.bdr_attribute_sets.SetAttributeSet(name, AsArray(attrs));
    }
    if (!fluid_solid.empty()) {
        mesh.bdr_attribute_sets.SetAttributeSet("fluid_solid",
                                                AsArray(fluid_solid));
    }
    return marked;
}

}  // namespace mesher::common
