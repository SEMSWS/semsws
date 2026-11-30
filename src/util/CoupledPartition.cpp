// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CoupledPartition.cpp
 * @brief The fluid-solid mesh partition; see CoupledPartition.hpp
 */

#include "util/CoupledPartition.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <tuple>
#include <utility>

// METIS's own header, which says how wide its integers are: the one MFEM was
// built with, on the include path MFEM exports. METIS 4 has another interface
// and no header MFEM needs, so it is not supported here.
#if defined(MFEM_USE_METIS) && defined(MFEM_USE_METIS_5) && defined(__has_include)
#  if __has_include(<metis.h>)
#    include <metis.h>
#    if defined(METIS_VER_MAJOR) && METIS_VER_MAJOR == 5
#      define SEM_HAVE_METIS_5 1
#    endif
#  endif
#endif

namespace SEM {

namespace {

/// What a part may exceed a phase's average by.
constexpr double kImbalance = 1.05;

/// A group may hold this share of a part's average of a phase.
constexpr int kGroupShare = 8;

/// What a cut through a loose interface face costs, in other faces.
constexpr int kLooseFaceWeight = 10;

using Face = std::pair<int, int>;

/// The two elements of every interior face.
std::vector<Face> InteriorFaces(const mfem::Mesh& mesh) {
    std::vector<Face> faces;
    for (int f = 0; f < mesh.GetNumFaces(); f++) {
        int e1 = -1, e2 = -1;
        mesh.GetFaceElements(f, &e1, &e2);
        if (e1 >= 0 && e2 >= 0) { faces.emplace_back(e1, e2); }
    }
    return faces;
}

std::vector<char> FluidElements(const mfem::Mesh& mesh, const std::set<int>& attributes) {
    std::vector<char> fluid(mesh.GetNE());
    for (int e = 0; e < mesh.GetNE(); e++) {
        fluid[e] = attributes.count(mesh.GetAttribute(e)) > 0;
    }
    return fluid;
}

PartitionStats Measure(const std::vector<Face>& faces, const std::vector<char>& fluid,
                       const int* part, int nparts) {
    PartitionStats s;
    s.parts = nparts;
    std::vector<int> f(nparts, 0), o(nparts, 0);
    for (size_t e = 0; e < fluid.size(); e++) { (fluid[e] ? f : o)[part[e]]++; }
    for (int p = 0; p < nparts; p++) {
        s.fluid += f[p];
        s.solid += o[p];
        s.max_fluid = std::max(s.max_fluid, f[p]);
        s.max_solid = std::max(s.max_solid, o[p]);
        s.no_fluid += f[p] == 0;
        s.no_solid += o[p] == 0;
        s.empty += f[p] + o[p] == 0;
    }
    for (const Face& face : faces) {
        const bool cut = part[face.first] != part[face.second];
        const bool interface = fluid[face.first] != fluid[face.second];
        s.edge_cut += cut;
        s.interface_faces += interface;
        s.split_faces += cut && interface;
    }
    return s;
}

/// Elements that stay together: a union-find whose groups know how many of
/// each phase they hold.
class Groups {
public:
    explicit Groups(const std::vector<char>& fluid) : parent_(fluid.size()), size_(fluid.size()) {
        std::iota(parent_.begin(), parent_.end(), 0);
        for (size_t e = 0; e < fluid.size(); e++) { size_[e] = {fluid[e] ? 1 : 0, fluid[e] ? 0 : 1}; }
    }
    int Of(int e) {
        while (parent_[e] != e) { e = parent_[e] = parent_[parent_[e]]; }
        return e;
    }
    /// Join the two groups unless the result has more than @a cap of a phase.
    bool Join(int a, int b, const std::array<int, 2>& cap) {
        a = Of(a);
        b = Of(b);
        if (a == b) { return true; }
        const std::array<int, 2> sum = {size_[a][0] + size_[b][0], size_[a][1] + size_[b][1]};
        if (sum[0] > cap[0] || sum[1] > cap[1]) { return false; }
        if (sum[0] + sum[1] - size_[a][0] - size_[a][1] > size_[a][0] + size_[a][1]) {
            std::swap(a, b);
        }
        parent_[b] = a;
        size_[a] = sum;
        return true;
    }
    const std::array<int, 2>& Size(int group) const { return size_[group]; }

private:
    std::vector<int> parent_;
    std::vector<std::array<int, 2>> size_;
};

/// The groups as a graph: a vertex a group, its neighbours with the number of
/// faces between them, and its elements of each phase.
struct Graph {
    std::vector<int> vertex_of;                  ///< of each element
    std::vector<std::array<int, 2>> weight;      ///< fluid, solid
    std::vector<std::vector<std::pair<int, int>>> edges;   ///< neighbour, weight

    int Size() const { return static_cast<int>(weight.size()); }
};

Graph GraphOf(Groups& groups, const std::vector<Face>& faces, const std::vector<char>& fluid) {
    const int ne = static_cast<int>(fluid.size());
    Graph g;
    g.vertex_of.assign(ne, -1);
    for (int e = 0; e < ne; e++) {
        const int root = groups.Of(e);
        if (g.vertex_of[root] < 0) {
            g.vertex_of[root] = g.Size();
            g.weight.push_back(groups.Size(root));
        }
        g.vertex_of[e] = g.vertex_of[root];
    }
    g.edges.resize(g.Size());
    for (const Face& face : faces) {
        const int a = g.vertex_of[face.first], b = g.vertex_of[face.second];
        if (a == b) { continue; }
        const int w = fluid[face.first] != fluid[face.second] ? kLooseFaceWeight : 1;
        g.edges[a].emplace_back(b, w);
        g.edges[b].emplace_back(a, w);
    }
    for (auto& list : g.edges) {
        std::sort(list.begin(), list.end());
        size_t n = 0;
        for (size_t i = 0; i < list.size(); i++) {
            if (n > 0 && list[n - 1].first == list[i].first) {
                list[n - 1].second += list[i].second;
            } else {
                list[n++] = list[i];
            }
        }
        list.resize(n);
    }
    return g;
}

#ifdef SEM_HAVE_METIS_5

/// METIS's partition of the graph, both phases balanced -- or their sum, where
/// a phase has not an element for every part. Empty when METIS fails.
std::vector<int> CallMetis(const Graph& g, int nparts, bool recursive) {
    idx_t n = g.Size(), ncon = 2, parts = nparts, cut = 0;
    std::vector<idx_t> xadj(1, 0), adjncy, adjwgt, vwgt, part(g.Size(), 0);
    idx_t total[2] = {0, 0};
    for (const auto& w : g.weight) {
        for (int k = 0; k < 2; k++) { total[k] += w[k]; }
    }
    if (std::min(total[0], total[1]) < nparts) {
        ncon = 1;
        total[0] += total[1];
    }
    for (int v = 0; v < g.Size(); v++) {
        for (const auto& [to, w] : g.edges[v]) {
            adjncy.push_back(to);
            adjwgt.push_back(w);
        }
        xadj.push_back(static_cast<idx_t>(adjncy.size()));
        if (ncon == 1) { vwgt.push_back(g.weight[v][0] + g.weight[v][1]); continue; }
        for (int k = 0; k < 2; k++) { vwgt.push_back(g.weight[v][k]); }
    }
    // A phase with few elements to a part cannot be balanced to 5%: allow it
    // the whole element its average is short of. Recursive bisection spends its
    // allowance at every level, so it gets the root of it.
    ::real_t ubvec[2];   // METIS's real, whatever MFEM's is
    for (int k = 0; k < ncon; k++) {
        const double average = double(total[k]) / nparts;
        const double ceiling = (total[k] + nparts - 1) / nparts;
        double allow = std::max(kImbalance, ceiling / average + 0.001);
        if (recursive) { allow = std::pow(allow, 1.0 / std::ceil(std::log2(double(nparts)))); }
        ubvec[k] = static_cast<::real_t>(allow);
    }
    idx_t options[METIS_NOPTIONS];
    METIS_SetDefaultOptions(options);
    options[METIS_OPTION_SEED] = 0;
    options[METIS_OPTION_NUMBERING] = 0;
    const auto call = recursive ? METIS_PartGraphRecursive : METIS_PartGraphKway;
    const int status = call(&n, &ncon, xadj.data(), adjncy.data(), vwgt.data(), nullptr,
                            adjwgt.data(), &parts, nullptr, ubvec, options, &cut, part.data());
    if (status != METIS_OK) { return {}; }
    return std::vector<int>(part.begin(), part.end());
}

#else

std::vector<int> CallMetis(const Graph&, int, bool) {
    throw std::invalid_argument(
        "mesh.partition_method: metis_coupled needs METIS 5, and this build has none to call"
        " (MFEM built without it, or metis.h not on its include path); use metis");
}

#endif

/// Give every part some of each phase, then every part something, from the
/// parts that have it to spare: the group next to the part if there is one,
/// from the part with the most. Returns how many groups moved.
int FillWhatIsMissing(const Graph& g, int nparts, std::vector<int>& part) {
    // Fluid, solid, and both.
    using Amounts = std::array<int, 3>;
    auto amounts = [&](int v) -> Amounts {
        return {g.weight[v][0], g.weight[v][1], g.weight[v][0] + g.weight[v][1]};
    };
    std::vector<Amounts> have(nparts, Amounts{0, 0, 0});
    Amounts total = {0, 0, 0};
    for (int v = 0; v < g.Size(); v++) {
        for (int k = 0; k < 3; k++) {
            have[part[v]][k] += amounts(v)[k];
            total[k] += amounts(v)[k];
        }
    }
    int moved = 0;
    for (int k = 0; k < 3; k++) {
        for (int p = 0; p < nparts; p++) {
            if (have[p][k] > 0) { continue; }
            int best = -1;
            std::pair<bool, int> best_score(false, 0);
            for (int v = 0; v < g.Size(); v++) {
                const Amounts w = amounts(v);
                const Amounts& giver = have[part[v]];
                // The part it leaves keeps some of all it takes along, but a
                // phase that cannot be everywhere, for a part with nothing.
                bool spare = w[k] > 0;
                for (int j = 0; j < 3; j++) {
                    const bool scarce = k == 2 && j < 2 && total[j] < nparts;
                    spare = spare && (w[j] == 0 || giver[j] > w[j] || scarce);
                }
                if (!spare) { continue; }
                bool touches = false;
                for (const auto& edge : g.edges[v]) { touches = touches || part[edge.first] == p; }
                const std::pair<bool, int> score(touches, giver[k]);
                if (best < 0 || score > best_score) {
                    best = v;
                    best_score = score;
                }
            }
            if (best < 0) { continue; }
            for (int j = 0; j < 3; j++) {
                have[part[best]][j] -= amounts(best)[j];
                have[p][j] += amounts(best)[j];
            }
            part[best] = p;
            moved++;
        }
    }
    return moved;
}

/// One attempt, the groups holding up to @a cap of each phase.
CoupledPartition Attempt(const std::vector<Face>& faces, const std::vector<char>& fluid,
                         const int phase[2], int nparts, const std::array<int, 2>& cap) {
    CoupledPartition out;
    Groups groups(fluid);
    for (const Face& face : faces) {
        if (fluid[face.first] != fluid[face.second]
            && !groups.Join(face.first, face.second, cap)) { out.loose_faces++; }
    }
    const Graph graph = GraphOf(groups, faces, fluid);
    for (const auto& w : graph.weight) {
        out.largest_group = std::max(out.largest_group, w[0] + w[1]);
    }
    if (graph.Size() < nparts) {
        out.reason = "fewer pieces (" + std::to_string(graph.Size()) + ") than parts ("
                   + std::to_string(nparts) + ")";
        return out;
    }

    // Recursive bisection usually cuts less than k-way with two weights, and
    // not always: take the better by the faces cut, loose ones at their price,
    // times how much longer the busiest part works.
    double best_score = 0.0;
    for (const bool recursive : {false, true}) {
        std::vector<int> vertex_part(graph.Size(), 0);
        if (nparts > 1) { vertex_part = CallMetis(graph, nparts, recursive); }
        if (vertex_part.empty()) { continue; }
        const int moved = FillWhatIsMissing(graph, nparts, vertex_part);
        std::vector<int> part(fluid.size());
        for (size_t e = 0; e < fluid.size(); e++) { part[e] = vertex_part[graph.vertex_of[e]]; }
        const PartitionStats stats = Measure(faces, fluid, part.data(), nparts);
        const double score = (stats.edge_cut + double(kLooseFaceWeight - 1) * stats.split_faces)
                           * std::max(stats.FluidImbalance(), stats.SolidImbalance());
        // A part without a phase counts before the score does.
        const int lacking = stats.no_fluid + stats.no_solid;
        const int best_lacking = out.stats.no_fluid + out.stats.no_solid;
        if (out.part.empty() || lacking < best_lacking
            || (lacking == best_lacking && score < best_score)) {
            out.part = std::move(part);
            out.stats = stats;
            out.repaired = moved;
            best_score = score;
        }
        if (nparts == 1) { break; }
    }

    // What was promised, measured on the partition itself.
    if (out.part.empty()) {
        out.reason = "METIS could not partition the graph";
    } else if (out.stats.split_faces > out.loose_faces) {
        out.reason = "an interface pair that was kept together came out split";
    } else if (out.stats.empty > 0) {
        out.reason = "a part came out without elements";
    } else if ((phase[0] >= nparts && out.stats.no_fluid > 0)
               || (phase[1] >= nparts && out.stats.no_solid > 0)) {
        out.reason = "a part came out without fluid or without solid although there are enough"
                     " elements of both";
    }
    if (!out.reason.empty()) { out.part.clear(); }
    return out;
}

}  // namespace

std::string PartitionStats::ToString() const {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(3)
        << parts << " parts, edge cut " << edge_cut << ", interface faces split " << split_faces
        << " of " << interface_faces << ", busiest part over average: fluid " << FluidImbalance()
        << ", solid " << SolidImbalance() << ", parts without fluid " << no_fluid
        << ", without solid " << no_solid << ", without elements " << empty;
    return oss.str();
}

PartitionStats MeasurePartition(const mfem::Mesh& mesh, const int* part, int nparts,
                                const std::set<int>& fluid_attributes) {
    return Measure(InteriorFaces(mesh), FluidElements(mesh, fluid_attributes), part, nparts);
}

CoupledPartition PartitionCoupled(const mfem::Mesh& mesh, int nparts,
                                  const std::set<int>& fluid_attributes) {
    CoupledPartition out;
    const int ne = mesh.GetNE();
    const std::vector<char> fluid = FluidElements(mesh, fluid_attributes);
    const int phase[2] = {static_cast<int>(std::count(fluid.begin(), fluid.end(), 1)),
                          static_cast<int>(std::count(fluid.begin(), fluid.end(), 0))};
    if (phase[0] == 0 || phase[1] == 0) {
        out.reason = std::string("the mesh has no ") + (phase[0] == 0 ? "fluid" : "solid")
                   + " elements";
        return out;
    }
    if (ne < nparts) {
        out.reason = "the mesh has fewer elements (" + std::to_string(ne) + ") than parts ("
                   + std::to_string(nparts) + ")";
        return out;
    }

    // Below two elements a part, a group of two could leave fewer groups than
    // parts; there only the pair itself is kept, one element of each phase.
    const std::vector<Face> faces = InteriorFaces(mesh);
    std::array<int, 2> cap;
    for (int k = 0; k < 2; k++) {
        cap[k] = phase[k] >= 2 * nparts ? std::max(2, phase[k] / nparts / kGroupShare) : 1;
    }
    out = Attempt(faces, fluid, phase, nparts, cap);
    // With nearly a part to every element there is no room for pairs either.
    if (out.part.empty()) { out = Attempt(faces, fluid, phase, nparts, {0, 0}); }
    return out;
}

std::string CoupledPartition::Warning() const {
    if (part.empty()) {
        return "partition_method metis_coupled was not used and metis was: " + reason;
    }
    std::string text;
    for (const auto& [lacking, elements, name] :
         {std::make_tuple(stats.no_fluid, stats.fluid, "fluid"),
          std::make_tuple(stats.no_solid, stats.solid, "solid")}) {
        if (lacking == 0) { continue; }
        text += (text.empty() ? "" : "; ") + std::to_string(lacking) + " of "
              + std::to_string(stats.parts) + " parts have no " + name + " elements: the mesh has "
              + std::to_string(elements);
    }
    if (stats.split_faces > 0) {
        text += (text.empty() ? "" : "; ") + std::to_string(stats.split_faces) + " of "
              + std::to_string(stats.interface_faces) + " interface faces stay split between two"
              " parts: the interface's steps chain more elements together than a part may keep";
    }
    return text.empty() ? text : "partition_method metis_coupled: " + text;
}

}  // namespace SEM
