// SPDX-License-Identifier: GPL-3.0-or-later
#include "util/MeshPartWriter.hpp"

#include <algorithm>
#include <numeric>
#include <ostream>
#include <vector>
#include <sstream>
#include <string>

namespace SEM {

namespace {

/// Insert `text` immediately before the first occurrence of `marker`.
/// Returns false if the marker is not there, which means the format moved and
/// splicing blind would corrupt the file.
bool InsertBefore(std::string& body, const std::string& marker,
                  const std::string& text) {
    const std::size_t at = body.find(marker);
    if (at == std::string::npos) return false;
    body.insert(at, text);
    return true;
}

std::string SectionText(const mfem::AttributeSets& sets, const char* header) {
    std::ostringstream os;
    os << "\n" << header << "\n";
    // AttributeSets::Print writes the count, then each name and its attributes.
    const_cast<mfem::AttributeSets&>(sets).Print(os);
    return os.str();
}

/// Renumber the communication groups of a parallel mesh file so that every
/// rank lists them in the same order: the local group first, then the others
/// sorted by their sets of ranks.
///
/// `ParMesh` keeps the groups in the order the file gives them, and
/// `MeshPartitioner` gives them in whatever order it met them, which differs
/// from part to part. The ParMesh itself does not care -- groups are matched
/// between ranks by their members -- but MFEM's ParSubMesh walks the parent's
/// groups in local order to list the shared entities of its own groups, so two
/// ranks list one submesh group's vertices and edges in different orders and
/// pair the wrong DOFs (mfem/mfem#5639). The coupled fluid-solid solver is
/// built on ParSubMesh. Ordering the groups in every file a partition is
/// written to removes the trigger for any MFEM, whichever way the partition
/// reaches the solver.
///
/// Only the numbering of the groups changes. The entities inside each group
/// keep their order, which is already the same on every rank of the group.
///
/// It works on the text, after `mfem_serial_mesh_end`, because two writers
/// produce it -- `MeshPart::Print` for a partition of a serial mesh and
/// `ParMesh::ParPrint` for a mesh that is already parallel -- and both write
/// that section the same way. One reordering then serves both.
///
/// A workaround, not a fix: once MFEM orders ParSubMesh's shared entities
/// consistently itself (mfem/mfem#5639, open as of 2026-11), this function is
/// unnecessary and can go, along with the note in MeshPartWriter.hpp. Keep
/// VerifySharedDofConsistency in CoupledSimulationFacade either way -- it is
/// what says whether the MFEM in use has the fix.
void SortGroupsConsistently(std::string& body) {
    auto fail = [](const char* what) {
        MFEM_ABORT("SortGroupsConsistently: " << what << " not where "
                   "ParMesh::ParPrint and MeshPart::Print put it. The format "
                   "has changed; reordering anyway would write a file that "
                   "reads as something else.");
    };
    const std::string kGroups = "\ncommunication_groups\nnumber_of_groups ";
    const std::size_t g0 = body.find(kGroups);
    if (g0 == std::string::npos) { fail("communication_groups"); }
    const std::size_t count_at = g0 + kGroups.size();
    const int ngroups = std::stoi(body.substr(count_at, 16));
    if (ngroups <= 2) { return; }  // nothing to reorder

    // The member lines, one per group, after the comment line.
    const std::string kComment = "# number of entities in each group, "
                                 "followed by ranks in group\n";
    const std::size_t c0 = body.find(kComment, count_at);
    if (c0 == std::string::npos) { fail("the group comment"); }
    std::size_t at = c0 + kComment.size();
    std::vector<std::string> member_line(ngroups);
    std::vector<std::vector<int>> members(ngroups);
    for (int g = 0; g < ngroups; g++) {
        const std::size_t eol = body.find('\n', at);
        if (eol == std::string::npos) { fail("a group line"); }
        member_line[g] = body.substr(at, eol + 1 - at);
        std::istringstream in(member_line[g]);
        int n = 0;
        in >> n;
        members[g].resize(n);
        for (int k = 0; k < n; k++) { in >> members[g][k]; }
        std::sort(members[g].begin(), members[g].end());
        at = eol + 1;
    }
    const std::size_t lines_end = at;

    // Each group's shared entities, from its "# group g" header to the next.
    const std::string kZero = "\n# group 0 has no shared entities\n";
    const std::size_t z0 = body.find(kZero, lines_end);
    if (z0 == std::string::npos) { fail("group 0"); }
    const std::size_t blocks_begin = z0 + kZero.size();
    const std::size_t blocks_end = body.find("\nmfem_mesh_end", blocks_begin);
    if (blocks_end == std::string::npos) { fail("mfem_mesh_end"); }
    std::vector<std::string> block(ngroups);   // the text after its header
    std::size_t pos = blocks_begin;
    for (int g = 1; g < ngroups; g++) {
        const std::string header = "\n# group " + std::to_string(g) + "\n";
        if (body.compare(pos, header.size(), header) != 0) {
            fail("a group header");
        }
        const std::size_t from = pos + header.size();
        const std::size_t next =
            g + 1 < ngroups
                ? body.find("\n# group " + std::to_string(g + 1) + "\n", from)
                : blocks_end;
        if (next == std::string::npos) { fail("a group header"); }
        block[g] = body.substr(from, next - from);
        pos = next;
    }

    std::vector<int> order(ngroups - 1);
    std::iota(order.begin(), order.end(), 1);
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return members[a] < members[b]; });
    order.insert(order.begin(), 0);  // the local group stays group 0

    std::string lines;
    for (int g = 0; g < ngroups; g++) { lines += member_line[order[g]]; }
    std::string blocks;
    for (int g = 1; g < ngroups; g++) {
        blocks += "\n# group " + std::to_string(g) + "\n" + block[order[g]];
    }
    body = body.substr(0, c0 + kComment.size()) + lines +
           body.substr(lines_end, blocks_begin - lines_end) + blocks +
           body.substr(blocks_end);
}

}  // namespace

void PrintMeshPartWithSets(const mfem::Mesh& parent,
                           const mfem::MeshPart& part, std::ostream& os) {
    std::ostringstream buf;
    buf.precision(kMeshDigits);
    part.Print(buf);
    std::string body = buf.str();
    SortGroupsConsistently(body);

    const bool have_sets = parent.attribute_sets.SetsExist() ||
                           parent.bdr_attribute_sets.SetsExist();
    if (!have_sets) {
        os << body;              // MeshPart::Print's format, groups sorted
        return;
    }

    // The reader takes the sets directly after the section they belong to:
    // `attribute_sets` after `elements`, `bdr_attribute_sets` after `boundary`.
    // So each goes in immediately before the *next* section header.
    bool ok = true;
    if (parent.bdr_attribute_sets.SetsExist()) {
        ok = ok && InsertBefore(body, "\nvertices\n",
                                SectionText(parent.bdr_attribute_sets,
                                            "bdr_attribute_sets"));
    }
    if (parent.attribute_sets.SetsExist()) {
        ok = ok && InsertBefore(body, "\nboundary\n",
                                SectionText(parent.attribute_sets,
                                            "attribute_sets"));
    }

    // The header has to rise with the content: a v1.2 file holding v1.3
    // sections is read as v1.2, and the reader stops at the first unexpected
    // word rather than silently ignoring it.
    const std::string v12 = "MFEM mesh v1.2";
    const std::size_t h = body.find(v12);
    ok = ok && h != std::string::npos;
    if (ok) body.replace(h, v12.size(), "MFEM mesh v1.3");

    MFEM_VERIFY(ok,
                "PrintMeshPartWithSets could not find where to put the named "
                "attribute sets in MeshPart::Print's output. The format has "
                "changed; splicing anyway would write a file that reads as "
                "something else.");
    os << body;
}

void WriteParMeshAsOne(const mfem::ParMesh& pmesh, const std::string& path) {
    const mfem::Mesh serial = pmesh.GetSerialMesh(0);
    if (pmesh.GetMyRank() == 0) { WriteMesh(serial, path); }
}

void PrintParMeshWithSets(const mfem::ParMesh& pmesh, std::ostream& os) {
    // ParPrint writes the named sets itself (v1.3 when there are any); what
    // it does not do is order the groups.
    std::ostringstream buf;
    buf.precision(kMeshDigits);
    pmesh.ParPrint(buf);
    std::string body = buf.str();
    SortGroupsConsistently(body);
    os << body;
}

}  // namespace SEM
