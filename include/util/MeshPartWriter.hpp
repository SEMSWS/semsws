// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file MeshPartWriter.hpp
 * @brief Write a mesh partition without losing its named attribute sets
 *
 * `MeshPart::Print` writes "MFEM mesh v1.2", a format with no slot for named
 * attribute sets, so a partitioned mesh arrives with none of the names its
 * author gave it -- "fluid", "solid", "free_surface", "absorbing". The *reader*
 * has understood v1.3 all along, so a partition file can hold them; only the
 * writer is behind.
 *
 * This matters more than it looks, because there is no unpartitioned path. Even
 * a single-rank `mesh.type: external` run goes through MeshPartitioner and
 * MeshPart::Print inside `LoadParMesh`, so without this the names never reach
 * the solver at all, at any rank count.
 *
 * Every set goes into every partition whole, and that is deliberate rather than
 * lazy. `ParMesh` makes the attribute list global, so a set restricted to the
 * attributes one partition happens to hold would make `GetAttributeSetMarker`
 * disagree between ranks -- and abort on exactly the ranks that were missing an
 * attribute, which is the worst possible way to find out.
 */

#ifndef SEM_UTIL_MESH_PART_WRITER_HPP
#define SEM_UTIL_MESH_PART_WRITER_HPP

#include <mfem.hpp>

#include <cstdio>
#include <fstream>
#include <iosfwd>
#include <limits>
#include <stdexcept>
#include <string>

namespace SEM {

/// Digits a mesh's text needs for every coordinate to be read back as the value
/// it was written from. MFEM prints at whatever the stream holds, whose default
/// is six, and MFEM's own `Save` asks for 16, which two neighbouring doubles
/// can share.
constexpr int kMeshDigits = std::numeric_limits<mfem::real_t>::max_digits10;

/// The stem a partitioned mesh's files are named after, `<dir>/mesh.mesh`;
/// the build record of the parts is the stem's plan (PlanPathForMesh).
inline std::string MeshPartStem(const std::string& dir) { return dir + "/mesh.mesh"; }

/// Part @a part of the partitioned mesh in @a dir, `<dir>/mesh.mesh.NNNNNN`:
/// what partition_mesh and refine_mesh write and `mesh.type: prepart_mfem`
/// reads.
inline std::string MeshPartPath(const std::string& dir, int part) {
    char digits[16];
    std::snprintf(digits, sizeof(digits), ".%06d", part);
    return MeshPartStem(dir) + digits;
}

/**
 * @brief Write @a mesh to @a path at kMeshDigits, or throw saying why not.
 *
 * `Mesh::Save` opens the file, prints into it and returns: a directory that
 * does not exist, a full disk or a file it may not write leave nothing, or
 * half a mesh, behind a tool that then reports success. Every mesh a tool
 * writes as one file goes through here.
 */
inline void WriteMesh(const mfem::Mesh& mesh, const std::string& path) {
    std::ofstream out(path);
    if (!out) { throw std::runtime_error("cannot open " + path + " to write a mesh"); }
    out.precision(kMeshDigits);
    mesh.Print(out);
    out.close();
    if (!out) { throw std::runtime_error("writing the mesh to " + path + " failed"); }
}

/**
 * @brief Write @a pmesh to @a path as the one serial mesh it partitions.
 *
 * `ParMesh::PrintAsOne` writes each rank's piece on its own: the vertices on
 * a partition seam once per rank, the seam itself as boundary elements, the
 * format v1.0, so the named attribute sets are gone. Read back, that is
 * another mesh. `GetSerialMesh` joins the pieces into the mesh they are --
 * one vertex per vertex, the boundary the mesh has, the attributes, the
 * nodes and the named sets -- and rank 0 writes it with WriteMesh.
 *
 * Collective. A failure to write throws on rank 0.
 */
void WriteParMeshAsOne(const mfem::ParMesh& pmesh, const std::string& path);

/**
 * @brief Print @a part, carrying the named attribute sets of @a parent.
 *
 * Prints what `MeshPart::Print` prints, then splices the two sections in where
 * the v1.3 reader looks for them: directly after `elements`, and directly after
 * `boundary`. With no sets to carry the output stays at v1.2.
 *
 * The part's communication groups are written renumbered into an order every
 * part agrees on (sorted by their member parts). MeshPartitioner numbers them
 * differently on different parts, and MFEM's ParSubMesh, which the coupled
 * solver is built on, pairs the wrong shared DOFs when it does
 * (mfem/mfem#5639). This is a workaround for that MFEM bug: when MFEM fixes
 * it, the renumbering is no longer needed and can be removed.
 */
void PrintMeshPartWithSets(const mfem::Mesh& parent,
                           const mfem::MeshPart& part, std::ostream& os);

/**
 * @brief Print this rank's part of @a pmesh, groups ordered as above.
 *
 * For a mesh that is parallel already -- refine_mesh refines one and writes it
 * back as partitions -- where there is no serial parent to partition. It is
 * `ParMesh::ParPrint`, which carries the named sets on its own, with the same
 * renumbering of the communication groups PrintMeshPartWithSets applies, so a
 * partition written this way is as safe for ParSubMesh as one written from a
 * serial mesh, whatever order the groups had when the mesh was read.
 */
void PrintParMeshWithSets(const mfem::ParMesh& pmesh, std::ostream& os);

}  // namespace SEM

#endif  // SEM_UTIL_MESH_PART_WRITER_HPP
