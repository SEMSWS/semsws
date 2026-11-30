// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file FluidSolidInterface.cpp
 * @brief Fluid-solid interface gather/scatter implementation — see header for scope.
 */

#include "coupling/FluidSolidInterface.hpp"

#include <mfem.hpp>

#include <algorithm>
#include <limits>
#include <map>
#include <set>
#include <unordered_map>
#include <vector>

namespace SEM {

using namespace mfem;

// ---------------------------------------------------------------------------
// Interface attribute auto-detection (set-difference against parent bdr attrs)
// ---------------------------------------------------------------------------

template<int Dim>
std::set<int> FluidSolidInterface<Dim>::DetectInterfaceAttributes(
    const ParMesh&    parent,
    const ParSubMesh& fluid_sub,
    const ParSubMesh& solid_sub)
{
    // The mesh says which boundary it is. Nothing else does: an interface is
    // a face with a different element attribute on each side, and a face is
    // not a boundary until something says so. An unmarked interface is
    // refused rather than guessed.
    MFEM_VERIFY(parent.bdr_attribute_sets.AttributeSetExists("fluid_solid"),
                "the mesh does not name a fluid_solid boundary. An interface "
                "has to be a boundary element to be named, absorbed at, or "
                "stood on; the mesher marks it, and a mesh from elsewhere "
                "needs a physical surface on the seam between the two "
                "regions");

    // However many the mesh names. More than one is ordinary rather than
    // exotic: a box of water over crust over magma over rock has three, and an
    // Earth has the inner-core boundary and the core-mantle boundary. Taking
    // only the first would leave the others with no exchange across them, and
    // nothing would say so.
    const Array<int>& named =
        parent.bdr_attribute_sets.GetAttributeSet("fluid_solid");
    MFEM_VERIFY(named.Size() >= 1,
                "the mesh names fluid_solid but lists no attribute under it");

    // Both sides inherit them: a face that is already a boundary keeps its
    // number through the cut, which is measured in interior_boundary_test.
    auto carries = [&](const ParSubMesh& sm, int attr) {
        for (int i = 0; i < sm.bdr_attributes.Size(); ++i) {
            if (sm.bdr_attributes[i] == attr) { return true; }
        }
        return false;
    };
    std::set<int> out;
    for (int i = 0; i < named.Size(); ++i) {
        MFEM_VERIFY(carries(fluid_sub, named[i]) && carries(solid_sub, named[i]),
                    "the fluid_solid attribute " << named[i] << " is not on "
                    "both sides of the cut");
        out.insert(named[i]);
    }
    return out;
}

// ---------------------------------------------------------------------------
// Setup
// ---------------------------------------------------------------------------

namespace {

/// Parent-entity map for a ParSubMesh, dimension-aware.
///
/// In MFEM, a boundary element of an N-dim mesh is an (N-1)-dim entity:
///   Dim=2 → boundary = edge  (1D); parent map is parent_edge_ids_
///   Dim=3 → boundary = face  (2D); parent map is parent_face_ids_
///
/// `ParSubMesh::GetParentFaceIDMap()` is only populated when the parent
/// mesh is 3D (see mfem/mesh/submesh/psubmesh.cpp: the `if (Dim == 3)`
/// guard around BuildFaceMap). In 2D it is an empty array, so
/// `parent_face_ids[face_idx]` reads past the end and segfaults.
/// Using `GetParentEdgeIDMap()` for Dim=2 gives the correct lookup.
///
/// `Mesh::GetBdrElementFaceIndex(be)` itself is dimension-uniform —
/// `be_to_face` is documented as "faces = vertices (1D), edges (2D),
/// faces (3D)" — so the returned index is automatically an edge index
/// in 2D, a face index in 3D, and the matching parent-ID array is what
/// this helper supplies.
inline const mfem::Array<int>&
GetParentBdrEntityIDMap(const ParSubMesh& sm)
{
    return (sm.Dimension() == 2) ? sm.GetParentEdgeIDMap()
                                 : sm.GetParentFaceIDMap();
}

/// Collect (submesh bdr elem index -> submesh face index) for a given attr,
/// keyed by the parent face id those bdr elems correspond to. Used so we
/// can look up "the solid bdr face that shares parent face X" when walking
/// the fluid side.
std::map<int, int>
BuildParentFaceToBdrMap(const ParSubMesh& sm,
                        const std::set<int>& interface_attrs)
{
    std::map<int, int> map;
    const auto& parent_face_ids = GetParentBdrEntityIDMap(sm);
    for (int be = 0; be < sm.GetNBE(); ++be) {
        if (!interface_attrs.count(sm.GetBdrAttribute(be))) continue;
        const int face_idx   = sm.GetBdrElementFaceIndex(be);
        const int parent_fid = parent_face_ids[face_idx];
        map.emplace(parent_fid, face_idx);
    }
    return map;
}

}  // namespace

template<int Dim>
void FluidSolidInterface<Dim>::Setup(
    ParMesh&                parent,
    ParSubMesh&             fluid_sub,
    ParSubMesh&             solid_sub,
    const std::vector<int>& fluid_attrs,
    const std::vector<int>& solid_attrs,
    ParFiniteElementSpace&  fluid_fes,
    ParFiniteElementSpace&  solid_fes)
{
    parent_    = &parent;
    fluid_sub_ = &fluid_sub;
    solid_sub_ = &solid_sub;
    fluid_fes_ = &fluid_fes;
    solid_fes_ = &solid_fes;
    fluid_attrs_.clear();
    fluid_attrs_.insert(fluid_attrs.begin(), fluid_attrs.end());
    solid_attrs_.clear();
    solid_attrs_.insert(solid_attrs.begin(), solid_attrs.end());
    MFEM_VERIFY(!fluid_attrs_.empty() && !solid_attrs_.empty(),
                "fluid and solid domains must each claim at least one "
                "element attribute");

    MFEM_VERIFY(fluid_fes.GetVDim() == 1,
                "fluid FES must be scalar (vdim=1), got " << fluid_fes.GetVDim());
    MFEM_VERIFY(solid_fes.GetVDim() == Dim,
                "solid FES must be vector with vdim=" << Dim << ", got "
                << solid_fes.GetVDim());

    interface_attrs_ = DetectInterfaceAttributes(parent, fluid_sub, solid_sub);

    // Every fluid/solid seam has to be marked, not merely every mark be a
    // seam. `DetectInterfaceAttributes` checks that each named attribute is
    // carried through the cut by both submeshes -- that the marks which exist
    // are on both sides -- and never that they cover the seam. All three walks
    // below are gated on the boundary attribute being one of them, so a parent
    // face with a fluid element on one side and a solid element on the other
    // and no `fluid_solid` boundary element is dropped by every one of them,
    // in silence. The two sides then run uncoupled across it: a free surface
    // for the fluid, a traction-free face for the solid, and a run that
    // finishes and writes seismograms.
    //
    // The truth is already computed here -- the remote walk classifies a face
    // purely from the two element attributes -- so this asks the same question
    // of every face and refuses when the marks fall short of it.
    {
        std::set<int> marked;
        auto collect = [&](const ParSubMesh& sm) {
            const mfem::Array<int>& pf_ids = GetParentBdrEntityIDMap(sm);
            for (int be = 0; be < sm.GetNBE(); ++be) {
                if (!interface_attrs_.count(sm.GetBdrAttribute(be))) continue;
                marked.insert(pf_ids[sm.GetBdrElementFaceIndex(be)]);
            }
        };
        collect(fluid_sub);
        collect(solid_sub);

        int unmarked = 0;
        for (int pf = 0; pf < parent.GetNumFaces(); ++pf) {
            const auto info = parent.GetFaceInformation(pf);
            if (!info.IsInterior()) continue;
            if (info.element[0].location != Mesh::ElementLocation::Local) {
                continue;
            }
            const int a0 = parent.GetAttribute(info.element[0].index);

            int a1 = -1;
            bool remote = false;
            if (info.element[1].location == Mesh::ElementLocation::Local) {
                a1 = parent.GetAttribute(info.element[1].index);
            } else if (info.element[1].location ==
                       Mesh::ElementLocation::FaceNbr) {
                const int r = info.element[1].index;
                if (r < 0 || r >= parent.face_nbr_elements.Size()) continue;
                a1 = parent.face_nbr_elements[r]->GetAttribute();
                remote = true;
            } else {
                continue;
            }

            const bool zero_is_fluid = fluid_attrs_.count(a0) != 0;
            const bool zero_is_solid = solid_attrs_.count(a0) != 0;
            const bool one_is_fluid  = fluid_attrs_.count(a1) != 0;
            const bool one_is_solid  = solid_attrs_.count(a1) != 0;
            if (!((zero_is_fluid && one_is_solid) ||
                  (zero_is_solid && one_is_fluid))) {
                continue;
            }
            // A face that spans two ranks is seen from both, so count it on
            // the fluid side only and the total stays a face count.
            if (remote && !zero_is_fluid) continue;
            if (marked.count(pf)) continue;
            unmarked++;
        }

        int total = 0;
        MPI_Allreduce(&unmarked, &total, 1, MPI_INT, MPI_SUM,
                      parent.GetComm());
        MFEM_VERIFY(total == 0,
            "FluidSolidInterface::Setup: " << total << " face(s) lie between a "
            "fluid element and a solid element and carry no boundary element "
            "in boundary.coupling.interface_attributes. Those faces would be "
            "left uncoupled -- a free surface on one side and a traction-free "
            "face on the other -- and the run would finish without saying so. "
            "Mark the whole seam in the mesh, or move the attribute in "
            "question to the other domain.");
    }

    // Walk the fluid-side interface bdr faces and, for each,
    // look up the matching solid-side face via the parent face id.
    const auto solid_by_parent_face =
        BuildParentFaceToBdrMap(solid_sub, interface_attrs_);

    // Dimension-aware parent-entity map (see GetParentBdrEntityIDMap).
    const auto& fluid_pf = GetParentBdrEntityIDMap(fluid_sub);

    // A coordinate grid function on the fluid submesh, to read off the
    // physical xyz of each fluid DOF (the QuadPositions cache, which the
    // analytic-field tests compare bit for bit against fields projected the
    // same way). ProjectCoefficient once is cheaper than calling the element
    // transformation per DOF.
    ParFiniteElementSpace fluid_vec_fes(&fluid_sub, fluid_fes.FEColl(), Dim,
                                        mfem::Ordering::byNODES);
    ParGridFunction fluid_nodes(&fluid_vec_fes);
    VectorFunctionCoefficient id_coef(Dim, [](const Vector& x, Vector& v) {
        v = x;
    });
    fluid_nodes.ProjectCoefficient(id_coef);
    const int fluid_nscalar = fluid_fes.GetNDofs();

    // Submesh DOF -> parent scalar DOF, for the DOFs of the elements on
    // Gamma_fs only. The pairing of a fluid DOF with its solid DOF, and the
    // identity a remote face is ordered by, both go through the parent's
    // numbering -- the one numbering both sides and every rank share -- but
    // nothing off the interface is ever asked for. Element by element, as
    // SubMeshUtils::BuildVdofToVdofMap does for a whole submesh: a submesh
    // element's DOFs are its parent element's, in the same order. Scalar
    // DOFs on both sides (GetElementDofs is per node whatever the vdim), so
    // the solid's vector space needs no parent counterpart of its own.
    //
    // Reuse fluid_fes's FEColl for parent: fluid/solid/parent share the
    // same polynomial order on this H1 space, so the FECollection carries
    // only the order + continuity/space type and is interchangeable.
    ParFiniteElementSpace parent_scalar_fes(&parent, fluid_fes.FEColl(), 1,
                                            mfem::Ordering::byNODES);
    auto interface_to_parent = [&](const ParSubMesh& sm,
                                   const ParFiniteElementSpace& fes) {
        std::unordered_map<int, int> to_parent;
        const Array<int>& parent_elem = sm.GetParentElementIDMap();
        Array<int> sub_dofs, parent_dofs;
        for (int be = 0; be < sm.GetNBE(); ++be) {
            if (!interface_attrs_.count(sm.GetBdrAttribute(be))) continue;
            int e = -1, info = 0;
            sm.GetBdrElementAdjacentElement(be, e, info);
            fes.GetElementDofs(e, sub_dofs);
            parent_scalar_fes.GetElementDofs(parent_elem[e], parent_dofs);
            MFEM_VERIFY(sub_dofs.Size() == parent_dofs.Size(),
                        "submesh element " << e << " has " << sub_dofs.Size()
                        << " DOFs and its parent element " << parent_dofs.Size());
            for (int j = 0; j < sub_dofs.Size(); ++j) {
                to_parent[mfem::FiniteElementSpace::DecodeDof(sub_dofs[j])] =
                    mfem::FiniteElementSpace::DecodeDof(parent_dofs[j]);
            }
        }
        return to_parent;
    };
    const std::unordered_map<int, int> fluid_to_parent =
        interface_to_parent(fluid_sub, fluid_fes);
    const std::unordered_map<int, int> solid_to_parent =
        interface_to_parent(solid_sub, solid_fes);
    std::unordered_map<int, int> parent_to_solid;
    for (const auto& [sd, pd] : solid_to_parent) { parent_to_solid[pd] = sd; }

    // The GLOBAL scalar TDOF of a submesh DOF on the interface. The remote
    // path uses it to impose a GLOBALLY CANONICAL ordering of a face's
    // quadrature points (sort by global TDOF number) so the solid-owner's
    // send buffer and the fluid-owner's recv buffer lay quads out in the same
    // order -- independent of any per-rank submesh LEX ordering quirks or
    // per-rank parent-DOF renumbering. The parent's LDOF numbering is rank
    // local and not comparable across ranks; the global TDOF (the HYPRE row)
    // is, ghosts included.
    auto global_tdof = [&](const std::unordered_map<int, int>& to_parent,
                           int sub_dof) -> HYPRE_BigInt {
        const auto it = to_parent.find(sub_dof);
        MFEM_VERIFY(it != to_parent.end(), "interface DOF " << sub_dof
                    << " has no parent DOF: not on an interface element");
        return parent_scalar_fes.GetGlobalScalarTDofNumber(it->second);
    };

    // Temporary vectors — copy into the final flat storage at the end so the
    // cache layout stays packed.
    std::vector<real_t> tmp_normals, tmp_jacw, tmp_pos;
    std::vector<int>    tmp_fluid_dofs, tmp_solid_dofs;

    // Face-local GLL integration rule, tensor product of 1D GLL. Points
    // coincide geometrically with face H1 Lagrange DOFs — we do NOT rely
    // on their enumeration order matching; each DOF is paired with the
    // IR point at the same physical xyz below (nearest-neighbour lookup).
    //
    // NOTE: derive order from the FE collection, not `fes.GetOrder(0)`,
    // so that ranks with zero local fluid elements (the MPI-spanning
    // interface case handled via the remote-MPI path below) don't crash here.
    const auto* fec = dynamic_cast<const H1_FECollection*>(fluid_fes.FEColl());
    MFEM_VERIFY(fec, "fluid FES must use H1_FECollection");
    const int order = fec->GetOrder();
    IntegrationRules gll_rules(0, Quadrature1D::GaussLobatto);

    // Pre-compute the permutation from GLL-IR lex order to MFEM's face-
    // internal DOF ordering, once per Setup. H1_*Element::GetLexicographicOrdering()
    // is MFEM's official way to get this for any polynomial order + geometry.
    // For a 3D hex face the face FE is H1_QuadrilateralElement; for a 2D
    // segment face it's H1_SegmentElement. The returned `lex_perm` has the
    // property: lex_perm[lex_idx] = MFEM face-internal DOF index for the
    // lex_idx-th tensor-product GLL point. Combined with GetFaceDofs (which
    // returns DOFs in the same MFEM face-internal ordering), we can pair
    // IR point q directly with fluid face DOF f_dofs[lex_perm[q]] — no
    // physical-position nearest-neighbour search needed.
    std::vector<int> lex_perm;
    {
        const auto btype = fec->GetBasisType();
        if constexpr (Dim == 3) {
            H1_QuadrilateralElement face_fe(order, btype);
            const Array<int>& a = face_fe.GetLexicographicOrdering();
            lex_perm.assign(a.begin(), a.end());
        } else {
            H1_SegmentElement face_fe(order, btype);
            const Array<int>& a = face_fe.GetLexicographicOrdering();
            lex_perm.assign(a.begin(), a.end());
        }
    }

    for (int be = 0; be < fluid_sub.GetNBE(); ++be) {
        if (!interface_attrs_.count(fluid_sub.GetBdrAttribute(be))) continue;
        const int fluid_face_idx = fluid_sub.GetBdrElementFaceIndex(be);
        const int parent_face    = fluid_pf[fluid_face_idx];

        auto it = solid_by_parent_face.find(parent_face);
        if (it == solid_by_parent_face.end()) {
            // No matching solid face on this rank — the interface face
            // straddles an MPI partition boundary — handled by the remote
            // exchange path; no per-face action needed here.
            continue;
        }
        const int solid_face_idx = it->second;

        // Fluid side: scalar DOFs on the face (one DOF per GLL node).
        Array<int> f_dofs;
        fluid_fes.GetFaceDofs(fluid_face_idx, f_dofs);

        // Solid side: vdim=Dim DOFs on the face. GetFaceDofs returns the
        // scalar-space DOFs; we expand to vdofs per component below.
        Array<int> s_scalar_dofs;
        solid_fes.GetFaceDofs(solid_face_idx, s_scalar_dofs);
        MFEM_VERIFY(f_dofs.Size() == s_scalar_dofs.Size(),
                    "fluid/solid face DOF count mismatch at parent face "
                    << parent_face << " (fluid=" << f_dofs.Size()
                    << ", solid=" << s_scalar_dofs.Size() << "). Likely a "
                    "polynomial-order / face-orientation issue.");

        // Every geometric quantity at the interface is evaluated
        // **per quadrature point** — we never fall back to "assume the
        // face is planar, reuse face-centre values". For Cartesian meshes
        // the per-quad values collapse to one shared value anyway; for
        // curved or non-convex interfaces the per-quad evaluation is the
        // only correct choice, and future non-matching / mortar coupling
        // will need it too.
        auto* ftr = fluid_sub.GetFaceElementTransformations(fluid_face_idx);
        MFEM_VERIFY(ftr, "fluid submesh FaceElementTransformations null at "
                    << fluid_face_idx);

        // Fluid-interior element centroid — the only FIXED reference used
        // in the per-quad sign-flip test below. Computed once per face
        // because it's a property of the element, not of the quad.
        Vector fluid_centroid(Dim);
        {
            const int fluid_sub_elem = ftr->Elem1No;
            ElementTransformation* etr =
                fluid_sub.GetElementTransformation(fluid_sub_elem);
            IntegrationPoint ec;
            ec.Init(0);
            if (Dim == 2) { ec.x = 0.5; ec.y = 0.5; }
            else          { ec.x = 0.5; ec.y = 0.5; ec.z = 0.5; }
            etr->SetIntPoint(&ec);
            etr->Transform(ec, fluid_centroid);
        }

        // Evaluate the face GLL integration rule once: for each IR point
        // record physical xyz, the area-weight w·|J|, and a UNIT normal
        // oriented fluid→solid. Per-quad normals, so curved faces are right.
        const Geometry::Type fgeom = ftr->GetGeometryType();
        const IntegrationRule& ir  = gll_rules.Get(fgeom, 2 * order - 1);
        const int nq_ir = ir.GetNPoints();
        MFEM_VERIFY(nq_ir == f_dofs.Size(),
                    "face GLL IR has " << nq_ir << " points but face DOF "
                    "count = " << f_dofs.Size()
                    << " — polynomial order mismatch between H1 space and "
                    "chosen GLL rule.");
        std::vector<real_t> ir_x(nq_ir * Dim), ir_jw(nq_ir);
        std::vector<real_t> ir_n(nq_ir * Dim);
        for (int q = 0; q < nq_ir; ++q) {
            const IntegrationPoint& ip = ir.IntPoint(q);
            ftr->SetAllIntPoints(&ip);

            // Physical position + area weight.
            Vector pos(Dim);
            ftr->Transform(ip, pos);
            for (int d = 0; d < Dim; ++d) ir_x[q * Dim + d] = pos[d];
            ir_jw[q] = ip.weight * ftr->Weight();

            // Per-quad normal: CalcOrtho returns a vector with |n| = |J|
            // aligned with the face's reference-space "outward" orientation.
            // Normalise, then flip sign so that the normal points
            // fluid→solid using **this quad's** offset from the fluid
            // element centroid (no face-level orientation assumption).
            Vector n_q(Dim);
            CalcOrtho(ftr->Jacobian(), n_q);
            const real_t nrm = n_q.Norml2();
            MFEM_VERIFY(nrm > 0,
                        "zero-length face normal at interface quadrature");
            n_q /= nrm;
            real_t align = 0.0;
            for (int d = 0; d < Dim; ++d) {
                align += (pos[d] - fluid_centroid[d]) * n_q[d];
            }
            if (align < 0) n_q.Neg();
            for (int d = 0; d < Dim; ++d) ir_n[q * Dim + d] = n_q[d];
        }

        // Iterate in LEX (= GLL IR) order. For each IR point lex_idx:
        //   - f_dofs[ lex_perm[lex_idx] ]  → the global fluid scalar DOF
        //   - ir_jw[ lex_idx ]             → its Jacobian-weight (direct index)
        //
        // The fluid DOF and the solid node at the same place share a parent
        // scalar DOF; the solid's vector DOFs are that node's components.
        const real_t* fn = fluid_nodes.HostRead();
        for (int lex_idx = 0; lex_idx < nq_ir; ++lex_idx) {
            const int mfem_face_local = lex_perm[lex_idx];
            const int fluid_dof_idx   = f_dofs[mfem_face_local];
            tmp_fluid_dofs.push_back(fluid_dof_idx);

            const int parent_scalar_dof = fluid_to_parent.at(fluid_dof_idx);
            auto it = parent_to_solid.find(parent_scalar_dof);
            MFEM_VERIFY(it != parent_to_solid.end(),
                        "fluid DOF " << fluid_dof_idx << " (parent scalar "
                        << parent_scalar_dof << ") has no matching solid DOF. "
                        "Non-conforming meshes?");
            for (int d = 0; d < Dim; ++d) {
                tmp_solid_dofs.push_back(solid_fes.DofToVDof(it->second, d));
            }

            // Per-quad UNIT normal (fluid→solid), evaluated at THIS quad
            // via CalcOrtho + alignment check — no planar-face shortcut.
            for (int d = 0; d < Dim; ++d) {
                tmp_normals.push_back(ir_n[lex_idx * Dim + d]);
            }

            // Direct IR index — jws[lex_idx] is the weight at the IR point
            // that LEX-corresponds to this face DOF.
            tmp_jacw.push_back(ir_jw[lex_idx]);

            // Quad position: physical coord of this fluid DOF.
            for (int d = 0; d < Dim; ++d) {
                tmp_pos.push_back(fn[fluid_dof_idx + d * fluid_nscalar]);
            }
        }
    }

    num_local_quad_ = (int)tmp_fluid_dofs.size();

    // -----------------------------------------------------------------
    // Remote: build per-rank metadata for interface faces whose fluid
    // and solid elements live on DIFFERENT MPI ranks. We harvest peer
    // rank information from the PARENT mesh (only consistent view across
    // both domains), then re-walk each submesh's boundary to pull the
    // local-side DOF / normal / jacobianw data for remote faces. The
    // final result is two vectors of RemoteFaceRecord plus a per-peer
    // exchange schedule ready for non-blocking MPI.
    // -----------------------------------------------------------------
    parent.ExchangeFaceNbrData();  // idempotent if already called

    // Map parent face id -> peer rank for remote interface faces that
    // touch THIS rank (as either fluid or solid owner).
    std::map<int, int> peer_rank_by_parent_face;
    for (int pf = 0; pf < parent.GetNumFaces(); ++pf) {
        const auto info = parent.GetFaceInformation(pf);
        if (!info.IsInterior()) continue;
        if (info.element[0].location != Mesh::ElementLocation::Local) continue;
        if (info.element[1].location != Mesh::ElementLocation::FaceNbr) continue;

        const int local_elem_idx  = info.element[0].index;
        const int remote_elem_idx = info.element[1].index;
        const int local_attr  = parent.GetAttribute(local_elem_idx);
        MFEM_VERIFY(remote_elem_idx >= 0 &&
                    remote_elem_idx < parent.face_nbr_elements.Size(),
                    "face-nbr element index out of range");
        const int remote_attr =
            parent.face_nbr_elements[remote_elem_idx]->GetAttribute();
        if (local_attr == remote_attr) continue;
        // Two different attributes are not enough: the face between two solid
        // bands has them too, and is not an interface. Both sides have to fall
        // on opposite domains, which with multi-attribute domains is a
        // membership test rather than an equality.
        const bool local_is_fluid  = fluid_attrs_.count(local_attr)  != 0;
        const bool local_is_solid  = solid_attrs_.count(local_attr)  != 0;
        const bool remote_is_fluid = fluid_attrs_.count(remote_attr) != 0;
        const bool remote_is_solid = solid_attrs_.count(remote_attr) != 0;
        const bool is_interface = (local_is_fluid && remote_is_solid) ||
                                  (local_is_solid && remote_is_fluid);
        if (!is_interface) continue;

        int group = -1;
        for (int fn = 0; fn < parent.GetNFaceNeighbors(); ++fn) {
            if (remote_elem_idx >= parent.face_nbr_elements_offset[fn] &&
                remote_elem_idx <  parent.face_nbr_elements_offset[fn + 1]) {
                group = fn; break;
            }
        }
        MFEM_VERIFY(group >= 0, "could not resolve face-nbr group");
        peer_rank_by_parent_face[pf] = parent.GetFaceNbrRank(group);
    }

    // Helper: for a submesh boundary face we know is part of the interface,
    // compute the per-quadrature geometric data (normal, jacobianw) and
    // the face DOF list on that submesh side, paired by nearest-physical
    // position so the flat arrays are consistent across sides.
    //
    // Canonical quadrature ordering: the fluid-owner and the solid-owner of
    // a remote face each build its own FaceElementTransformations from its
    // own submesh view. Those two transformations can enumerate LEX points
    // in different orders (opposite orientations of the same parent face).
    // To guarantee send/recv pair up point-for-point, every side sorts the
    // face's quads by parent_scalar_dof (a globally unique integer key)
    // before emitting into the flat record arrays. Caller supplies the
    // submesh→parent-scalar map for the side it's walking.
    auto build_face_cache =
        [&](ParSubMesh& sm, int face_idx, const ParFiniteElementSpace& fes,
            bool flip_normal_for_fluid,
            const std::unordered_map<int, int>& to_parent,
            std::vector<int>& out_dofs_per_quad_scalar,
            std::vector<real_t>& out_normals,
            std::vector<real_t>& out_jw,
            std::vector<HYPRE_BigInt>* out_gtdofs /*nullable*/)
        -> void
    {
        auto* ftr = sm.GetFaceElementTransformations(face_idx);
        MFEM_VERIFY(ftr, "submesh face transformation null");

        // Submesh-interior element centroid — the only fixed reference
        // for the per-quad sign-flip test. Everything else is per-quad.
        Vector adj_centroid(Dim);
        {
            const int adj_elem = ftr->Elem1No;
            ElementTransformation* etr =
                sm.GetElementTransformation(adj_elem);
            IntegrationPoint ec;
            ec.Init(0);
            if (Dim == 2) { ec.x = 0.5; ec.y = 0.5; }
            else          { ec.x = 0.5; ec.y = 0.5; ec.z = 0.5; }
            etr->SetIntPoint(&ec);
            etr->Transform(ec, adj_centroid);
        }
        // When called on the SOLID submesh, `flip_normal_for_fluid`
        // inverts the outward-from-submesh direction so the stored
        // normal still points fluid→solid. Applied per quad below.
        const real_t orient_sign = flip_normal_for_fluid ? -1.0 : 1.0;

        // Face DOFs + IR data (same code path as local face handling).
        Array<int> face_dofs;
        fes.GetFaceDofs(face_idx, face_dofs);

        const Geometry::Type fgeom = ftr->GetGeometryType();
        const IntegrationRule& ir = gll_rules.Get(fgeom, 2 * order - 1);
        const int nq = ir.GetNPoints();
        MFEM_VERIFY(nq == face_dofs.Size(),
                    "face IR points (" << nq << ") != face DOFs ("
                    << face_dofs.Size() << ")");
        std::vector<real_t> ir_x(nq * Dim), ir_jw(nq);
        std::vector<real_t> ir_n(nq * Dim);   // per-quad unit normal (fluid→solid)
        for (int q = 0; q < nq; ++q) {
            const IntegrationPoint& ip = ir.IntPoint(q);
            ftr->SetAllIntPoints(&ip);

            Vector pos(Dim);
            ftr->Transform(ip, pos);
            for (int d = 0; d < Dim; ++d) ir_x[q * Dim + d] = pos[d];
            ir_jw[q] = ip.weight * ftr->Weight();

            Vector n_q(Dim);
            CalcOrtho(ftr->Jacobian(), n_q);
            const real_t nrm = n_q.Norml2();
            MFEM_VERIFY(nrm > 0,
                        "zero-length face normal at interface quadrature");
            n_q /= nrm;
            real_t align = 0.0;
            for (int d = 0; d < Dim; ++d) {
                align += (pos[d] - adj_centroid[d]) * n_q[d];
            }
            if (align < 0) n_q.Neg();
            // Reorient solid-side normals to the fluid→solid convention.
            n_q *= orient_sign;
            for (int d = 0; d < Dim; ++d) ir_n[q * Dim + d] = n_q[d];
        }

        out_dofs_per_quad_scalar.reserve(
            out_dofs_per_quad_scalar.size() + nq);
        out_normals.reserve(out_normals.size() + nq * Dim);
        out_jw.reserve(out_jw.size() + nq);

        // Enumerate quads in LEX order, attach each to its submesh scalar
        // DOF, parent scalar DOF, jw and unit normal. Sort by
        // parent_scalar_dof (global TDOF) so the fluid-owner and solid-
        // owner produce identical per-face ordering — the normals and
        // weights are carried along so the post-sort output still pairs
        // each quad with its own geometry (not a face-averaged one).
        struct QEntry {
            HYPRE_BigInt gtdof;        // global scalar TDOF, cross-rank unique
            int          submesh_dof;
            real_t       jw;
            real_t       n[Dim];       // per-quad unit normal (fluid→solid)
        };
        std::vector<QEntry> entries;
        entries.reserve(nq);
        for (int lex_idx = 0; lex_idx < nq; ++lex_idx) {
            const int mfem_face_local = lex_perm[lex_idx];
            const int dof_idx         = face_dofs[mfem_face_local];
            const HYPRE_BigInt gt     = global_tdof(to_parent, dof_idx);
            QEntry e;
            e.gtdof       = gt;
            e.submesh_dof = dof_idx;
            e.jw          = ir_jw[lex_idx];
            for (int d = 0; d < Dim; ++d) e.n[d] = ir_n[lex_idx * Dim + d];
            entries.push_back(e);
        }
        std::sort(entries.begin(), entries.end(),
                  [](const QEntry& a, const QEntry& b) {
                      return a.gtdof < b.gtdof;
                  });
        if (out_gtdofs) {
            // All of them, ascending -- the face's identity. The minimum alone
            // is shared by any two faces meeting at the node that carries it,
            // which on a seam is most adjacent pairs.
            out_gtdofs->clear();
            out_gtdofs->reserve(entries.size());
            for (const auto& e : entries) { out_gtdofs->push_back(e.gtdof); }
        }
        for (const auto& e : entries) {
            out_dofs_per_quad_scalar.push_back(e.submesh_dof);
            for (int d = 0; d < Dim; ++d) out_normals.push_back(e.n[d]);
            out_jw.push_back(e.jw);
        }
    };

    // The parent-DOF routing is exact by construction;
    // coupling_probe_interface checks face areas and the u·n / φ̈ integrals.

    num_remote_fluid_owned_quad_ = 0;
    num_remote_solid_owned_quad_ = 0;
    std::vector<RemoteFaceRecord> remote_fluid_owned;  // we own the fluid side
    std::vector<RemoteFaceRecord> remote_solid_owned;  // we own the solid side

    // PASS: re-walk fluid_sub bdrs to pick up the remote-fluid-owned faces
    // that were skipped in the local-face loop (no matching solid bdr on
    // this rank == MPI-spanning).
    for (int be = 0; be < fluid_sub.GetNBE(); ++be) {
        if (!interface_attrs_.count(fluid_sub.GetBdrAttribute(be))) continue;
        const int face_idx = fluid_sub.GetBdrElementFaceIndex(be);
        const int pf = fluid_pf[face_idx];
        if (solid_by_parent_face.count(pf)) continue;   // handled as local

        auto it = peer_rank_by_parent_face.find(pf);
        if (it == peer_rank_by_parent_face.end()) {
            // If we get here the parent mesh's topology disagrees with
            // ParSubMesh: ParSubMesh sees this edge/face as an interface
            // (fluid on one side, solid on other) but the parent's
            // GetFaceInformation claims it has no second element.
            //
            // Typically a Cubit mesh made with `subtract … keep_tool` and
            // no `merge vertex all; merge curve all` before the surface
            // merge: duplicate vertices along the interface leave the two
            // sides geometrically adjacent but topologically disconnected.
            MFEM_ABORT(
                "FluidSolidInterface::Setup: parent face " << pf << " is "
                "tagged as fluid-solid interface by ParSubMesh but is "
                "classified as boundary (no second element) in the parent "
                "ParMesh. Likely mesh bug: fluid and solid elements are "
                "not topologically connected at the interface. If the mesh "
                "came from Cubit, add `merge vertex all; merge curve all` "
                "BEFORE `merge surface all`.");
        }
        std::vector<int>    rec_dofs;
        std::vector<real_t> rec_normals, rec_jw;
        std::vector<HYPRE_BigInt> rec_gtdofs;
        build_face_cache(fluid_sub, face_idx, fluid_fes,
                         /*flip_normal_for_fluid=*/false,
                         fluid_to_parent,
                         rec_dofs, rec_normals, rec_jw, &rec_gtdofs);
        RemoteFaceRecord rec;
        rec.peer_rank     = it->second;
        rec.parent_face   = pf;
        rec.canonical_key = std::move(rec_gtdofs);
        rec.my_dofs       = std::move(rec_dofs);
        rec.normals       = std::move(rec_normals);
        rec.jacobianw     = std::move(rec_jw);
        num_remote_fluid_owned_quad_ += (int)rec.my_dofs.size();
        remote_fluid_owned.push_back(std::move(rec));
    }

    // PASS: solid_sub bdrs, remote-solid-owned only.
    // Build a quick "parent face -> fluid bdr" map so we can distinguish
    // local faces (handled in the fluid walk) from remote-solid-owned.
    std::map<int, int> fluid_by_parent_face =
        BuildParentFaceToBdrMap(fluid_sub, interface_attrs_);
    for (int be = 0; be < solid_sub.GetNBE(); ++be) {
        if (!interface_attrs_.count(solid_sub.GetBdrAttribute(be))) continue;
        const int face_idx = solid_sub.GetBdrElementFaceIndex(be);
        const Array<int>& solid_pf = GetParentBdrEntityIDMap(solid_sub);
        const int pf = solid_pf[face_idx];
        if (fluid_by_parent_face.count(pf)) continue;   // local

        auto it = peer_rank_by_parent_face.find(pf);
        if (it == peer_rank_by_parent_face.end()) {
            MFEM_ABORT(
                "FluidSolidInterface::Setup: parent face " << pf << " is "
                "tagged as fluid-solid interface by ParSubMesh but is "
                "classified as boundary (no second element) in the parent "
                "ParMesh. Likely mesh bug: fluid and solid elements are "
                "not topologically connected at the interface. If the mesh "
                "came from Cubit, add `merge vertex all; merge curve all` "
                "BEFORE `merge surface all`.");
        }
        std::vector<int>    rec_dofs;
        std::vector<real_t> rec_normals, rec_jw;
        std::vector<HYPRE_BigInt> rec_gtdofs;
        build_face_cache(solid_sub, face_idx, solid_fes,
                         /*flip_normal_for_fluid=*/true,
                         solid_to_parent,
                         rec_dofs, rec_normals, rec_jw, &rec_gtdofs);
        RemoteFaceRecord rec;
        rec.peer_rank     = it->second;
        rec.parent_face   = pf;
        rec.canonical_key = std::move(rec_gtdofs);
        rec.my_dofs       = std::move(rec_dofs);
        rec.normals       = std::move(rec_normals);
        rec.jacobianw     = std::move(rec_jw);
        num_remote_solid_owned_quad_ += (int)rec.my_dofs.size();
        remote_solid_owned.push_back(std::move(rec));
    }

    // Build the per-peer exchange schedule. Records are sorted by peer
    // rank so each peer's quadrature contributions land in a contiguous
    // buffer slice. Fluid-owned and solid-owned are tracked independently
    // because the two Apply* calls swap send/recv roles between them.
    auto assign_peer_offsets_and_counts =
        [&](std::vector<RemoteFaceRecord>& list,
            std::map<int, int>& counts) {
        // Sort primarily by peer_rank so each peer's records are contiguous
        // (the MPI exchange is per-peer and uses displs into a packed buffer),
        // and SECONDARILY by canonical_key (the face's global scalar TDOF
        // numbers, ascending) so that the sender side and the receiver side
        // produce the SAME ordering for the faces they exchange, without any
        // extra communication. Without a secondary key, std::sort is free to
        // reorder tied records, which at np>=4 (where one rank has several
        // faces going to the same peer) scrambles the quadrature-point pairing
        // across ranks -- u.n sent from face F_a lands on the receiver's fluid
        // DOFs for face F_c.
        //
        // The key has to identify the face, and the minimum TDOF alone does
        // not: two faces sharing the node that carries it get the same number,
        // which on a seam is most adjacent pairs, and the tie is then broken
        // by whatever std::sort does with an input order the two ranks do not
        // share. Two distinct faces cannot have the same DOF set, so the whole
        // ascending list is an identity, and comparing lists lexicographically
        // is the same total order on both sides.
        std::sort(list.begin(), list.end(),
                  [](const RemoteFaceRecord& a, const RemoteFaceRecord& b) {
                      if (a.peer_rank != b.peer_rank) return a.peer_rank < b.peer_rank;
                      return a.canonical_key < b.canonical_key;
                  });
        // The order the two sides agree on is only an order if the key is one.
        // Enforced rather than asserted in a comment: a tie here is a pairing
        // that the sender and the receiver resolve differently, and what comes
        // out of that is a wavefield, not an error.
        for (std::size_t i = 1; i < list.size(); ++i) {
            MFEM_VERIFY(list[i - 1].peer_rank != list[i].peer_rank ||
                        list[i - 1].canonical_key != list[i].canonical_key,
                "FluidSolidInterface: two interface faces to peer "
                << list[i].peer_rank << " have the same identity, so the "
                   "sender and the receiver cannot be ordering them the same "
                   "way. The key is the face's global TDOFs and two faces "
                   "cannot share a DOF set, so this is a bug in how it is "
                   "built, not in the mesh.");
        }
        for (const auto& r : list) {
            counts[r.peer_rank] += (int)r.my_dofs.size();
        }
    };
    std::map<int, int> fluid_owned_per_peer;
    std::map<int, int> solid_owned_per_peer;
    assign_peer_offsets_and_counts(remote_fluid_owned, fluid_owned_per_peer);
    assign_peer_offsets_and_counts(remote_solid_owned, solid_owned_per_peer);

    // Lay the sorted records end to end, so that a quad's position in these
    // arrays is its position in the exchange buffer.
    remote_fluid_dofs_.SetSize(num_remote_fluid_owned_quad_);
    remote_fluid_jw_.SetSize(num_remote_fluid_owned_quad_);
    {
        int i = 0;
        for (const auto& r : remote_fluid_owned) {
            for (std::size_t q = 0; q < r.my_dofs.size(); ++q, ++i) {
                remote_fluid_dofs_[i] = r.my_dofs[q];
                remote_fluid_jw_[i]   = r.jacobianw[q];
            }
        }
    }
    remote_solid_dofs_.SetSize(num_remote_solid_owned_quad_);
    remote_solid_normals_.SetSize(num_remote_solid_owned_quad_ * Dim);
    remote_solid_jw_.SetSize(num_remote_solid_owned_quad_);
    {
        int i = 0;
        for (const auto& r : remote_solid_owned) {
            for (std::size_t q = 0; q < r.my_dofs.size(); ++q, ++i) {
                remote_solid_dofs_[i] = r.my_dofs[q];
                remote_solid_jw_[i]   = r.jacobianw[q];
                for (int d = 0; d < Dim; ++d) {
                    remote_solid_normals_[i * Dim + d] = r.normals[q * Dim + d];
                }
            }
        }
    }
    remote_fluid_jw_.UseDevice(true);
    remote_solid_normals_.UseDevice(true);
    remote_solid_jw_.UseDevice(true);

    std::set<int> all_peers;
    for (auto& kv : fluid_owned_per_peer) all_peers.insert(kv.first);
    for (auto& kv : solid_owned_per_peer) all_peers.insert(kv.first);
    peer_ranks_.assign(all_peers.begin(), all_peers.end());

    const int npeers = (int)peer_ranks_.size();
    peer_fluid_owned_counts_.assign(npeers, 0);
    peer_fluid_owned_displs_.assign(npeers, 0);
    peer_solid_owned_counts_.assign(npeers, 0);
    peer_solid_owned_displs_.assign(npeers, 0);
    int f_displ = 0, s_displ = 0;
    for (int k = 0; k < npeers; ++k) {
        const int p = peer_ranks_[k];
        peer_fluid_owned_counts_[k] = fluid_owned_per_peer[p];
        peer_solid_owned_counts_[k] = solid_owned_per_peer[p];
        peer_fluid_owned_displs_[k] = f_displ;
        peer_solid_owned_displs_[k] = s_displ;
        f_displ += peer_fluid_owned_counts_[k];
        s_displ += peer_solid_owned_counts_[k];
    }
    fluid_owned_buf_.SetSize(std::max(f_displ, 1));
    solid_owned_buf_.SetSize(std::max(s_displ, 1));
    fluid_owned_buf_.UseDevice(true);
    solid_owned_buf_.UseDevice(true);
    reqs_.assign(2 * npeers, MPI_REQUEST_NULL);
    nreqs_       = 0;
    pending_tag_ = 0;

    normals_.SetSize(num_local_quad_ * Dim);
    jacobian_w_.SetSize(num_local_quad_);
    quad_positions_.SetSize(num_local_quad_ * Dim);
    fluid_dofs_.SetSize(num_local_quad_);
    solid_dofs_.SetSize(num_local_quad_ * Dim);

    for (int i = 0; i < num_local_quad_; ++i) {
        fluid_dofs_[i] = tmp_fluid_dofs[i];
        jacobian_w_[i] = tmp_jacw[i];
        for (int d = 0; d < Dim; ++d) {
            normals_[i * Dim + d]        = tmp_normals[i * Dim + d];
            quad_positions_[i * Dim + d] = tmp_pos[i * Dim + d];
            solid_dofs_[i * Dim + d]     = tmp_solid_dofs[i * Dim + d];
        }
    }

    // Make cached Vector arrays device-resident so
    // Apply*/Extract* forall kernels operate on device pointers.
    // mfem::Array handles device residency implicitly through its
    // Read()/Write() accessors (no UseDevice flag). On CPU-only MFEM
    // builds these are no-op pass-throughs.
    normals_.UseDevice(true);
    jacobian_w_.UseDevice(true);
    // One-shot host→device copies so the first forall doesn't pay the
    // transfer cost.
    (void)normals_.Read();
    (void)jacobian_w_.Read();
    (void)fluid_dofs_.Read();
    (void)solid_dofs_.Read();
    (void)remote_fluid_dofs_.Read();
    (void)remote_fluid_jw_.Read();
    (void)remote_solid_dofs_.Read();
    (void)remote_solid_normals_.Read();
    (void)remote_solid_jw_.Read();
}

// ---------------------------------------------------------------------------
// Gather operations
// ---------------------------------------------------------------------------

template<int Dim>
void FluidSolidInterface<Dim>::ExtractSolidDisplacementNormal(
    const ParGridFunction& u_s, Vector& un_out) const
{
    un_out.SetSize(num_local_quad_);
    un_out.UseDevice(true);
    if (num_local_quad_ == 0) return;

    // Gather on device. Pure read-gather-write pattern, no
    // scatter involved — no atomic needed, GPU-safe as-is.
    const int   N       = num_local_quad_;
    constexpr int D     = Dim;
    const auto  u_data  = u_s.Read();
    const auto  sdofs   = solid_dofs_.Read();
    const auto  nrms    = normals_.Read();
    auto        out     = un_out.Write();
    mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) {
        real_t un = 0.0;
        for (int d = 0; d < D; ++d) {
            un += u_data[sdofs[i * D + d]] * nrms[i * D + d];
        }
        out[i] = un;
    });
}

template<int Dim>
void FluidSolidInterface<Dim>::ExtractFluidPotentialAccel(
    const ParGridFunction& phi_tt, Vector& out) const
{
    out.SetSize(num_local_quad_);
    out.UseDevice(true);
    if (num_local_quad_ == 0) return;

    const int  N       = num_local_quad_;
    const auto p_data  = phi_tt.Read();
    const auto fdofs   = fluid_dofs_.Read();
    auto       o_data  = out.Write();
    mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) {
        o_data[i] = p_data[fdofs[i]];
    });
}

// ---------------------------------------------------------------------------
// Scatter (RHS contributions)
// ---------------------------------------------------------------------------

namespace {

constexpr int kTagUn     = 0xFC01;   // solid → fluid exchange
constexpr int kTagPhiTt  = 0xFC02;   // fluid → solid exchange

}  // namespace

template<int Dim>
void FluidSolidInterface<Dim>::SetUnitScale(real_t s)
{
    jacobian_w_      *= s;
    remote_fluid_jw_ *= s;
    remote_solid_jw_ *= s;
}

template<int Dim>
void FluidSolidInterface<Dim>::PostExchange(
    const Vector& send, const std::vector<int>& send_counts,
    const std::vector<int>& send_displs,
    Vector& recv, const std::vector<int>& recv_counts,
    const std::vector<int>& recv_displs, int tag)
{
    MFEM_VERIFY(pending_tag_ == 0,
                "FluidSolidInterface: an exchange was begun before the "
                "previous one was finished");
    pending_tag_ = tag;
    nreqs_ = 0;
    if (peer_ranks_.empty()) { return; }

    // With GPU-aware MPI the device pointers go to MPI as they are; otherwise
    // the send is staged through host memory and the receive lands there, to
    // be uploaded by the scatter's Read(). Every entry of the receive buffer
    // belongs to one peer's slice, so it is written whole: Write, not
    // ReadWrite, and no copy of what is about to be overwritten.
    MPI_Comm comm = parent_->GetComm();
    const bool gpu_aware = mfem::Device::GetGPUAwareMPI();
    const real_t* sbuf = gpu_aware ? send.Read() : send.HostRead();
    real_t*       rbuf = gpu_aware ? recv.Write() : recv.HostWrite();
    const int npeers = (int)peer_ranks_.size();
    // Receives first, so a message that arrives early has somewhere to go.
    for (int k = 0; k < npeers; ++k) {
        if (recv_counts[k] > 0) {
            MPI_Irecv(rbuf + recv_displs[k], recv_counts[k], MFEM_MPI_REAL_T,
                      peer_ranks_[k], tag, comm, &reqs_[nreqs_++]);
        }
    }
    for (int k = 0; k < npeers; ++k) {
        if (send_counts[k] > 0) {
            MPI_Isend(sbuf + send_displs[k], send_counts[k], MFEM_MPI_REAL_T,
                      peer_ranks_[k], tag, comm, &reqs_[nreqs_++]);
        }
    }
}

template<int Dim>
void FluidSolidInterface<Dim>::WaitExchange(int tag)
{
    MFEM_VERIFY(pending_tag_ == tag,
                "FluidSolidInterface: an exchange was finished that was not "
                "begun");
    if (nreqs_ > 0) {
        MPI_Waitall(nreqs_, reqs_.data(), MPI_STATUSES_IGNORE);
    }
    nreqs_       = 0;
    pending_tag_ = 0;
}

template<int Dim>
void FluidSolidInterface<Dim>::BeginSolidToFluid(const ParGridFunction& u_s)
{
    // Pack u·n on the faces whose fluid side is remote, in one forall over
    // all of them: entry i of the flat arrays is entry i of the buffer.
    // byNODES VDOF layout lets us compute vdof = scalar_dof + d*nscalar
    // without a DofToVDof call.
    if (num_remote_solid_owned_quad_ > 0) {
        const int     N       = num_remote_solid_owned_quad_;
        constexpr int D       = Dim;
        const int     nscalar = solid_fes_->GetNDofs();
        const auto    u_dev   = u_s.Read();
        const auto    sdofs   = remote_solid_dofs_.Read();
        const auto    nrms    = remote_solid_normals_.Read();
        auto          sbuf    = solid_owned_buf_.Write();
        mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) {
            const int scalar_dof = sdofs[i];
            real_t un = 0.0;
            for (int d = 0; d < D; ++d) {
                un += u_dev[scalar_dof + d * nscalar] * nrms[i * D + d];
            }
            sbuf[i] = un;
        });
        // The pack has to retire before MPI reads the buffer. No-op on CPU.
        MFEM_DEVICE_SYNC;
    }
    PostExchange(solid_owned_buf_, peer_solid_owned_counts_,
                 peer_solid_owned_displs_, fluid_owned_buf_,
                 peer_fluid_owned_counts_, peer_fluid_owned_displs_, kTagUn);
}

template<int Dim>
void FluidSolidInterface<Dim>::FinishSolidToFluid(
    const ParGridFunction& u_s, Vector& fluid_rhs)
{
    // -----------------------------------------------------------------
    // Local contributions: gather u·n on device and scatter into the
    // fluid RHS at cached fluid DOFs, while the messages are in flight.
    //
    // Adjacent interface faces share GLL nodes at face-face edges/corners,
    // so two different quadrature indices may write to the same fluid DOF.
    // The scatter is wrapped in mfem::AtomicAdd, which expands to a hardware
    // atomicAdd on CUDA/HIP and to a plain `+=` on single-threaded host
    // (OpenMP is disabled in SEMSWS), keeping CPU behavior bit-identical.
    // -----------------------------------------------------------------
    if (num_local_quad_ > 0) {
        const int   N     = num_local_quad_;
        constexpr int D   = Dim;
        const auto  u_dev = u_s.Read();
        const auto  sdofs = solid_dofs_.Read();
        const auto  fdofs = fluid_dofs_.Read();
        const auto  nrms  = normals_.Read();
        const auto  jws   = jacobian_w_.Read();
        auto        r_dev = fluid_rhs.ReadWrite();
        mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) {
            real_t un = 0.0;
            for (int d = 0; d < D; ++d) {
                un += u_dev[sdofs[i * D + d]] * nrms[i * D + d];
            }
            AtomicAdd(r_dev[fdofs[i]], jws[i] * un);
        });
    }

    WaitExchange(kTagUn);

    // Scatter the received u·n into the fluid RHS at our fluid-owned face
    // DOFs, AtomicAdd for the same edge/corner-sharing reason as above.
    if (num_remote_fluid_owned_quad_ > 0) {
        const int  N     = num_remote_fluid_owned_quad_;
        const auto rbuf  = fluid_owned_buf_.Read();
        const auto fdofs = remote_fluid_dofs_.Read();
        const auto jws   = remote_fluid_jw_.Read();
        auto       r_dev = fluid_rhs.ReadWrite();
        mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) {
            AtomicAdd(r_dev[fdofs[i]], jws[i] * rbuf[i]);
        });
    }
}

template<int Dim>
void FluidSolidInterface<Dim>::ApplySolidToFluidRHS(
    const ParGridFunction& u_s, Vector& fluid_rhs)
{
    BeginSolidToFluid(u_s);
    FinishSolidToFluid(u_s, fluid_rhs);
}

template<int Dim>
void FluidSolidInterface<Dim>::BeginFluidToSolid(const ParGridFunction& phi_tt)
{
    // Pack φ_tt from our fluid-owned face DOFs, one forall as above.
    if (num_remote_fluid_owned_quad_ > 0) {
        const int  N     = num_remote_fluid_owned_quad_;
        const auto p_dev = phi_tt.Read();
        const auto fdofs = remote_fluid_dofs_.Read();
        auto       sbuf  = fluid_owned_buf_.Write();
        mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) {
            sbuf[i] = p_dev[fdofs[i]];
        });
        MFEM_DEVICE_SYNC;
    }
    PostExchange(fluid_owned_buf_, peer_fluid_owned_counts_,
                 peer_fluid_owned_displs_, solid_owned_buf_,
                 peer_solid_owned_counts_, peer_solid_owned_displs_, kTagPhiTt);
}

template<int Dim>
void FluidSolidInterface<Dim>::FinishFluidToSolid(
    const ParGridFunction& phi_tt, Vector& solid_rhs)
{
    // Local contributions on device while the messages are in flight.
    // AtomicAdd for the same edge/corner-sharing reason as the fluid side.
    if (num_local_quad_ > 0) {
        const int   N     = num_local_quad_;
        constexpr int D   = Dim;
        const auto  p_dev = phi_tt.Read();
        const auto  sdofs = solid_dofs_.Read();
        const auto  fdofs = fluid_dofs_.Read();
        const auto  nrms  = normals_.Read();
        const auto  jws   = jacobian_w_.Read();
        auto        r_dev = solid_rhs.ReadWrite();
        mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) {
            const real_t phi_tt_i = p_dev[fdofs[i]];
            for (int d = 0; d < D; ++d) {
                AtomicAdd(r_dev[sdofs[i * D + d]],
                                -jws[i] * phi_tt_i * nrms[i * D + d]);
            }
        });
    }

    WaitExchange(kTagPhiTt);

    // Scatter the received φ_tt into the solid RHS at our solid-owned face
    // DOFs, expanded to vector VDOFs per component (byNODES: vdof =
    // scalar_dof + d * nscalar).
    if (num_remote_solid_owned_quad_ > 0) {
        const int     N       = num_remote_solid_owned_quad_;
        constexpr int D       = Dim;
        const int     nscalar = solid_fes_->GetNDofs();
        const auto    rbuf    = solid_owned_buf_.Read();
        const auto    sdofs   = remote_solid_dofs_.Read();
        const auto    nrms    = remote_solid_normals_.Read();
        const auto    jws     = remote_solid_jw_.Read();
        auto          r_dev   = solid_rhs.ReadWrite();
        mfem::forall(N, [=] MFEM_HOST_DEVICE (int i) {
            const real_t phi_tt_i   = rbuf[i];
            const int    scalar_dof = sdofs[i];
            for (int d = 0; d < D; ++d) {
                AtomicAdd(r_dev[scalar_dof + d * nscalar],
                          -jws[i] * phi_tt_i * nrms[i * D + d]);
            }
        });
    }
}

template<int Dim>
void FluidSolidInterface<Dim>::ApplyFluidToSolidRHS(
    const ParGridFunction& phi_tt, Vector& solid_rhs)
{
    BeginFluidToSolid(phi_tt);
    FinishFluidToSolid(phi_tt, solid_rhs);
}

// ---------------------------------------------------------------------------
// Explicit instantiations
// ---------------------------------------------------------------------------

template class FluidSolidInterface<2>;
template class FluidSolidInterface<3>;

}  // namespace SEM
