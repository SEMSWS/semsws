// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file PointFinder.hpp
 * @brief Custom point location for SEMSWS (replaces FindPointsGSLIB)
 *
 * This provides a precision-agnostic point finder that works with both
 * single and double precision MFEM builds, unlike GSLIB which is hardcoded
 * to double precision.
 *
 * NOTE: Internally uses double precision for Newton iteration accuracy,
 * but interfaces with MFEM's real_t for input/output compatibility.
 */

#ifndef SEM_POINT_FINDER_HPP
#define SEM_POINT_FINDER_HPP

#include "mfem.hpp"
#include <vector>

namespace SEM {


using namespace mfem;

/**
 * @struct PointLocation
 * @brief Result of point location search
 */
struct PointLocation {
    int elem = -1;              ///< Local element index (-1 if not found)
    int owner_rank = -1;        ///< MPI rank that owns the element
    int code = 2;               ///< 0=inside, 1=on boundary, 2=not found
    Vector ref_pos;             ///< Reference coordinates within element (real_t)

    PointLocation() : ref_pos(3) { ref_pos = 0.0; }
};

/**
 * @class PointFinder
 * @brief Locates physical points within a parallel mesh
 *
 * Algorithm:
 * 1. Each rank searches the local elements near each query point, found
 *    through a uniform grid of the elements' bounding boxes
 * 2. For each element, use Newton iteration to find reference coordinates
 * 3. Resolve the owner of points held by several ranks (partition seams)
 *
 * This implementation works with any precision (float or double) since
 * it uses MFEM's real_t throughout.
 */
class PointFinder {
public:
    /**
     * @brief Constructor
     * @param comm MPI communicator
     */
    explicit PointFinder(MPI_Comm comm);

    /**
     * @brief Setup the finder with a mesh
     * @param pmesh Parallel mesh to search in
     * @param newton_tol Tolerance for Newton iteration (default 1e-12)
     * @param newton_max_iter Max Newton iterations (default 50)
     */
    // Note: For single precision (float), use tolerance >= 1e-5
    //       For double precision, 1e-12 is appropriate
#ifdef MFEM_USE_SINGLE
    void Setup(ParMesh& pmesh, real_t newton_tol = 1e-5, int newton_max_iter = 50);
#else
    void Setup(ParMesh& pmesh, real_t newton_tol = 1e-12, int newton_max_iter = 50);
#endif

    /**
     * @brief Find multiple points in the mesh
     * @param points Point coordinates [dim * npts] in byVDIM ordering
     *
     * After calling this, GetCode() and GetProc() hold every point's result on
     * every rank; GetElem() and GetReferencePosition() hold it on the owner,
     * the only rank that evaluates anything there, and 0 elsewhere.
     *
     * Communication: one reduction of two integers a point, and for points on
     * a partition seam only, their candidates point to point to the lowest
     * rank holding them and one integer each back to all.
     */
    void FindPoints(const Vector& points);

    /**
     * @brief Search only this rank's elements, and do not share the result.
     *
     * Afterwards GetCode()[i] is 0 where this rank holds point i and 2 where
     * it does not, and GetProc()[i] is this rank where it does. Several ranks
     * can hold a point on a shared face; choosing one is the caller's, and
     * costs one integer per point (e.g. MPI_Allreduce MIN of the rank).
     * FindPoints is this plus the tie rule applied across ranks.
     */
    void FindPointsLocal(const Vector& points);

    // FindPointsGSLIB-compatible interface
    const Array<unsigned int>& GetElem() const { return elem_; }
    const Array<unsigned int>& GetProc() const { return proc_; }
    const Array<unsigned int>& GetCode() const { return code_; }
    const Vector& GetReferencePosition() const { return ref_pos_; }

private:
    /**
     * @brief Search local elements for a point
     * @param phys_pt Physical coordinates
     * @param[out] elem Local element index if found
     * @param[out] ref_pt Reference coordinates if found
     * @return true if point found in local mesh
     */
    /// The parallel half of FindPoints: every rank learns every owner.
    void ResolveOwners();

    /// Bin the elements' bounding boxes into a uniform grid (Setup).
    void BuildGrid();

    /// The grid cell along axis d holding coordinate x, clamped to the grid.
    int CellOf(real_t x, int d) const;

    /// A point on a shared face, edge or corner is in every element there,
    /// within the accuracy of the solve. Of those this keeps the one the point
    /// is deepest inside (Depth), and among elements within that accuracy of
    /// each other the one whose centre comes first (CenterBefore): a choice
    /// the partition does not enter, where taking the first element that says
    /// yes made it one. Not the global number: ParMesh numbers rank by rank.
    bool SearchLocalMesh(const Vector& phys_pt, int& elem, Vector& ref_pt,
                         real_t& depth, real_t& tol);

    /// How far inside its reference element `ref_pt` lies, in reference
    /// coordinates: the distance to the nearest face, negative outside.
    static real_t Depth(const Vector& ref_pt, Geometry::Type geom);

    /// Lexicographic order of two element centres, the tie-break above.
    static bool CenterBefore(const real_t* a, const real_t* b, int dim);

    /**
     * @brief Check if point is inside element using Newton iteration
     * @param elem Element index
     * @param phys_pt Physical coordinates
     * @param[out] ref_pt Reference coordinates
     * @return true if point is inside element (within tolerance)
     */
    bool NewtonSolve(int elem, const Vector& phys_pt, Vector& ref_pt,
                     real_t* depth = nullptr, real_t* tol = nullptr);

    /**
     * @brief Check if reference point is within element bounds
     * @param tol How far outside the reference element still counts as inside,
     *            in reference coordinates. NewtonSolve derives it from the
     *            residual it accepted; it is not a fixed constant.
     */
    bool IsInsideReferenceElement(const Vector& ref_pt, Geometry::Type geom,
                                  real_t tol) const;

    /**
     * @brief Move a reference point that sits just outside onto the boundary
     *
     * A point on an element face solves to a reference coordinate of 0 or 1
     * give or take the accuracy of the solve, and the caller evaluates the
     * field there. Left alone, the ones that land outside extrapolate the
     * element's polynomial past its own face; projected, they are evaluated on
     * the face, which is where the point physically is.
     */
    void ClampToReferenceElement(Vector& ref_pt, Geometry::Type geom) const;

    /**
     * @brief Get element bounding box for quick rejection test
     */
    void GetElementBBox(int elem, Vector& bb_min, Vector& bb_max);

    MPI_Comm comm_;
    int rank_;
    int num_procs_;

    ParMesh* pmesh_ = nullptr;
    int dim_ = 0;

    real_t newton_tol_ = 1e-12;
    int newton_max_iter_ = 50;

    // Element bounding boxes for quick rejection
    std::vector<Vector> elem_bb_min_;
    std::vector<Vector> elem_bb_max_;
    bool bbox_computed_ = false;

    // The grid: cell (i, j, k) lists, ascending, the elements whose widened
    // box reaches it, at cell_elems_[cell_start_[c] .. cell_start_[c + 1]).
    real_t grid_lo_[3] = {0, 0, 0};
    real_t grid_hi_[3] = {0, 0, 0};
    real_t grid_h_[3] = {1, 1, 1};
    int grid_n_[3] = {1, 1, 1};
    std::vector<int> cell_start_;
    std::vector<int> cell_elems_;

    // Results (FindPointsGSLIB-compatible)
    Array<unsigned int> elem_;
    Array<unsigned int> proc_;
    Array<unsigned int> code_;
    Vector ref_pos_;
    // per point, from the element chosen: Depth, the containment tolerance it
    // was accepted with, and its centre (ResolveOwners' tie-break)
    Vector depth_;
    Vector tol_;
    Vector center_;
    std::vector<Vector> elem_center_;
};

}  // namespace SEM

#endif  // SEM_POINT_FINDER_HPP
