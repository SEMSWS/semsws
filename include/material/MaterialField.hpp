// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file MaterialField.hpp
 * @brief Storage for one material property at the GLL points
 *
 * Memory layout, contiguous in one MFEM Vector, x fastest:
 * - 2D: e * (nglly * ngllx) + j * ngllx + i
 * - 3D: e * (ngllz * nglly * ngllx) + k * (nglly * ngllx) + j * ngllx + i
 */

#ifndef SEM_MATERIAL_FIELD_HPP
#define SEM_MATERIAL_FIELD_HPP

#include "material/MaterialFwd.hpp"

#include <mfem.hpp>
#include <array>
#include <type_traits>
#include <vector>

namespace SEM {

/**
 * @class MaterialFieldT
 * @brief A scalar property at the GLL points of every element
 */
template <int Dim>
class MaterialFieldT {
public:
    /// Empty field
    MaterialFieldT() = default;

    /// @a ngll points in every direction, zero-initialized
    MaterialFieldT(int ne, int ngll);

    /// One count per direction, (ne, ngllx, nglly[, ngllz]), zero-initialized
    MaterialFieldT(int ne, const std::array<int, Dim>& ngll);
    template <typename... N, typename = std::enable_if_t<int(sizeof...(N)) == Dim>>
    MaterialFieldT(int ne, N... ngll)
        : MaterialFieldT(ne, std::array<int, Dim>{ngll...}) {}

    // =========================================================================
    // Size information
    // =========================================================================

    /// Number of elements
    int NumElements() const { return ne_; }

    /// Number of GLL points in direction @a d
    int NumGLL(int d) const { return ngll_[d]; }
    int NumGLLx() const { return ngll_[0]; }
    int NumGLLy() const { return ngll_[1]; }
    int NumGLLz() const {
        if constexpr (Dim == 3) { return ngll_[2]; } else { return 1; }
    }

    /// Number of GLL points of an element
    int PointsPerElement() const {
        int n = 1;
        for (int m : ngll_) { n *= m; }
        return n;
    }

    /// Total size of flattened array
    int Size() const { return data_.Size(); }

    /// Memory usage in bytes
    size_t MemoryUsage() const { return data_.Size() * sizeof(mfem::real_t); }

    // =========================================================================
    // Element access (for setup/debugging, not for hot loops)
    // =========================================================================

    /// Element (e, j, i) in 2D, (e, k, j, i) in 3D
    template <typename... I>
    mfem::real_t& operator()(int e, I... kji) {
        return data_[Index(e, std::array<int, Dim>{kji...})];
    }
    template <typename... I>
    mfem::real_t operator()(int e, I... kji) const {
        return data_[Index(e, std::array<int, Dim>{kji...})];
    }

    // =========================================================================
    // Bulk data access (for hot loops and MFEM operations)
    // =========================================================================

    /// Get underlying MFEM Vector
    mfem::Vector& Data() { return data_; }
    const mfem::Vector& Data() const { return data_; }

    /// The raw host pointer, with nothing said to the memory manager.
    ///
    /// Deprecated in favour of HostRead/HostWrite. On a device build
    /// a write through this lands in host memory that is still marked invalid,
    /// and the next device read copies over it; a read through it can return
    /// a host copy the device has already moved past. Neither says anything at
    /// the time. ToParGridFunction used it at both ends and the smoothing tool
    /// consequently saw its input as identically zero on a GPU, took the
    /// zero-field early return, and returned the gradient unsmoothed.
    ///
    /// Only unit tests call it; it stays for anything outside the tree.
    mfem::real_t* GetData() { return data_.GetData(); }
    const mfem::real_t* GetData() const { return data_.GetData(); }

    /// Pointers for MFEM device operations
    const mfem::real_t* Read() const { return data_.Read(); }
    mfem::real_t* Write() { return data_.Write(); }
    mfem::real_t* ReadWrite() { return data_.ReadWrite(); }

    /// Get host write pointer (for CPU initialization code)
    mfem::real_t* HostWrite() { return data_.HostWrite(); }

    /// Set all values to a constant
    void SetConstant(mfem::real_t value);

    // =========================================================================
    // Conversion to and from ParGridFunction
    // =========================================================================

    /**
     * @brief Convert to a ParGridFunction
     *
     * Maps GLL-point values to the corresponding DOFs in the finite element space.
     * Assumes the FE space uses GLL nodes (as in SEM with H1 elements).
     *
     * @param fes Finite element space (must match dimensions)
     * @param gf Output grid function (will be resized if needed)
     */
    void ToParGridFunction(const mfem::ParFiniteElementSpace& fes, mfem::ParGridFunction& gf) const;

    /// As above, but entries whose `skip` marker is non-zero are not written,
    /// and the grid function is zeroed first: a node shared with a skipped
    /// element takes its value from the others, and a node only skipped
    /// elements hold is zero. `skip` has one marker per value of this field.
    void ToParGridFunction(const mfem::ParFiniteElementSpace& fes, mfem::ParGridFunction& gf,
                           const std::vector<unsigned char>& skip) const;

    /**
     * @brief The values one to one into a discontinuous L2 Gauss-Lobatto space
     *
     * The way to draw a field. The field holds a value at every point of every
     * element, so a model is discontinuous across an element face, and an H1
     * space has one DOF where two elements meet: ToParGridFunction gives it the
     * value of the last element written, and the polynomial of the other
     * element is bent to meet it. A two-layer model drawn that way shows values
     * between and beyond its layers, and which ones depends on how the ranks
     * split the mesh. An L2 Gauss-Lobatto space of the same order has a DOF at
     * every point of every element, in the field's own order.
     *
     * @param gf  A grid function on an L2 Gauss-Lobatto space of this field's
     *            order on the mesh it lives on (FieldVizWriter::PointSpace).
     */
    void ToL2GridFunction(mfem::ParGridFunction& gf) const;

    /// Inverse of ToParGridFunction: GLL-point values from DOF values.
    static MaterialFieldT FromParGridFunction(const mfem::ParFiniteElementSpace& fes,
                                              const mfem::ParGridFunction& gf);

private:
    /// Entry of element e, point (k,) j, i
    int Index(int e, const std::array<int, Dim>& kji) const {
        int index = e;
        for (int d = 0; d < Dim; d++) { index = index * ngll_[Dim - 1 - d] + kji[d]; }
        return index;
    }

    mfem::Vector data_;                  ///< Flattened storage
    int ne_ = 0;                         ///< Number of elements
    std::array<int, Dim> ngll_{};        ///< GLL points per direction
};

}  // namespace SEM

#endif  // SEM_MATERIAL_FIELD_HPP
