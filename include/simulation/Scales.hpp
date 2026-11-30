// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file Scales.hpp
 * @brief The units a run is solved in when `simulation.scaling: auto`.
 *
 * Single precision has a range of 1e-38 to 3e38 and a run in SI spends it
 * badly: a moment of 1e19 N m, moduli of 1e11 Pa and displacements of 1e-7 m
 * all at once, and an FWI kernel is a product of two of those fields. Solving
 * in units taken from the run itself puts the field near 1.
 *
 * Four numbers, one set for the whole run:
 *
 *   length     L   typical element size     (geometric mean over the mesh)
 *   time       T   L / V, V the fastest P velocity anywhere in the model
 *   density    rho0 the largest density anywhere in the model
 *   amplitude  U   the displacement the largest nodal source force makes
 *                  against the stiffness of one element
 *
 * Every other unit is a product of these: velocity U/T, stress rho0 V^2 U/L,
 * the fluid potential (Pa s^2) rho0 U L. Each is rounded to a power of two, so
 * every multiplication by a unit is exact in binary floating point and a scaled
 * run reproduces an unscaled one bit for bit wherever neither leaves the range.
 *
 * Only the time loop works in these units. The mesh, the materials, source and
 * receiver positions, the absorbing layers and every output stay in SI: the
 * discrete system M u'' = -K u + f is solved as (M/m0) u'' = -(K/k0) u + f/(k0 U)
 * with m0 / k0 = T^2, which leaves the geometry alone.
 */

#ifndef SEM_SIMULATION_SCALES_HPP
#define SEM_SIMULATION_SCALES_HPP

#include <mfem.hpp>
#include <mpi.h>

#include <limits>
#include <ostream>

namespace SEM {

/// The nearest power of two to a positive `x`, by its base-2 logarithm.
double RoundToPowerOfTwo(double x);

struct Scales {
    bool   enabled   = false;
    double length    = 1.0;   ///< L [m]
    double time      = 1.0;   ///< T [s]
    double density   = 1.0;   ///< rho0 [kg/m^3]
    double amplitude = 1.0;   ///< U [m]

    double Velocity() const { return length / time; }

    /// Solid: the diagonal mass carries rho L^3, the stiffness rho V^2 L.
    double SolidMass() const { return density * length * length * length; }
    double SolidStiffness() const {
        return density * Velocity() * Velocity() * length;
    }

    /// Fluid, whose unknown is a potential phi with P = -phi'': the mass
    /// carries L^3 / kappa and the stiffness L / rho.
    double FluidMass() const {
        return length * length * length / (density * Velocity() * Velocity());
    }
    double FluidStiffness() const { return length / density; }

    /// The unit of phi [Pa s^2] that makes the fluid-solid coupling terms
    /// carry the same factor on both sides, 1 / L^2.
    double FluidAmplitude() const { return density * amplitude * length; }

    /// The unit of the unknown on one side: U for the solid's displacement,
    /// FluidAmplitude for the fluid's potential.
    double FieldUnit(bool solid) const {
        return solid ? amplitude : FluidAmplitude();
    }

    /// The unit of a nodal source term on one side, stiffness times field:
    /// rho0 V^2 L U on the solid, L^2 U on the fluid. A source is divided by
    /// it, which is what makes the coupling terms 1/L^2 on both sides.
    double LoadUnit(bool solid) const {
        return solid ? SolidStiffness() * amplitude
                     : FluidStiffness() * FluidAmplitude();
    }

    void Print(std::ostream& os) const;
};

/**
 * @brief Collects what the units are taken from, over every rank and both
 *        sides of a coupled run, and turns it into Scales.
 */
class ScaleSurvey {
public:
    /// One element of size `h` [m] (its volume to the power 1/dim).
    void AddElementSize(double h);
    void AddVelocity(double v)   { if (v > max_velocity_) { max_velocity_ = v; } }
    void AddDensity(double rho)  { if (rho > max_density_) { max_density_ = rho; } }

    /// L, T and rho0. The amplitude is left at 1: it comes from the sources,
    /// which are placed after the operator these three are needed for.
    Scales Finish(MPI_Comm comm) const;

private:
    double log_size_sum_ = 0.0;
    long long elements_  = 0;
    double max_velocity_ = 0.0;
    double max_density_  = 0.0;
};

class MaterialBase;

/// Every local element's size, volume^(1/dim).
void SurveyMesh(ScaleSurvey& survey, mfem::ParMesh& mesh);

/// The fastest velocity and the largest density of a material, elastic or
/// acoustic, 2D or 3D.
void SurveyMaterial(ScaleSurvey& survey, const MaterialBase& material);

/**
 * @brief The amplitude unit U from the largest nodal source term on any rank.
 *
 * `peak_over_stiffness` is the largest |f| / LoadUnit on this rank, the load
 * unit taken with U = 1 for the side the source acts on, so that it reads in
 * metres on either side. Returns 1 when no rank has a source.
 */
double AmplitudeScale(double peak_over_stiffness, MPI_Comm comm);

}  // namespace SEM

#endif  // SEM_SIMULATION_SCALES_HPP
