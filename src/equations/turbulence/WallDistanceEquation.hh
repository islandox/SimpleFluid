/**
 * @file WallDistanceEquation.hh
 * @author islandox(59904740+islandox@users.noreply.github.com)
 * @brief Distributed Poisson reconstruction of cell-to-wall distance.
 * @version 0.1
 * @date 2026-07-24
 *
 * @copyright Copyright (c) 2026
 *
 */

#pragma once
#include "FVM/NonOrthogonalTreatment.hh"
#include "dataclass/BoundaryConditions.hh"
#include "dataclass/LinearSolverOptions.hh"
#include "dataclass/typedefs.hh"
#include "fields/MeshFieldTraits.hh"
#include "geometry/MeshConcepts.hh"
#include "geometry/MeshHandle.hh"
#include "utils/export_helper.hh"

namespace SimpleFluid
{

/**
 * @brief Numerical controls for the Poisson wall-distance solve.
 *
 * The default explicit treatment performs two non-orthogonal correction
 * sweeps after the initial orthogonal solve.
 */
struct WallDistanceEquationOptions
{
    FVM::NonOrthogonalTreatment non_orthogonal_treatment = FVM::NonOrthogonalTreatment::Explicit;
    int non_orthogonal_correctors = 2;
    LinearSolverOptions linear_solver{};
};

/**
 * @brief Validate numerical controls for a Poisson wall-distance solve.
 * @throws std::invalid_argument for invalid treatment, corrector, or solver
 *         controls.
 */
SIMPLEFLUID_EQUATIONS_EXPORT void validate_wall_distance_equation_options(const WallDistanceEquationOptions& options);

/**
 * @brief Close the Poisson problem and recover cell-centered wall distance.
 *
 * The potential satisfies
 * @f[
 *   -\nabla^2\psi = 1
 * @f]
 * with @f$\psi=0@f$ on the selected wall batches and homogeneous Neumann
 * conditions on every other exterior boundary. The Eikonal distance is then
 * reconstructed with the cancellation-resistant form
 * @f[
 *   y = \frac{2\psi}
 *            {\sqrt{\lvert\nabla\psi\rvert^2 + 2\psi}
 *             + \lvert\nabla\psi\rvert}.
 * @f]
 *
 * @tparam Pack Tpetra type pack used by the mesh and fields.
 * @tparam MeshType Mesh and associated field-storage backend.
 */
template<TpetraTypePack Pack = DefaultTpetraTypes, SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_EQUATIONS_EXPORT PoissonWallDistanceEquation
{
public:
    using mesh_type = MeshType;
    using field_type = typename MeshFieldTraits<Pack, mesh_type>::scalar_cell_type;
    using gradient_field_type = typename MeshFieldTraits<Pack, mesh_type>::vector_cell_type;
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;

    class SIMPLEFLUID_EQUATIONS_LOCAL ClosedProblem
    {
    public:
        static constexpr scalar_type diffusivity = scalar_type{1};

        BoundaryCondition boundary_condition(int batch_id, size_t) const;
        constexpr scalar_type source(local_ordinal_type) const noexcept { return scalar_type{1}; }

    private:
        friend class PoissonWallDistanceEquation;
        ClosedProblem(SP<const mesh_type> mesh, ArrString sorted_wall_names) noexcept;

        SP<const mesh_type> d_mesh;
        ArrString d_sorted_wall_names;
    };

    /**
     * @brief Construct the equation on a distributed mesh.
     * @throws std::invalid_argument if @p mesh is null.
     */
    explicit PoissonWallDistanceEquation(SP<const mesh_type> mesh);

    SIMPLEFLUID_EQUATIONS_LOCAL const SP<const mesh_type>& mesh_ptr() const noexcept { return d_mesh; }

    /** Supply the Poisson coefficients after the driver validates sorted wall names collectively. */
    SIMPLEFLUID_EQUATIONS_LOCAL ClosedProblem close(ArrString sorted_wall_names) const noexcept;

    /** Validate the owned potential values after the linear solve. */
    SIMPLEFLUID_EQUATIONS_LOCAL void validate_potential(const field_type& potential) const;

    /** Recover strictly positive distance in the owned cells of the trial field. */
    SIMPLEFLUID_EQUATIONS_LOCAL void recover_distance(
        const field_type& potential, const gradient_field_type& potential_gradient, field_type& candidate) const;

private:
    SP<const mesh_type> d_mesh;
};

extern template class PoissonWallDistanceEquation<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid

#include "equations/turbulence/WallDistanceEquation.ipp"
