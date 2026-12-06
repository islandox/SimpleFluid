/** @file WallDistanceSolveDriver.hh
 * @brief Distributed Poisson solve and atomic publication of wall distance.
 */
#pragma once

#include "equations/turbulence/WallDistanceEquation.hh"

namespace SimpleFluid
{

template<TpetraTypePack Pack = DefaultTpetraTypes, SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class WallDistanceSolveDriver
{
public:
    using equation_type = PoissonWallDistanceEquation<Pack, MeshType>;
    using field_type = typename equation_type::field_type;

    /**
     * @brief Solve for distance to the union of selected wall boundaries.
     *
     * Wall names and solver controls must agree on every rank. Each selected
     * wall must have a physical face globally. The solve publishes its output
     * after validating finite, strictly positive owned and ghost distances.
     *
     * @throws std::invalid_argument for invalid or rank-inconsistent inputs.
     * @throws std::runtime_error if the solve fails or produces invalid data.
     */
    SIMPLEFLUID_SOLVERS_EXPORT void solve(const equation_type& equation, const ArrString& wall_boundary_names,
        field_type& wall_distance, const WallDistanceEquationOptions& options = {}) const;
};

extern template class WallDistanceSolveDriver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
