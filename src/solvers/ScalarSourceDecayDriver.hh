/** @file ScalarSourceDecayDriver.hh
 * @brief Standalone conservative scalar source-decay time step.
 */
#pragma once

#include "FVM/TransportSystem.hh"
#include "equations/ScalarSourceDecayTransport.hh"
#include "solvers/BelosLinearSolver.hh"

#include <optional>
#include <vector>

namespace SimpleFluid
{

template<TpetraTypePack Pack = DefaultTpetraTypes, SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_SOLVERS_EXPORT ScalarSourceDecayDriver
{
public:
    using mesh_type = MeshType;
    using equation_type = ScalarSourceDecayTransport<Pack, mesh_type>;
    using field_type = typename equation_type::field_type;
    using face_flux_field_type = typename equation_type::face_flux_field_type;
    using scalar_type = typename equation_type::scalar_type;

    explicit ScalarSourceDecayDriver(SP<const mesh_type> mesh);

    /**
     * @brief Advance each configured scalar group on the bound mesh.
     *
     * The optional source is inventory per bulk volume per time. The optional
     * owner-oriented volumetric face flux enables advection. The equation
     * publishes the step only after every group and inventory balance is valid.
     */
    void advance(equation_type& equation, scalar_type time_step, const field_type& alpha_l,
        const field_type* additional_source = nullptr, const face_flux_field_type* liquid_face_flux = nullptr);

private:
    struct SIMPLEFLUID_SOLVERS_LOCAL TransportWorkspace
    {
        explicit TransportWorkspace(const SP<const mesh_type>& mesh);

        FVM::TransportGeometryCache<mesh_type> geometry;
        typename equation_type::TransportWeights weights;
        face_flux_field_type zero_flux;
        field_type old_concentration;
    };

    SP<const mesh_type> d_mesh;
    std::vector<typename equation_type::GroupCandidate> d_candidates;
    std::optional<TransportWorkspace> d_transport;
    BelosLinearSolver<Pack> d_solver;
    std::uint64_t d_restore_generation = 0;
};

extern template class ScalarSourceDecayDriver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
