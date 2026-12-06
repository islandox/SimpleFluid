/** @file ScalarVoidFractionDriver.hh
 * @brief Persistent scalar void-fraction diffusion workspace.
 */
#pragma once

#include "FVM/TransportSystem.hh"
#include "equations/ScalarVoidFractionModel.hh"
#include "solvers/BelosLinearSolver.hh"

#include <optional>

namespace SimpleFluid
{

template<TpetraTypePack Pack = DefaultTpetraTypes, SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_SOLVERS_EXPORT ScalarVoidFractionDriver
{
public:
    using mesh_type = MeshType;
    using equation_type = ScalarVoidFractionModel<Pack, mesh_type>;
    using scalar_type = typename equation_type::scalar_type;
    using field_type = typename equation_type::field_type;
    using face_flux_field_type = typename equation_type::face_flux_field_type;
    using shared_geometry_type = typename FVM::TransportGeometryCache<mesh_type>::shared_geometry_type;

    explicit ScalarVoidFractionDriver(SP<const mesh_type> mesh);

    /**
     * @brief Apply bounded reacting, boiling, and collapse sources and optional diffusion.
     *
     * The realized source comes from the bounded local update before diffusion.
     * The equation publishes gas alpha, its liquid complement, and the source together.
     */
    void advance(equation_type& equation, scalar_type time_step, const field_type* source_alpha_reaction,
        const field_type* source_alpha_boil);

    void refresh_geometry();
    void refresh_geometry(shared_geometry_type geometry);

private:
    struct SIMPLEFLUID_SOLVERS_LOCAL DiffusionWorkspace
    {
        explicit DiffusionWorkspace(const SP<const mesh_type>& mesh);

        FVM::TransportGeometryCache<mesh_type> geometry;
        face_flux_field_type zero_flux;
        field_type unit_weight;
        field_type diffusivity;
        field_type solution;
    };

    SP<const mesh_type> d_mesh;
    std::optional<typename equation_type::ExplicitCandidate> d_candidate;
    std::optional<DiffusionWorkspace> d_diffusion;
    BelosLinearSolver<Pack> d_solver;
    std::uint64_t d_restore_generation = 0;
};

extern template class ScalarVoidFractionDriver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
