/** @file TurbulenceState.hh
 * @brief Internal model state, configuration and prepared scalar transport requests shared with the solve driver.
 */
#pragma once

#include "equations/turbulence/details/GradientReconstruction.hh"
#include "fields/TensorCellField.hh"
#include <array>
#include <memory>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

namespace SimpleFluid
{

/**
 * @brief Owns all fields, closures, equations, and staged wall data.
 * @tparam Pack Tpetra type pack used by the enclosing model.
 */
template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
struct SIMPLEFLUID_EQUATIONS_LOCAL TurbulenceModel<Pack, MeshType>::State
{
    using closure_type = std::variant<StandardKEpsilonEquation, RNGKEpsilonEquation, RealizableKEpsilonEquation,
        StandardKOmegaEquation, BSLKOmegaEquation, SSTKOmegaEquation>;
    using resolved_sst_wall_type = ResolvedLowReSSTWallTreatment<Pack, mesh_type>;
    using resolved_k_epsilon_wall_type = ResolvedLowReKEpsilonWallTreatment<Pack, mesh_type>;
    using high_re_wall_type = StandardHighReKEpsilonWallTreatment<Pack, mesh_type>;
    using wall_treatment_type =
        std::variant<std::monostate, resolved_sst_wall_type, resolved_k_epsilon_wall_type, high_re_wall_type>;
    using wall_evaluation_type = std::variant<std::monostate, typename resolved_sst_wall_type::Evaluation,
        typename resolved_k_epsilon_wall_type::Evaluation, typename high_re_wall_type::Evaluation>;
    struct wall_publication_type
    {
        wall_evaluation_type evaluation;
        Arr<WallYPlusStatistics> statistics;
    };

    struct SASWorkspace
    {
        inline static constexpr std::array<const char*, 11> names{"sas_L", "sas_Lvk_flow", "sas_Lvk_grid", "sas_Lvk",
            "sas_delta", "sas_production", "sas_damping", "sas_Q_raw", "sas_Q_applied", "sas_grid_limiter_active",
            "sas_time_limiter_active"};
        static FVM::TransportGeometryCache<mesh_type> checked_geometry(const mesh_type& mesh);
        SASWorkspace(SP<const mesh_type> mesh, const SSTSASOptions& options,
            const VectorBoundaryConditionMap& velocity_conditions);
        std::unique_ptr<turbulence_detail::GradientCache<Pack, mesh_type>> slip_gradient;
        FVM::TransportGeometryCache<mesh_type> geometry;
        velocity_field_type laplacian;
        std::vector<real_t> delta;
        std::array<std::unique_ptr<field_type>, 11> fields, candidate_fields;
        SSTSASStatistics statistics, candidate_statistics;
    };

    template<class Visitor> void visit_accepted_fields(Visitor&& visitor);

    State(SP<const mesh_type> mesh, const TurbulenceBoundaryConditionSet& boundary_conditions,
        const VectorBoundaryConditionMap& velocity_boundary_conditions, const TurbulenceModelOptions& options);
    static closure_type make_closure(const TurbulenceModelOptions& options);
    static wall_treatment_type make_wall_treatment(const SP<const mesh_type>& mesh,
        const TurbulenceModelOptions& options, const VectorBoundaryConditionMap& velocity_boundary_conditions);
    wall_evaluation_type evaluate_wall(const field_type& k_field, const velocity_field_type& velocity,
        const velocity_boundary_cache_type& velocity_boundary_cache, const material_type& material,
        scalar_type reference_density, scalar_type turbulent_prandtl_number,
        const wall_evaluation_type* accepted_evaluation = nullptr) const;
    static std::optional<BoundaryCondition> wall_boundary_condition(
        const wall_evaluation_type& evaluation, int batch_id, size_t in_batch_id, bool k_field);
    static std::optional<scalar_type> wall_secondary_constraint(
        const wall_evaluation_type& evaluation, local_ordinal_type cell_lid);
    static std::optional<scalar_type> wall_production_override(
        const wall_evaluation_type& evaluation, local_ordinal_type cell_lid);
    static const boundary_cache_type* boundary_dynamic_viscosity(const wall_evaluation_type& evaluation) noexcept;
    static const boundary_cache_type* boundary_thermal_conductivity(const wall_evaluation_type& evaluation) noexcept;
    static const boundary_cache_type* boundary_scalar_diffusivity(const wall_evaluation_type& evaluation) noexcept;
    wall_publication_type stage_wall_publication(wall_evaluation_type evaluation);
    template<class Field> static void publish_synced_field(Field& accepted, const Field& candidate) noexcept;
    void publish_wall_publication(wall_publication_type publication) noexcept;
    void publish_sources();

    PositivityClippingStatistics clipping;
    ClippingStatistics clipping_by_field;
    std::unique_ptr<SASWorkspace> sas;
    std::shared_ptr<const int> configuration_identity = std::make_shared<const int>(0);
    bool epsilon_family;
    bool menter_family;
    ArrString wall_boundary_names;
    Arr<WallYPlusStatistics> wall_statistics;
    closure_type closure;
    wall_treatment_type wall_treatment;
    wall_evaluation_type wall_evaluation;
    turbulence_detail::GradientCache<Pack, mesh_type> gradient_cache;
    field_type k;
    field_type secondary;
    field_type candidate_k;
    field_type candidate_secondary;
    field_type nu_t;
    field_type candidate_nu_t;
    field_type effective_dynamic_viscosity;
    field_type candidate_effective_dynamic_viscosity;
    field_type effective_thermal_conductivity;
    field_type candidate_effective_thermal_conductivity;
    field_type k_diffusivity;
    field_type secondary_diffusivity;
    field_type k_source;
    field_type k_sink;
    field_type secondary_source;
    field_type secondary_sink;
    field_type candidate_k_source;
    field_type candidate_k_sink;
    field_type candidate_secondary_source;
    field_type candidate_secondary_sink;
    field_type buoyancy_production;
    field_type candidate_buoyancy_production;
    field_type wall_distance;
    field_type wall_y_plus;
    field_type candidate_wall_y_plus;
    velocity_field_type wall_velocity;
    velocity_field_type candidate_wall_velocity;
    tensor_field_type velocity_gradient;
    tensor_field_type candidate_velocity_gradient;
    velocity_field_type buoyancy_gradient;
    velocity_field_type k_gradient;
    velocity_field_type secondary_gradient;
    velocity_field_type candidate_k_gradient;
    velocity_field_type candidate_secondary_gradient;
    TurbulenceScalarTransportEquation<Pack, mesh_type> k_equation;
    TurbulenceScalarTransportEquation<Pack, mesh_type> secondary_equation;
    std::map<std::string, const field_type*> output_fields;
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
struct TurbulenceModel<Pack, MeshType>::PreparedConfiguration
{
    std::unique_ptr<State> state;
    std::optional<velocity_boundary_cache_type> velocity_boundary_cache;
    std::optional<ArrString> distance_wall_names;
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType> struct TurbulenceModel<Pack, MeshType>::StepInputs
{
    const velocity_field_type& velocity;
    const face_flux_field_type& projected_face_fluxes;
    const velocity_boundary_cache_type& velocity_boundary_cache;
    scalar_type time_step;
    const material_type& material;
    scalar_type reference_density;
    FVM::NonOrthogonalTreatment treatment;
    const TurbulenceBuoyancyContext<Pack, mesh_type>* buoyancy_context;
    bool physical_time;
    State& validate(TurbulenceModel& model) const;
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType> struct TurbulenceModel<Pack, MeshType>::PreparedStep
{
    using equation_type = TurbulenceScalarTransportEquation<Pack, mesh_type>;
    using wall_evaluation_type = typename State::wall_evaluation_type;

    struct CellClosure;
    struct ScalarTransport
    {
        const equation_type& equation;
        const field_type& accepted;
        const field_type& diffusivity;
        field_type& candidate;
        typename equation_type::scalar_provider_type source;
        typename equation_type::scalar_provider_type sink;
        scalar_type floor;
        typename equation_type::boundary_overrides_type wall;
    };

    TurbulenceModel& model;
    StepInputs inputs;
    velocity_boundary_cache_type accepted_velocity_boundary_cache;
    wall_evaluation_type wall_evaluation;

    ScalarTransport scalar_transport(bool kinetic_energy);
    void evaluate_closure(const field_type& k, const field_type& secondary, const velocity_field_type& k_gradient,
        const velocity_field_type& secondary_gradient, const wall_evaluation_type& wall, bool assemble_sas);
    void reconstruct_scalar_gradients(const field_type& k, const field_type& secondary, velocity_field_type& k_gradient,
        velocity_field_type& secondary_gradient, const wall_evaluation_type& wall) const;
    void sync_scalar_gradients(velocity_field_type& k_gradient, velocity_field_type& secondary_gradient) const;
    void publish_diagnostics();
    void accept();
};

} // namespace SimpleFluid
