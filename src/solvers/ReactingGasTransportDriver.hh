/** @file ReactingGasTransportDriver.hh
 * @brief Persistent finite-volume transport for a reacting gas model.
 */
#pragma once

#include "equations/ReactingGasModel.hh"
#include "solvers/BelosLinearSolver.hh"
#include "solvers/CarrierTransportPlan.hh"

namespace SimpleFluid
{

/** Owns the numeric transport workspaces for one physical model. */
template<TpetraTypePack Pack = DefaultTpetraTypes, SimpleFluid::MeshType MeshType = MeshHandle<Pack>>
class SIMPLEFLUID_SOLVERS_EXPORT ReactingGasTransportDriver
{
public:
    using model_type = ReactingGasModel<Pack, MeshType>;
    using mesh_type = MeshType;
    using field_type = typename model_type::field_type;
    using face_flux_field_type = typename model_type::face_flux_field_type;
    using velocity_field_type = typename model_type::velocity_field_type;
    using material_type = typename model_type::material_type;
    using scalar_type = typename Pack::scalar_type;
    using local_ordinal_type = typename Pack::local_ordinal_type;

    /** The model must outlive its driver. */
    explicit ReactingGasTransportDriver(model_type& model);
    ~ReactingGasTransportDriver();

    /** Advance one reacting interval ending at time, including physical acceptance and publication. */
    void advance(scalar_type time, scalar_type time_step, const field_type& temperature,
        const field_type& gauge_pressure, const velocity_field_type& velocity,
        const face_flux_field_type& liquid_face_flux, const material_type& material,
        const FVM::ALEControlVolumeState* ale = nullptr, Dimension slip_axis = Dimension::Z);

    /** Read the configured policy, including a default reset after model reconfiguration. */
    LinearSolverOptions transport_linear_solver_options() const noexcept;
    /** Collectively replace the nonsymmetric transport solver policy. */
    void set_transport_linear_solver_options(LinearSolverOptions options);

private:
    friend model_type;
    using ScalarTransportRequest = typename model_type::ScalarTransportRequest;
    using CarrierColumnRequest = typename model_type::CarrierColumnRequest;
    using BatchedColumnTarget = typename model_type::BatchedColumnTarget;
    using LiquidMolarPackets = typename model_type::LiquidMolarPackets;
    using EscapeRecorder = typename model_type::EscapeRecorder;

    struct SIMPLEFLUID_SOLVERS_LOCAL TransportWorkspace
    {
        explicit TransportWorkspace(const SP<const mesh_type>& mesh);
        struct MultiGroupWorkspace
        {
            FVM::MultiColumnTransportSystem<Pack> system;
            FVM::detail::StoredTransportSymbolicPlan<Pack> symbolic_plan;
            FVM::CarrierMultiVectorBuffer<Pack> solution_buffer;
            Teuchos::RCP<typename Pack::multi_vector_type> residual;
            Teuchos::RCP<typename Pack::multi_vector_type> correction;
            Teuchos::RCP<typename Pack::multi_vector_type> overlap_solution;
            Teuchos::RCP<typename Pack::import_type> overlap_import;
            std::vector<std::unique_ptr<field_type>> old_fields;
            std::vector<std::unique_ptr<field_type>> escape_fields;
        };
        face_flux_field_type flux;
        field_type old_values, storage, diffusion, solution, unit_weight;
        std::array<FVM::TransportSystem<Pack>, 4> systems;
        std::array<bool, 4> operator_ready{};
        std::array<FVM::detail::StoredTransportSymbolicPlan<Pack>, 4> symbolic_plans;
        std::vector<std::unique_ptr<MultiGroupWorkspace>> multi_groups;
    };

    class SIMPLEFLUID_SOLVERS_LOCAL OperatorGroupTransport;

    SIMPLEFLUID_SOLVERS_LOCAL void synchronize_configuration();
    SIMPLEFLUID_SOLVERS_LOCAL void observe_numeric_invalidation();
    SIMPLEFLUID_SOLVERS_LOCAL void begin_stage();
    SIMPLEFLUID_SOLVERS_LOCAL void begin_scalar_population();
    SIMPLEFLUID_SOLVERS_LOCAL void transport_scalar(const ScalarTransportRequest& request);
    SIMPLEFLUID_SOLVERS_LOCAL void transport_grouped(std::span<const CarrierColumnRequest> columns,
        std::uint64_t coefficient_epoch, scalar_type time_step, const FVM::ALEControlVolumeState* ale,
        LiquidMolarPackets& liquid_molar_packets, const EscapeRecorder& escape_recorder);
    SIMPLEFLUID_SOLVERS_LOCAL void transport_operator_group(std::size_t group_slot, const FVM::OperatorGroup& group,
        const std::vector<FVM::TransportColumn>& plan_columns, std::span<const BatchedColumnTarget> targets,
        scalar_type time_step, const face_flux_field_type& group_flux, const FVM::ALEControlVolumeState* ale,
        LiquidMolarPackets* liquid_molar_packets, const EscapeRecorder& escape_recorder);

    model_type& d_model;
    SP<const mesh_type> d_mesh;
    std::uint64_t d_configuration;
    std::uint64_t d_observed_invalidation;
    LinearSolverOptions d_transport_linear_options;
    BelosLinearSolver<Pack> d_transport_solver;
    std::unique_ptr<TransportWorkspace> d_transport_workspace;
};

extern template class ReactingGasTransportDriver<DefaultTpetraTypes, MeshHandle<DefaultTpetraTypes>>;

} // namespace SimpleFluid
