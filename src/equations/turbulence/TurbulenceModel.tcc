/** @file TurbulenceModel.tcc
 * @brief Model lifetime, accepted-state snapshots, diagnostics and field queries.
 */

#include "equations/turbulence/details/TurbulenceState.hh"
#include "equations/CollectiveValidation.hh"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
struct TurbulenceModel<Pack, MeshType>::SnapshotData
{
    std::shared_ptr<const int> identity;
    std::uint64_t epoch{};
    std::vector<std::pair<Teuchos::RCP<typename Pack::multi_vector_type>,
                          Teuchos::RCP<typename Pack::multi_vector_type>>> fields;
    typename State::wall_evaluation_type wall;
    Arr<WallYPlusStatistics> wall_statistics;
    velocity_boundary_cache_type boundary;
    SSTSASStatistics sas;
    PositivityClippingStatistics clipping;
    ClippingStatistics clipping_by_field;
    explicit SnapshotData(const velocity_boundary_cache_type& cache) : boundary(cache) {}
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::snapshot() const -> StateSnapshot
{
    auto& state = const_cast<State&>(require_state());
    StateSnapshot result;
    result.data = std::make_shared<SnapshotData>(d_wall_velocity_boundary_cache);
    auto& data = *result.data;
    data.identity = state.configuration_identity;
    data.epoch = mesh_geometry_epoch(*d_mesh);
    data.clipping = state.clipping;
    data.clipping_by_field = state.clipping_by_field;
    data.wall = state.wall_evaluation;
    data.wall_statistics = state.wall_statistics;
    if (state.sas) data.sas = state.sas->statistics;
    state.visit_accepted_fields([&](auto& field)
    {
        auto copy = [](const auto& values)
        {
            auto clone = Teuchos::rcp(new typename Pack::multi_vector_type(values.getMap(), values.getNumVectors()));
            clone->update(scalar_type{1}, values, scalar_type{});
            return clone;
        };
        data.fields.emplace_back(copy(field.owned_data()), copy(field.overlap_data()));
    });
    return result;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceModel<Pack, MeshType>::restore(const StateSnapshot& snapshot)
{
    auto& state = require_state();
    collective_detail::collective_local_validation(*d_mesh, "Turbulence snapshot restore", [&]
    {
        if (!snapshot.data || snapshot.data->identity != state.configuration_identity
            || snapshot.data->epoch != mesh_geometry_epoch(*d_mesh))
            throw std::invalid_argument("Turbulence snapshot belongs to another configuration or geometry epoch.");
    });
    const auto& data = *snapshot.data;
    // Copy potentially allocating metadata before changing any fields.
    auto wall = data.wall;
    auto wall_statistics = data.wall_statistics;
    auto boundary = data.boundary;
    size_t i = 0;
    state.visit_accepted_fields([&](auto& field)
    {
        field.owned_data().update(scalar_type{1}, *data.fields[i].first, scalar_type{});
        field.overlap_data().update(scalar_type{1}, *data.fields[i].second, scalar_type{});
        ++i;
    });
    state.clipping = data.clipping;
    state.clipping_by_field = data.clipping_by_field;
    state.wall_evaluation = std::move(wall);
    state.wall_statistics = std::move(wall_statistics);
    d_wall_velocity_boundary_cache = std::move(boundary);
    if (state.sas) state.sas->statistics = data.sas;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
const SSTSASStatistics& TurbulenceModel<Pack, MeshType>::sas_statistics() const
{
    static const SSTSASStatistics inactive;
    return d_state && d_state->sas ? d_state->sas->statistics : inactive;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceModel<Pack, MeshType>::validate_time_mode(bool physical_time) const
{
    if (d_options.model != TurbulenceModelType::SSTKOmegaSAS || !d_options.sas.enabled)
        return;
    collective_detail::require_uniform_value(*d_mesh, physical_time ? 1 : 0, "Turbulence physical-time mode");
    if (!physical_time)
        throw std::invalid_argument("Active SST-SAS requires physical-time transient flow; pseudo-transient steady search is unsupported.");
}

/**
 * @brief Construct a runtime turbulence model on a mesh.
 * @tparam Pack Tpetra type pack used by the model.
 * @param mesh Distributed computational mesh.
 * @param boundary_conditions Velocity and turbulence scalar boundaries.
 * @throws std::invalid_argument if the mesh or boundary types are invalid.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
TurbulenceModel<Pack, MeshType>::TurbulenceModel(SP<const mesh_type> mesh,
                                       const BoundaryConditionSet& boundary_conditions)
    : d_mesh(std::move(mesh)), d_velocity_boundary_conditions(boundary_conditions.velocity),
      d_wall_velocity_boundary_cache(d_mesh),
      d_boundary_conditions(boundary_conditions.turbulence)
{
    if (!d_mesh)
    {
        throw std::invalid_argument("TurbulenceModel requires a non-null mesh.");
    }
    d_wall_velocity_boundary_cache =
        FVM::cache_velocity_boundary_conditions<Pack>(d_mesh, boundary_conditions);

    collective_detail::collective_local_validation(
        *d_mesh, "Turbulence boundary-condition validation",
        [&]
        {
            auto validate_boundaries = [](const BoundaryConditionMap& conditions)
            {
                for (const auto& [name, condition] : conditions)
                {
                    if (condition.type != BoundaryConditionType::Dirichlet &&
                        condition.type != BoundaryConditionType::Neumann)
                    {
                        throw std::invalid_argument("Turbulence scalar boundary '" + name +
                                                    "' must be Dirichlet or Neumann.");
                    }
                }
            };
            validate_boundaries(d_boundary_conditions.turbulent_kinetic_energy);
            validate_boundaries(d_boundary_conditions.dissipation_rate);
            validate_boundaries(d_boundary_conditions.specific_dissipation_rate);
        });
}

template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
TurbulenceModel<Pack, MeshType>::~TurbulenceModel() = default;

/**
 * @brief Disable turbulence and release the allocated closure state.
 * @tparam Pack Tpetra type pack used by the model.
 * @return True when an active state was released.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType> bool TurbulenceModel<Pack, MeshType>::disable() noexcept
{
    const auto was_enabled = static_cast<bool>(d_state);
    d_state.reset();
    d_options = TurbulenceModelOptions{};
    return was_enabled;
}

/**
 * @brief Report whether a non-laminar closure is active.
 * @tparam Pack Tpetra type pack used by the model.
 * @return True when turbulence state is allocated.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
bool TurbulenceModel<Pack, MeshType>::enabled() const noexcept
{
    return static_cast<bool>(d_state);
}

/**
 * @brief Return the configured turbulence model type.
 * @tparam Pack Tpetra type pack used by the model.
 * @return Runtime model identifier.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
TurbulenceModelType TurbulenceModel<Pack, MeshType>::type() const noexcept
{
    return d_options.model;
}

/**
 * @brief Return the currently configured model options.
 * @tparam Pack Tpetra type pack used by the model.
 * @return Stored model options.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
const TurbulenceModelOptions& TurbulenceModel<Pack, MeshType>::options() const noexcept
{
    return d_options;
}

/**
 * @brief Require and return mutable active turbulence state.
 * @tparam Pack Tpetra type pack used by the model.
 * @return Mutable active state.
 * @throws std::logic_error if the model is disabled.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::require_state() -> State&
{
    if (!d_state)
    {
        throw std::logic_error("TurbulenceModel is disabled in laminar mode.");
    }
    return *d_state;
}

/**
 * @brief Require and return immutable active turbulence state.
 * @tparam Pack Tpetra type pack used by the model.
 * @return Immutable active state.
 * @throws std::logic_error if the model is disabled.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::require_state() const -> const State&
{
    if (!d_state)
    {
        throw std::logic_error("TurbulenceModel is disabled in laminar mode.");
    }
    return *d_state;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::make_diagnostic_model(
    const material_type& material, scalar_type reference_density) const -> std::unique_ptr<TurbulenceModel>
{
    BoundaryConditionSet boundaries;
    boundaries.velocity = d_velocity_boundary_conditions;
    boundaries.turbulence = d_boundary_conditions;
    auto model = std::make_unique<TurbulenceModel>(d_mesh, boundaries);
    auto scratch_options = d_options;
    if (require_state().menter_family)
        scratch_options.initial_wall_distance = 1;
    auto configuration = model->prepare_configuration(scratch_options, reference_density);
    model->accept_configuration(std::move(configuration), scratch_options, material, reference_density);
    auto copy = snapshot();
    copy.data->identity = model->require_state().configuration_identity;
    model->restore(copy);
    model->d_options = d_options;
    return model;
}

template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::clipping_statistics_by_field() const -> ClippingStatistics
{
    const auto& local = require_state().clipping_by_field;
    real_t sums[] = {static_cast<real_t>(local.k.count), local.k.volume_integral,
        static_cast<real_t>(local.secondary.count), local.secondary.volume_integral};
    real_t global_sums[4]{};
    real_t maxima[] = {local.k.max_correction, local.secondary.max_correction};
    real_t global_maxima[2]{};
    const auto comm = d_mesh->owned_cell_map()->getComm();
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 4, sums, global_sums);
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 2, maxima, global_maxima);
    return {{static_cast<std::size_t>(global_sums[0]), global_maxima[0], global_sums[1]},
            {static_cast<std::size_t>(global_sums[2]), global_maxima[1], global_sums[3]}};
}

template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
PositivityClippingStatistics TurbulenceModel<Pack, MeshType>::clipping_statistics() const
{
    const auto fields = clipping_statistics_by_field();
    return {fields.k.count + fields.secondary.count,
        std::max(fields.k.max_correction, fields.secondary.max_correction),
        fields.k.volume_integral + fields.secondary.volume_integral};
}

/**
 * @brief Return the accepted turbulent kinetic-energy field.
 * @tparam Pack Tpetra type pack used by the model.
 * @return Accepted k field.
 * @throws std::logic_error if the model is disabled.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::turbulent_kinetic_energy() const -> const field_type&
{
    return require_state().k;
}

/**
 * @brief Return the accepted turbulent kinetic-energy gradient.
 * @tparam Pack Tpetra type pack used by the model.
 * @return Accepted gradient of k.
 * @throws std::logic_error if the model is disabled.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::turbulent_kinetic_energy_gradient() const
    -> const velocity_field_type&
{
    return require_state().k_gradient;
}

/**
 * @brief Return the accepted epsilon field for epsilon-family closures.
 * @tparam Pack Tpetra type pack used by the model.
 * @return Epsilon field, or null for disabled and omega-family models.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::dissipation_rate() const noexcept -> const field_type*
{
    return d_state && d_state->epsilon_family ? &d_state->secondary : nullptr;
}

/**
 * @brief Return the accepted omega field for omega-family closures.
 * @tparam Pack Tpetra type pack used by the model.
 * @return Omega field, or null for disabled and epsilon-family models.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::specific_dissipation_rate() const noexcept -> const field_type*
{
    return d_state && !d_state->epsilon_family ? &d_state->secondary : nullptr;
}

/**
 * @brief Return the accepted turbulent kinematic-viscosity field.
 * @tparam Pack Tpetra type pack used by the model.
 * @return Accepted eddy-viscosity field.
 * @throws std::logic_error if the model is disabled.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::turbulent_kinematic_viscosity() const -> const field_type&
{
    return require_state().nu_t;
}

/**
 * @brief Return the accepted effective dynamic-viscosity field.
 * @tparam Pack Tpetra type pack used by the model.
 * @return Molecular plus turbulent dynamic viscosity.
 * @throws std::logic_error if the model is disabled.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::effective_dynamic_viscosity() const -> const field_type&
{
    return require_state().effective_dynamic_viscosity;
}

/**
 * @brief Return the accepted effective thermal-conductivity field.
 * @tparam Pack Tpetra type pack used by the model.
 * @return Molecular plus turbulent thermal conductivity.
 * @throws std::logic_error if the model is disabled.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::effective_thermal_conductivity() const -> const field_type&
{
    return require_state().effective_thermal_conductivity;
}

template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::buoyancy_production() const noexcept
    -> const field_type*
{
    return d_state
            && d_options.buoyancy_model
               != TurbulenceBuoyancyModel::None
         ? &d_state->buoyancy_production
         : nullptr;
}

template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::turbulent_kinetic_energy_source() const noexcept
    -> const field_type*
{
    return d_state ? &d_state->k_source : nullptr;
}

template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::turbulent_kinetic_energy_sink() const noexcept
    -> const field_type*
{
    return d_state ? &d_state->k_sink : nullptr;
}

template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::secondary_source() const noexcept
    -> const field_type*
{
    return d_state ? &d_state->secondary_source : nullptr;
}

template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::secondary_sink() const noexcept
    -> const field_type*
{
    return d_state ? &d_state->secondary_sink : nullptr;
}

template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::wall_distance() const noexcept
    -> const field_type*
{
    return d_state && d_state->menter_family
         ? &d_state->wall_distance
         : nullptr;
}

/**
 * @brief Return sparse wall-face effective viscosities when available.
 * @tparam Pack Tpetra type pack used by the model.
 * @return Active wall viscosity cache, or null.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::effective_dynamic_viscosity_boundary_cache() const noexcept
    -> const boundary_cache_type*
{
    return d_state
         ? State::boundary_dynamic_viscosity(d_state->wall_evaluation)
         : nullptr;
}

/**
 * @brief Return sparse wall-face effective conductivities when available.
 * @tparam Pack Tpetra type pack used by the model.
 * @return Active wall conductivity cache, or null.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::effective_thermal_conductivity_boundary_cache() const noexcept
    -> const boundary_cache_type*
{
    return d_state
         ? State::boundary_thermal_conductivity(d_state->wall_evaluation)
         : nullptr;
}

/**
 * @brief Return the accepted maximum incident-wall y+ diagnostic.
 * @tparam Pack Tpetra type pack used by the model.
 * @return y+ field when wall treatment is active, or null.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::wall_y_plus() const noexcept -> const field_type*
{
    return d_state && d_options.wall_treatment != TurbulenceWallTreatmentType::None
         ? &d_state->wall_y_plus
         : nullptr;
}

template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::wall_y_plus_statistics() const noexcept
    -> const Arr<WallYPlusStatistics>&
{
    return d_state
         ? d_state->wall_statistics
         : d_empty_wall_y_plus_statistics;
}

/**
 * @brief Return active turbulence fields exposed for solution output.
 * @tparam Pack Tpetra type pack used by the model.
 * @return Stable name-to-field mapping, empty when disabled.
 */
template <TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::output_fields() const noexcept
    -> const std::map<std::string, const field_type*>&
{
    return d_state ? d_state->output_fields : d_empty_output_fields;
}

} // namespace SimpleFluid
