/** @file TurbulenceState.tcc
 * @brief Allocate model fields and manage wall evaluation, candidate staging and publication.
 */

#include "equations/CollectiveValidation.hh"
#include "equations/turbulence/details/TurbulenceState.hh"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

namespace SimpleFluid
{

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::State::SASWorkspace::checked_geometry(const mesh_type& mesh)
    -> FVM::TransportGeometryCache<mesh_type>
{
    std::optional<FVM::TransportGeometryCache<mesh_type>> result;
    collective_detail::collective_local_validation(mesh, "SAS geometry cache",
        [&]
        {
            result.emplace(mesh);
            for (const auto volume : result->assembly_geometry().volumes)
                turbulence_detail::require_positive(volume, "SAS cell volume");
        });
    return std::move(*result);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
TurbulenceModel<Pack, MeshType>::State::SASWorkspace::SASWorkspace(
    SP<const mesh_type> mesh, const SSTSASOptions& options, const VectorBoundaryConditionMap& velocity_conditions)
    : geometry(checked_geometry(*mesh)), laplacian(mesh, "sas_velocity_laplacian"), delta(mesh->num_owned_cells())
{
    const SSTSASSource source(options);
    collective_detail::collective_local_validation(*mesh, "SAS filter geometry",
        [&]
        {
            for (size_t i = 0; i < delta.size(); ++i)
                delta[i] = source.filter_width(geometry.assembly_geometry().volumes[i]);
            if (std::any_of(velocity_conditions.begin(), velocity_conditions.end(),
                    [](const auto& entry) { return entry.second.type == BoundaryConditionType::Slip; }))
            {
                const auto locations = geometry.boundary_locations();
                slip_gradient =
                    std::make_unique<turbulence_detail::GradientCache<Pack, mesh_type>>(std::in_place_index<0>, mesh,
                        [mesh, locations, velocity_conditions](local_ordinal_type face, local_ordinal_type cell)
                        {
                            const auto& location = locations.at(face);
                            const auto found = velocity_conditions.find(mesh->boundary_batch_name(location.batch_id));
                            if (found != velocity_conditions.end() && found->second.type == BoundaryConditionType::Slip)
                                return mesh->face_normal_outward(face, cell) *
                                       FVM::detail::boundary_normal_distance(*mesh, face, cell);
                            return mesh->face_centroid(face) - mesh->cell_centroid(cell);
                        });
            }
        });
    if (options.diagnostics)
        for (size_t i = 0; i < names.size(); ++i)
        {
            fields[i] = std::make_unique<field_type>(mesh, scalar_type{}, names[i]);
            candidate_fields[i] = std::make_unique<field_type>(mesh, scalar_type{}, names[i]);
        }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
template<class Visitor>
void TurbulenceModel<Pack, MeshType>::State::visit_accepted_fields(Visitor&& visitor)
{
    for (auto* field :
        {&k, &secondary, &nu_t, &effective_dynamic_viscosity, &effective_thermal_conductivity, &buoyancy_production,
            &wall_distance, &wall_y_plus, &k_source, &k_sink, &secondary_source, &secondary_sink})
        visitor(*field);
    for (auto* field : {&wall_velocity, &k_gradient, &secondary_gradient})
        visitor(*field);
    visitor(velocity_gradient);
    if (sas)
        for (auto& field : sas->fields)
            if (field)
                visitor(*field);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
TurbulenceModel<Pack, MeshType>::State::State(SP<const mesh_type> mesh,
    const TurbulenceBoundaryConditionSet& boundary_conditions,
    const VectorBoundaryConditionMap& velocity_boundary_conditions, const TurbulenceModelOptions& options)
    : epsilon_family(options.model == TurbulenceModelType::StandardKEpsilon ||
                     options.model == TurbulenceModelType::RNGKEpsilon ||
                     options.model == TurbulenceModelType::RealizableKEpsilon),
      menter_family(options.model == TurbulenceModelType::BSLKOmega || is_sst_model(options.model)),
      wall_boundary_names(options.wall_options.boundary_names), closure(make_closure(options)),
      wall_treatment(make_wall_treatment(mesh, options, velocity_boundary_conditions)),
      gradient_cache(turbulence_detail::make_gradient_cache<Pack>(mesh, options.gradient_scheme)),
      k(mesh, static_cast<scalar_type>(options.initial_turbulent_kinetic_energy), "k"),
      secondary(mesh,
          static_cast<scalar_type>(
              epsilon_family ? options.initial_dissipation_rate : options.initial_specific_dissipation_rate),
          epsilon_family ? "epsilon" : "omega"),
      candidate_k(mesh, static_cast<scalar_type>(options.initial_turbulent_kinetic_energy), "k_candidate"),
      candidate_secondary(mesh,
          static_cast<scalar_type>(
              epsilon_family ? options.initial_dissipation_rate : options.initial_specific_dissipation_rate),
          "turbulence_secondary_candidate"),
      nu_t(mesh, "nu_t"), candidate_nu_t(mesh, "nu_t_candidate"), effective_dynamic_viscosity(mesh, "mu_eff"),
      candidate_effective_dynamic_viscosity(mesh, "mu_eff_candidate"),
      effective_thermal_conductivity(mesh, "lambda_eff"),
      candidate_effective_thermal_conductivity(mesh, "lambda_eff_candidate"),
      k_diffusivity(mesh, "k_effective_diffusivity"),
      secondary_diffusivity(mesh, "turbulence_secondary_effective_diffusivity"), k_source(mesh, "k_explicit_source"),
      k_sink(mesh, "k_implicit_sink"), secondary_source(mesh, "turbulence_secondary_explicit_source"),
      secondary_sink(mesh, "turbulence_secondary_implicit_sink"),
      candidate_k_source(mesh, "candidate_k_explicit_source"), candidate_k_sink(mesh, "candidate_k_implicit_sink"),
      candidate_secondary_source(mesh, "candidate_secondary_explicit_source"),
      candidate_secondary_sink(mesh, "candidate_secondary_implicit_sink"),
      buoyancy_production(mesh, scalar_type{}, "buoyancy_production"),
      candidate_buoyancy_production(mesh, scalar_type{}, "buoyancy_production_candidate"),
      wall_distance(mesh, static_cast<scalar_type>(options.initial_wall_distance.value_or(1.0)), "wall_distance"),
      wall_y_plus(mesh, scalar_type{}, "wall_y_plus"),
      candidate_wall_y_plus(mesh, scalar_type{}, "wall_y_plus_candidate"),
      wall_velocity(mesh, "turbulence_wall_velocity"),
      candidate_wall_velocity(mesh, "turbulence_wall_velocity_candidate"), velocity_gradient(mesh, "velocity_gradient"),
      candidate_velocity_gradient(mesh, "velocity_gradient_candidate"),
      buoyancy_gradient(mesh, "turbulence_buoyancy_gradient"), k_gradient(mesh, "k_gradient"),
      secondary_gradient(mesh, "turbulence_secondary_gradient"), candidate_k_gradient(mesh, "k_candidate_gradient"),
      candidate_secondary_gradient(mesh, "turbulence_secondary_candidate_gradient"),
      k_equation(mesh, boundary_conditions.turbulent_kinetic_energy),
      secondary_equation(
          mesh, epsilon_family ? boundary_conditions.dissipation_rate : boundary_conditions.specific_dissipation_rate)
{
    if (options.model == TurbulenceModelType::SSTKOmegaSAS && options.sas.enabled)
        sas = std::make_unique<SASWorkspace>(mesh, options.sas, velocity_boundary_conditions);
    const auto initial_k = options.initial_turbulent_kinetic_energy;
    const auto initial_secondary =
        epsilon_family ? options.initial_dissipation_rate : options.initial_specific_dissipation_rate;
    real_t initial_nu_t{};
    switch (options.model)
    {
        case TurbulenceModelType::StandardKEpsilon:
            initial_nu_t = std::get<StandardKEpsilonEquation>(closure).turbulent_kinematic_viscosity(
                {initial_k, initial_secondary});
            break;
        case TurbulenceModelType::RNGKEpsilon:
            initial_nu_t =
                std::get<RNGKEpsilonEquation>(closure).turbulent_kinematic_viscosity({initial_k, initial_secondary});
            break;
        case TurbulenceModelType::RealizableKEpsilon:
            initial_nu_t = std::get<RealizableKEpsilonEquation>(closure).turbulent_kinematic_viscosity(
                {initial_k, initial_secondary}, {});
            break;
        case TurbulenceModelType::StandardKOmega:
            initial_nu_t =
                std::get<StandardKOmegaEquation>(closure).turbulent_kinematic_viscosity({initial_k, initial_secondary});
            break;
        case TurbulenceModelType::BSLKOmega:
            initial_nu_t =
                std::get<BSLKOmegaEquation>(closure).turbulent_kinematic_viscosity({initial_k, initial_secondary});
            break;
        case TurbulenceModelType::SSTKOmegaSAS:
        case TurbulenceModelType::SSTKOmega:
            initial_nu_t = std::get<SSTKOmegaEquation>(closure).turbulent_kinematic_viscosity(
                {initial_k, initial_secondary}, {0.0, options.initial_wall_distance.value_or(1.0), 0.0, 0.0});
            break;
        case TurbulenceModelType::Laminar:
            throw std::logic_error("Laminar mode cannot allocate turbulence state.");
    }
    nu_t.put_scalar(static_cast<scalar_type>(initial_nu_t));
    candidate_nu_t.put_scalar(static_cast<scalar_type>(initial_nu_t));

    output_fields = {{"k", &k}, {epsilon_family ? "epsilon" : "omega", &secondary}, {"nu_t", &nu_t},
        {"mu_eff", &effective_dynamic_viscosity}, {"lambda_eff", &effective_thermal_conductivity}};
    if (sas && options.sas.diagnostics)
        for (size_t i = 0; i < SASWorkspace::names.size(); ++i)
            output_fields.emplace(SASWorkspace::names[i], sas->fields[i].get());
    if (options.wall_treatment != TurbulenceWallTreatmentType::None)
    {
        output_fields.emplace("wall_y_plus", &wall_y_plus);
    }
    if (menter_family)
    {
        output_fields.emplace("wall_distance", &wall_distance);
    }
    if (options.buoyancy_model != TurbulenceBuoyancyModel::None)
    {
        output_fields.emplace("buoyancy_production", &buoyancy_production);
    }
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::State::make_closure(const TurbulenceModelOptions& options) -> closure_type
{
    switch (options.model)
    {
        case TurbulenceModelType::StandardKEpsilon: {
            auto coefficients = StandardKEpsilonEquation::Coefficients{};
            if (options.wall_treatment == TurbulenceWallTreatmentType::StandardHighReKEpsilon ||
                options.wall_treatment == TurbulenceWallTreatmentType::ResolvedLowReKEpsilon)
            {
                coefficients.c_mu = options.wall_options.c_mu;
            }
            return StandardKEpsilonEquation{coefficients};
        }
        case TurbulenceModelType::RNGKEpsilon:
            return RNGKEpsilonEquation{};
        case TurbulenceModelType::RealizableKEpsilon:
            return RealizableKEpsilonEquation{};
        case TurbulenceModelType::StandardKOmega:
            return StandardKOmegaEquation{};
        case TurbulenceModelType::BSLKOmega:
            return BSLKOmegaEquation{};
        case TurbulenceModelType::SSTKOmegaSAS:
        case TurbulenceModelType::SSTKOmega: {
            auto coefficients = SSTKOmegaEquation::Coefficients{};
            if (options.wall_treatment == TurbulenceWallTreatmentType::ResolvedLowReSST)
            {
                coefficients.beta_1 = options.wall_options.sst_beta_1;
                coefficients.kappa = options.wall_options.kappa;
            }
            return SSTKOmegaEquation{coefficients};
        }
        case TurbulenceModelType::Laminar:
            break;
    }
    throw std::logic_error("Laminar mode does not have a turbulence closure.");
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::State::make_wall_treatment(const SP<const mesh_type>& mesh,
    const TurbulenceModelOptions& options, const VectorBoundaryConditionMap& velocity_boundary_conditions)
    -> wall_treatment_type
{
    switch (options.wall_treatment)
    {
        case TurbulenceWallTreatmentType::None:
            return std::monostate{};
        case TurbulenceWallTreatmentType::ResolvedLowReSST:
            return resolved_sst_wall_type(mesh, options.wall_options, velocity_boundary_conditions);
        case TurbulenceWallTreatmentType::StandardHighReKEpsilon:
            return high_re_wall_type(mesh, options.wall_options, velocity_boundary_conditions);
        case TurbulenceWallTreatmentType::ResolvedLowReKEpsilon:
            return resolved_k_epsilon_wall_type(mesh, options.wall_options, velocity_boundary_conditions);
    }
    throw std::logic_error("Unknown turbulence wall-treatment type.");
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::State::evaluate_wall(const field_type& k_field,
    const velocity_field_type& velocity, const velocity_boundary_cache_type& velocity_boundary_cache,
    const material_type& material, scalar_type reference_density, scalar_type turbulent_prandtl_number,
    const wall_evaluation_type* accepted_evaluation) const -> wall_evaluation_type
{
    wall_evaluation_type result;
    std::visit(
        [&](const auto& treatment)
        {
            using treatment_type = std::remove_cvref_t<decltype(treatment)>;
            if constexpr (!std::is_same_v<treatment_type, std::monostate>)
            {
                using evaluation_type = typename treatment_type::Evaluation;
                const auto* accepted =
                    accepted_evaluation != nullptr ? std::get_if<evaluation_type>(accepted_evaluation) : nullptr;
                result = treatment.evaluate(k_field, velocity, velocity_boundary_cache, material, reference_density,
                    turbulent_prandtl_number, accepted);
            }
        },
        wall_treatment);
    return result;
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::State::wall_boundary_condition(const wall_evaluation_type& evaluation,
    int batch_id, size_t in_batch_id, bool k_field) -> std::optional<BoundaryCondition>
{
    return std::visit(
        [&](const auto& values) -> std::optional<BoundaryCondition>
        {
            using evaluation_type = std::remove_cvref_t<decltype(values)>;
            if constexpr (std::is_same_v<evaluation_type, std::monostate>)
            {
                return std::nullopt;
            }
            else
            {
                if (!values.contains_face(batch_id, in_batch_id))
                {
                    return std::nullopt;
                }
                const auto& face = values.face(batch_id, in_batch_id);
                return k_field ? face.turbulent_kinetic_energy : face.secondary;
            }
        },
        evaluation);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::State::wall_secondary_constraint(
    const wall_evaluation_type& evaluation, local_ordinal_type cell_lid) -> std::optional<scalar_type>
{
    return std::visit(
        [&](const auto& values) -> std::optional<scalar_type>
        {
            using evaluation_type = std::remove_cvref_t<decltype(values)>;
            if constexpr (std::is_same_v<evaluation_type, std::monostate>)
                return std::nullopt;
            else
                return values.secondary_constraint(cell_lid);
        },
        evaluation);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::State::wall_production_override(
    const wall_evaluation_type& evaluation, local_ordinal_type cell_lid) -> std::optional<scalar_type>
{
    return std::visit(
        [&](const auto& values) -> std::optional<scalar_type>
        {
            using evaluation_type = std::remove_cvref_t<decltype(values)>;
            if constexpr (std::is_same_v<evaluation_type, std::monostate>)
                return std::nullopt;
            else
                return values.production_override(cell_lid);
        },
        evaluation);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::State::boundary_dynamic_viscosity(const wall_evaluation_type& evaluation) noexcept
    -> const boundary_cache_type*
{
    return std::visit(
        [](const auto& values) -> const boundary_cache_type*
        {
            using evaluation_type = std::remove_cvref_t<decltype(values)>;
            if constexpr (std::is_same_v<evaluation_type, std::monostate>)
                return nullptr;
            else
                return &values.boundary_dynamic_viscosity();
        },
        evaluation);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::State::boundary_thermal_conductivity(
    const wall_evaluation_type& evaluation) noexcept -> const boundary_cache_type*
{
    return std::visit(
        [](const auto& values) -> const boundary_cache_type*
        {
            using evaluation_type = std::remove_cvref_t<decltype(values)>;
            if constexpr (std::is_same_v<evaluation_type, std::monostate>)
                return nullptr;
            else
                return &values.boundary_thermal_conductivity();
        },
        evaluation);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::State::boundary_scalar_diffusivity(
    const wall_evaluation_type& evaluation) noexcept -> const boundary_cache_type*
{
    return std::visit(
        [](const auto& values) -> const boundary_cache_type*
        {
            using evaluation_type = std::remove_cvref_t<decltype(values)>;
            if constexpr (std::is_same_v<evaluation_type, std::monostate>)
                return nullptr;
            else
                return &values.boundary_scalar_diffusivity();
        },
        evaluation);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
auto TurbulenceModel<Pack, MeshType>::State::stage_wall_publication(wall_evaluation_type evaluation)
    -> wall_publication_type
{
    WallYPlusSamplesByPatch local_samples;
    Arr<WallYPlusStatistics> statistics;
    if (!wall_boundary_names.empty())
    {
        std::visit(
            [&](const auto& values)
            {
                using evaluation_type = std::remove_cvref_t<decltype(values)>;
                if constexpr (!std::is_same_v<evaluation_type, std::monostate>)
                {
                    for (const auto& [batch_id, batch] : wall_y_plus.mesh().boundary_batches())
                    {
                        const auto& name = wall_y_plus.mesh().boundary_batch_name(batch_id);
                        if (std::find(wall_boundary_names.begin(), wall_boundary_names.end(), name) ==
                            wall_boundary_names.end())
                        {
                            continue;
                        }
                        auto& samples = local_samples[name];
                        for (size_t in_batch_id = 0; in_batch_id < batch.face_lids.size(); ++in_batch_id)
                        {
                            const auto face_lid = batch.face_lids[in_batch_id];
                            if (!wall_y_plus.mesh().is_owned_face(face_lid) ||
                                !values.contains_face(batch_id, in_batch_id))
                            {
                                continue;
                            }
                            samples.push_back({static_cast<real_t>(values.face(batch_id, in_batch_id).y_plus),
                                wall_y_plus.mesh().face_area(face_lid)});
                        }
                    }
                }
            },
            evaluation);
        statistics = reduce_wall_y_plus_statistics(*wall_y_plus.mesh().owned_cell_map()->getComm(),
            std::span<const std::string>{wall_boundary_names}, local_samples);
    }
    {
        auto candidate_values = candidate_wall_y_plus.owned_write_view();
        for (size_t owned = 0; owned < candidate_wall_y_plus.num_owned_cells(); ++owned)
        {
            const auto cell_lid = static_cast<local_ordinal_type>(owned);
            candidate_values(cell_lid, 0) = std::visit(
                [&](const auto& values) -> scalar_type
                {
                    using evaluation_type = std::remove_cvref_t<decltype(values)>;
                    if constexpr (std::is_same_v<evaluation_type, std::monostate>)
                        return scalar_type{};
                    else
                        return values.cell_y_plus(cell_lid).value_or(scalar_type{});
                },
                evaluation);
        }
    }
    candidate_wall_y_plus.sync_ghosts();
    return {std::move(evaluation), std::move(statistics)};
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
template<class Field>
void TurbulenceModel<Pack, MeshType>::State::publish_synced_field(Field& accepted, const Field& candidate) noexcept
{
    accepted.owned_data().update(scalar_type{1}, candidate.owned_data(), scalar_type{0});
    accepted.overlap_data().update(scalar_type{1}, candidate.overlap_data(), scalar_type{0});
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceModel<Pack, MeshType>::State::publish_wall_publication(wall_publication_type publication) noexcept
{
    publish_synced_field(wall_y_plus, candidate_wall_y_plus);
    wall_statistics = std::move(publication.statistics);
    wall_evaluation = std::move(publication.evaluation);
}

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceModel<Pack, MeshType>::State::publish_sources()
{
    for (const auto& [accepted, candidate] : {std::pair{&k_source, &candidate_k_source},
             std::pair{&k_sink, &candidate_k_sink}, std::pair{&secondary_source, &candidate_secondary_source},
             std::pair{&secondary_sink, &candidate_secondary_sink}})
        accepted->owned_data().update(scalar_type{1}, candidate->owned_data(), scalar_type{});
}

} // namespace SimpleFluid
