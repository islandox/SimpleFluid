/** @file CellClosure.tcc
 * @brief Evaluate model-specific transport terms, signed buoyancy and pre-transport SAS statistics.
 */

#include "equations/CollectiveValidation.hh"
#include "equations/turbulence/details/TurbulenceState.hh"
#include <Teuchos_CommHelpers.hpp>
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
struct TurbulenceModel<Pack, MeshType>::PreparedStep::CellClosure
{
    using Vec = typename velocity_field_type::vec_type;

    /** Pre-transport SAS statistics. An empty owner contributes zero sums and the minimum sentinel. */
    struct SasMeasures
    {
        std::array<real_t, 7> sas_local_sums{}; // cells, active, capped, volume, QV, active V, capped V
        real_t sas_local_min = std::numeric_limits<real_t>::max(), sas_local_max = 0;

        void observe(const SSTSASResult& result, real_t volume)
        {
            const bool active = result.Q_applied > 0;
            sas_local_sums[0] += 1;
            sas_local_sums[1] += active;
            sas_local_sums[2] += result.time_limiter_active;
            sas_local_sums[3] += volume;
            sas_local_sums[4] += volume * result.Q_applied;
            sas_local_sums[5] += active ? volume : 0;
            sas_local_sums[6] += result.time_limiter_active ? volume : 0;
            sas_local_min = std::min(sas_local_min, result.Q_applied);
            sas_local_max = std::max(sas_local_max, result.Q_applied);
        }

        void reduce(const mesh_type& mesh, typename State::SASWorkspace& sas) const
        {
            std::array<real_t, 7> sums{};
            const auto comm = mesh.owned_cell_map()->getComm();
            Teuchos::reduceAll(*comm, Teuchos::REDUCE_SUM, 7, sas_local_sums.data(), sums.data());
            auto& stats = sas.candidate_statistics;
            Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 1, &sas_local_min, &stats.min_source);
            Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &sas_local_max, &stats.max_source);
            if (sums[0] <= 0 || sums[3] <= 0 ||
                std::any_of(sums.begin(), sums.end(), [](auto v) { return !std::isfinite(v); }))
                throw std::overflow_error(
                    "SAS global source measures require finite positive total volume and cell count.");
            stats.valid = true;
            stats.active_cell_fraction = sums[1] / sums[0];
            stats.cap_active_cell_fraction = sums[2] / sums[0];
            stats.volume_integrated_source = sums[4];
            stats.volume_mean_source = sums[4] / sums[3];
            stats.active_volume_fraction = sums[5] / sums[3];
            stats.cap_active_volume_fraction = sums[6] / sums[3];
            for (auto& field : sas.candidate_fields)
                if (field)
                    field->sync_ghosts();
        }
    };

    State& state;
    const TurbulenceModelOptions& d_options;
    const local_ordinal_type cell_lid;
    const real_t k;
    const real_t secondary;
    const real_t molecular_nu;
    real_t strain_squared{};
    real_t strain_magnitude{};
    real_t vorticity_magnitude{};
    real_t u_star{};
    real_t normalized_strain_third_invariant{};
    real_t nu_t{};
    real_t k_diffusivity{};
    real_t secondary_diffusivity{};
    real_t explicit_k_source{};
    real_t implicit_k_sink{};
    real_t explicit_secondary_source{};
    real_t implicit_secondary_sink{};
    real_t buoyancy_secondary_multiplier{};
    real_t local_buoyancy_production{};

    void compute_invariants(const auto& velocity_gradient_values)
    {
        std::array<std::array<real_t, 3>, 3> strain{};
        real_t rotation_squared{};
        for (size_t row = 0; row < 3; ++row)
        {
            for (size_t column = 0; column < 3; ++column)
            {
                const auto gij = static_cast<real_t>(velocity_gradient_values(cell_lid, row * 3 + column));
                const auto gji = static_cast<real_t>(velocity_gradient_values(cell_lid, column * 3 + row));
                const auto sij = 0.5 * (gij + gji);
                const auto wij = 0.5 * (gij - gji);
                strain[row][column] = sij;
                strain_squared += sij * sij;
                rotation_squared += wij * wij;
            }
        }
        strain_magnitude = std::sqrt(2.0 * strain_squared);
        vorticity_magnitude = std::sqrt(2.0 * rotation_squared);
        u_star = std::sqrt(strain_squared + rotation_squared);
        real_t strain_cubed_trace{};
        for (size_t i = 0; i < 3; ++i)
            for (size_t j = 0; j < 3; ++j)
                for (size_t l = 0; l < 3; ++l)
                    strain_cubed_trace += strain[i][j] * strain[j][l] * strain[l][i];
        const auto strain_denominator = std::pow(strain_squared, 1.5);
        normalized_strain_third_invariant = strain_denominator > 0.0 ? strain_cubed_trace / strain_denominator : 0.0;
    }

    void standard_epsilon(const wall_evaluation_type& wall_evaluation)
    {
        const auto& closure = std::get<StandardKEpsilonEquation>(state.closure);
        const KEpsilonState local{k, secondary};
        nu_t = closure.turbulent_kinematic_viscosity(local);
        const auto diffusion = closure.diffusivities(local, molecular_nu);
        const auto production = State::wall_production_override(wall_evaluation, cell_lid)
                                    .value_or(nu_t * strain_magnitude * strain_magnitude);
        const auto& coefficients = closure.coefficients();
        k_diffusivity = diffusion.k;
        secondary_diffusivity = diffusion.epsilon;
        explicit_k_source = production;
        implicit_k_sink = secondary / k;
        explicit_secondary_source = coefficients.c_epsilon_1 * production * secondary / k;
        implicit_secondary_sink = coefficients.c_epsilon_2 * secondary / k;
        buoyancy_secondary_multiplier = coefficients.c_epsilon_1 * secondary / k;
    }

    void rng_epsilon()
    {
        const auto& closure = std::get<RNGKEpsilonEquation>(state.closure);
        const KEpsilonState local{k, secondary};
        nu_t = closure.turbulent_kinematic_viscosity(local);
        const auto diffusion = closure.diffusivities(local, molecular_nu);
        const auto production = nu_t * strain_magnitude * strain_magnitude;
        const auto correction = closure.rng_correction(local, strain_magnitude);
        const auto& coefficients = closure.coefficients();
        k_diffusivity = diffusion.k;
        secondary_diffusivity = diffusion.epsilon;
        explicit_k_source = production;
        implicit_k_sink = secondary / k;
        explicit_secondary_source = coefficients.c_epsilon_1 * production * secondary / k + std::max(-correction, 0.0);
        implicit_secondary_sink = coefficients.c_epsilon_2 * secondary / k + std::max(correction / secondary, 0.0);
        buoyancy_secondary_multiplier = coefficients.c_epsilon_1 * secondary / k;
    }

    void realizable_epsilon(const wall_evaluation_type& wall_evaluation)
    {
        const auto& closure = std::get<RealizableKEpsilonEquation>(state.closure);
        const KEpsilonState local{k, secondary};
        const RealizableKEpsilonInvariants invariants{
            strain_magnitude, u_star, normalized_strain_third_invariant, molecular_nu};
        nu_t = closure.turbulent_kinematic_viscosity(local, invariants);
        const auto diffusion = closure.diffusivities(local, invariants);
        const auto production = State::wall_production_override(wall_evaluation, cell_lid)
                                    .value_or(nu_t * strain_magnitude * strain_magnitude);
        const auto epsilon_denominator = k + std::sqrt(molecular_nu * secondary);
        const auto& coefficients = closure.coefficients();
        k_diffusivity = diffusion.k;
        secondary_diffusivity = diffusion.epsilon;
        explicit_k_source = production;
        implicit_k_sink = secondary / k;
        explicit_secondary_source =
            closure.epsilon_production_coefficient(local, strain_magnitude) * strain_magnitude * secondary;
        implicit_secondary_sink = coefficients.c_epsilon_2 * secondary / epsilon_denominator;
        buoyancy_secondary_multiplier = 1.44 * secondary / k;
    }

    void standard_omega()
    {
        const auto& closure = std::get<StandardKOmegaEquation>(state.closure);
        const KOmegaState local{k, secondary};
        nu_t = closure.turbulent_kinematic_viscosity(local);
        const auto diffusion = closure.diffusivities(local, molecular_nu);
        const auto production = nu_t * strain_magnitude * strain_magnitude;
        const auto& coefficients = closure.coefficients();
        k_diffusivity = diffusion.k;
        secondary_diffusivity = diffusion.omega;
        explicit_k_source = production;
        implicit_k_sink = coefficients.beta_star * secondary;
        explicit_secondary_source = coefficients.gamma * production * secondary / k;
        implicit_secondary_sink = coefficients.beta * secondary;
        buoyancy_secondary_multiplier = coefficients.gamma / (nu_t + std::numeric_limits<real_t>::epsilon());
    }

    void add_sas(const SSTSASSource& sas_source, SasMeasures& measures, scalar_type time_step, const KOmegaState& local,
        const Vec& local_k_gradient, const Vec& omega_gradient, const SSTKOmegaEquation& closure,
        const auto& coefficients)
    {
        const auto owned = static_cast<size_t>(cell_lid);
        const auto lap = state.sas->laplacian.value(cell_lid);
        const auto result = sas_source.evaluate({.state = local,
            .strain_squared = 2.0 * strain_squared,
            .velocity_laplacian_magnitude = std::hypot(lap.x, lap.y, lap.z),
            .grad_k_magnitude = std::hypot(local_k_gradient.x, local_k_gradient.y, local_k_gradient.z),
            .grad_omega_magnitude = std::hypot(omega_gradient.x, omega_gradient.y, omega_gradient.z),
            .delta = state.sas->delta[owned],
            .time_step = time_step,
            .beta_star = closure.coefficients().beta_star,
            .beta = coefficients.beta,
            .gamma = coefficients.gamma,
            .kappa = closure.coefficients().kappa});
        explicit_secondary_source += result.Q_applied;
        const auto volume = state.sas->geometry.assembly_geometry().volumes[owned];
        measures.observe(result, volume);
        if (d_options.sas.diagnostics)
        {
            const auto values = result.values();
            for (size_t i = 0; i < values.size(); ++i)
                state.sas->candidate_fields[i]->set_owned_value(cell_lid, values[i]);
        }
    }

    // BSL and SST use distinct viscosity laws, followed by the same blended source split.
    void menter_terms(const auto& closure, const KOmegaState& local, const MenterKOmegaInvariants& invariants,
        const Vec& local_k_gradient, const Vec& omega_gradient, const SSTSASSource& sas_source, SasMeasures* measures,
        scalar_type time_step)
    {
        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(closure)>, BSLKOmegaEquation>)
            nu_t = closure.turbulent_kinematic_viscosity(local);
        else
            nu_t = closure.turbulent_kinematic_viscosity(local, invariants);
        const auto diffusion = closure.diffusivities(local, invariants);
        const auto production = nu_t * strain_magnitude * strain_magnitude;
        const auto f1 = closure.blending_function_1(local, invariants);
        const auto coefficients = closure.blended_coefficients(f1);
        const auto cross_diffusion = closure.cross_diffusion_source(local, invariants, f1);
        k_diffusivity = diffusion.k;
        secondary_diffusivity = diffusion.omega;
        explicit_k_source = closure.limited_production(local, production);
        implicit_k_sink = closure.coefficients().beta_star * secondary;
        explicit_secondary_source = coefficients.gamma * production / nu_t + std::max(cross_diffusion, 0.0);
        implicit_secondary_sink = coefficients.beta * secondary + std::max(-cross_diffusion / secondary, 0.0);
        buoyancy_secondary_multiplier = coefficients.gamma / (nu_t + std::numeric_limits<real_t>::epsilon());

        if constexpr (std::is_same_v<std::remove_cvref_t<decltype(closure)>, SSTKOmegaEquation>)
            if (measures)
                add_sas(
                    sas_source, *measures, time_step, local, local_k_gradient, omega_gradient, closure, coefficients);
    }

    void evaluate(const wall_evaluation_type& wall_evaluation, const auto& k_gradient_values,
        const auto& secondary_gradient_values, const auto& wall_distance_values, const SSTSASSource& sas_source,
        SasMeasures* measures, scalar_type time_step)
    {
        switch (d_options.model)
        {
            case TurbulenceModelType::StandardKEpsilon:
                return standard_epsilon(wall_evaluation);
            case TurbulenceModelType::RNGKEpsilon:
                return rng_epsilon();
            case TurbulenceModelType::RealizableKEpsilon:
                return realizable_epsilon(wall_evaluation);
            case TurbulenceModelType::StandardKOmega:
                return standard_omega();
            case TurbulenceModelType::BSLKOmega:
            case TurbulenceModelType::SSTKOmegaSAS:
            case TurbulenceModelType::SSTKOmega: {
                const KOmegaState local{k, secondary};
                const typename velocity_field_type::vec_type local_k_gradient{
                    k_gradient_values(cell_lid, 0), k_gradient_values(cell_lid, 1), k_gradient_values(cell_lid, 2)};
                const typename velocity_field_type::vec_type omega_gradient{secondary_gradient_values(cell_lid, 0),
                    secondary_gradient_values(cell_lid, 1), secondary_gradient_values(cell_lid, 2)};
                const MenterKOmegaInvariants invariants{molecular_nu,
                    static_cast<real_t>(wall_distance_values(cell_lid, 0)),
                    static_cast<real_t>(local_k_gradient.dot(omega_gradient)), vorticity_magnitude};

                if (d_options.model == TurbulenceModelType::BSLKOmega)
                    return menter_terms(std::get<BSLKOmegaEquation>(state.closure), local, invariants, local_k_gradient,
                        omega_gradient, sas_source, measures, time_step);
                return menter_terms(std::get<SSTKOmegaEquation>(state.closure), local, invariants, local_k_gradient,
                    omega_gradient, sas_source, measures, time_step);
            }
            case TurbulenceModelType::Laminar:
                throw std::logic_error("TurbulenceModel lost its active closure.");
        }
    }

    real_t buoyancy_orientation(const auto& gravity, const auto& velocity_values) const
    {
        real_t c3 = 1.0;
        if (state.epsilon_family)
        {
            const auto gravity_magnitude = std::sqrt(static_cast<real_t>(gravity.dot(gravity)));
            if (gravity_magnitude <= std::numeric_limits<real_t>::epsilon())
            {
                c3 = 0.0;
            }
            else
            {
                const typename velocity_field_type::vec_type velocity_value{
                    velocity_values(cell_lid, 0), velocity_values(cell_lid, 1), velocity_values(cell_lid, 2)};
                const auto parallel = static_cast<real_t>(velocity_value.dot(gravity)) / gravity_magnitude;
                const auto velocity_squared = static_cast<real_t>(velocity_value.dot(velocity_value));
                const auto perpendicular = std::sqrt(std::max(velocity_squared - parallel * parallel, real_t{}));
                const auto parallel_magnitude = std::abs(parallel);
                // Match OpenFOAM's incompressible
                // fv::buoyancyTurbSource.  Its Boussinesq
                // temperature source uses
                // tanh(|U_perpendicular + SMALL|
                //      / |U_parallel|), which is the
                // opposite orientation convention from the
                // compressible buoyantKEpsilon model.
                c3 = parallel_magnitude <= std::numeric_limits<real_t>::epsilon()
                         ? real_t{1}
                         : std::tanh((perpendicular + std::numeric_limits<real_t>::epsilon()) / parallel_magnitude);
            }
        }
        return c3;
    }

    void add_buoyancy(const TurbulenceBuoyancyContext<Pack, mesh_type>* buoyancy_context, scalar_type reference_density,
        const auto& buoyancy_gradient_values, const auto& velocity_values)
    {
        const typename velocity_field_type::vec_type gradient{buoyancy_gradient_values(cell_lid, 0),
            buoyancy_gradient_values(cell_lid, 1), buoyancy_gradient_values(cell_lid, 2)};
        const auto gravity = buoyancy_context->gravity;
        const auto gravity_dot_gradient = static_cast<real_t>(gravity.dot(gradient));
        const auto turbulent_thermal_diffusivity = nu_t / d_options.turbulent_prandtl_number;
        if (buoyancy_context->density_feedback_enabled)
        {
            local_buoyancy_production = -d_options.buoyancy_coefficient * turbulent_thermal_diffusivity *
                                        gravity_dot_gradient / static_cast<real_t>(reference_density);
        }
        else
        {
            // OpenFOAM's incompressible
            // fv::buoyancyTurbSource defines
            // B = beta*alphat*(grad(T) & g), then inserts
            // it with `eqn -= Sp(B/k, k)`.  In this
            // transport assembly, positive values are
            // explicit production and negative values are
            // implicit sinks, so the equivalent signed
            // source is -B.
            local_buoyancy_production = -d_options.buoyancy_coefficient *
                                        static_cast<real_t>(buoyancy_context->thermal_expansion) *
                                        turbulent_thermal_diffusivity * gravity_dot_gradient;
        }

        const auto c3 = buoyancy_orientation(gravity, velocity_values);
        const auto secondary_buoyancy = buoyancy_secondary_multiplier * c3 * local_buoyancy_production;
        if (local_buoyancy_production >= 0.0)
        {
            explicit_k_source += local_buoyancy_production;
        }
        else
        {
            implicit_k_sink += -local_buoyancy_production / k;
        }
        if (secondary_buoyancy >= 0.0)
        {
            explicit_secondary_source += secondary_buoyancy;
        }
        else
        {
            implicit_secondary_sink += -secondary_buoyancy / secondary;
        }
    }

    void validate() const
    {
        const real_t values[] = {nu_t, k_diffusivity, secondary_diffusivity, explicit_k_source, implicit_k_sink,
            explicit_secondary_source, implicit_secondary_sink, local_buoyancy_production};
        for (const auto value : values)
        {
            if (!std::isfinite(value))
            {
                throw std::runtime_error("Turbulence closure produced a non-finite value.");
            }
        }
        if (nu_t < 0.0 || k_diffusivity < 0.0 || secondary_diffusivity < 0.0 || explicit_k_source < 0.0 ||
            implicit_k_sink < 0.0 || explicit_secondary_source < 0.0 || implicit_secondary_sink < 0.0)
        {
            throw std::runtime_error("Turbulence closure produced a negative source, sink, "
                                     "or transport coefficient.");
        }
    }
};

template<TpetraTypePack Pack, SimpleFluid::MeshType MeshType>
void TurbulenceModel<Pack, MeshType>::PreparedStep::evaluate_closure(const field_type& k_field,
    const field_type& secondary_field, const velocity_field_type& k_gradient,
    const velocity_field_type& secondary_gradient, const typename State::wall_evaluation_type& wall_evaluation,
    bool assemble_sas)
{
    auto& state = model.require_state();
    const auto& d_mesh = model.d_mesh;
    const auto& d_options = model.d_options;
    const auto& velocity = inputs.velocity;
    const auto& material = inputs.material;
    const auto reference_density = inputs.reference_density;
    const auto time_step = inputs.time_step;
    const auto* buoyancy_context = inputs.buoyancy_context;
    const auto direct_buoyancy = d_options.buoyancy_model == TurbulenceBuoyancyModel::OpenFOAMBoussinesq;
    typename CellClosure::SasMeasures measures;
    const SSTSASSource sas_source(d_options.sas);

    collective_detail::collective_local_validation(*d_mesh, "Turbulence closure evaluation",
        [&]
        {
            const auto k_values = k_field.owned_read_view();
            const auto secondary_values = secondary_field.owned_read_view();
            const auto molecular_viscosity_values = material.dynamic_viscosity.owned_read_view();
            const auto velocity_gradient_values = state.candidate_velocity_gradient.owned_read_view();
            const auto k_gradient_values = k_gradient.owned_read_view();
            const auto secondary_gradient_values = secondary_gradient.owned_read_view();
            const auto wall_distance_values = state.wall_distance.owned_read_view();
            const auto buoyancy_gradient_values = state.buoyancy_gradient.owned_read_view();
            const auto velocity_values = velocity.owned_read_view();

            auto turbulent_viscosity_values = state.candidate_nu_t.owned_write_view();
            auto k_diffusivity_values = state.k_diffusivity.owned_write_view();
            auto secondary_diffusivity_values = state.secondary_diffusivity.owned_write_view();
            auto k_source_values = state.candidate_k_source.owned_write_view();
            auto k_sink_values = state.candidate_k_sink.owned_write_view();
            auto secondary_source_values = state.candidate_secondary_source.owned_write_view();
            auto secondary_sink_values = state.candidate_secondary_sink.owned_write_view();
            auto buoyancy_production_values = state.candidate_buoyancy_production.owned_write_view();
            for (size_t owned = 0; owned < d_mesh->num_owned_cells(); ++owned)
            {
                const auto cell_lid = static_cast<local_ordinal_type>(owned);
                const auto k = static_cast<real_t>(k_values(cell_lid, 0));
                const auto secondary = static_cast<real_t>(secondary_values(cell_lid, 0));
                const auto molecular_viscosity = static_cast<real_t>(molecular_viscosity_values(cell_lid, 0));
                if (!std::isfinite(molecular_viscosity) || molecular_viscosity < 0.0)
                {
                    throw std::invalid_argument("TurbulenceModel requires finite non-negative molecular "
                                                "viscosity.");
                }
                const auto molecular_nu = molecular_viscosity / static_cast<real_t>(reference_density);

                CellClosure cell{state, d_options, cell_lid, k, secondary, molecular_nu};
                cell.compute_invariants(velocity_gradient_values);
                cell.evaluate(wall_evaluation, k_gradient_values, secondary_gradient_values, wall_distance_values,
                    sas_source, state.sas && assemble_sas ? &measures : nullptr, time_step);
                if (direct_buoyancy)
                    cell.add_buoyancy(buoyancy_context, reference_density, buoyancy_gradient_values, velocity_values);
                cell.validate();

                turbulent_viscosity_values(cell_lid, 0) = static_cast<scalar_type>(cell.nu_t);
                k_diffusivity_values(cell_lid, 0) = static_cast<scalar_type>(cell.k_diffusivity);
                secondary_diffusivity_values(cell_lid, 0) = static_cast<scalar_type>(cell.secondary_diffusivity);
                k_source_values(cell_lid, 0) = static_cast<scalar_type>(cell.explicit_k_source);
                k_sink_values(cell_lid, 0) = static_cast<scalar_type>(cell.implicit_k_sink);
                secondary_source_values(cell_lid, 0) = static_cast<scalar_type>(cell.explicit_secondary_source);
                secondary_sink_values(cell_lid, 0) = static_cast<scalar_type>(cell.implicit_secondary_sink);
                buoyancy_production_values(cell_lid, 0) = static_cast<scalar_type>(cell.local_buoyancy_production);
            }
        });
    state.candidate_nu_t.sync_ghosts();
    state.k_diffusivity.sync_ghosts();
    state.secondary_diffusivity.sync_ghosts();
    state.candidate_buoyancy_production.sync_ghosts();

    if (state.sas && assemble_sas)
        measures.reduce(*d_mesh, *state.sas);
}

} // namespace SimpleFluid
