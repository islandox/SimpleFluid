/** @file Validation.cc
 * @brief Validate decoded inventories, force and transport history and physical wall constraints.
 */
#include "solvers/details/qbmm_restart/Archive.hh"

#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/LowMachSourceStage.hh"
#include "solvers/details/LowMachViscousMomentum.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting::qbmm_restart_detail
{
using low_mach_detail::effective_mixture_viscosity;
using low_mach_detail::fractions;
using low_mach_detail::LO;
using low_mach_detail::NativeSum;
using low_mach_detail::phase_mass;
void validate_restart_kinetic_diagnostics(const Solver::Options& options, const Solver::Diagnostics& statistics)
{
    check(statistics.kinetic_substeps >= 0 &&
              statistics.kinetic_substeps <= options.qbmm_model.maximum_kinetic_substeps &&
              std::isfinite(statistics.maximum_kinetic_cfl) && statistics.maximum_kinetic_cfl >= 0 &&
              statistics.maximum_kinetic_cfl <= options.qbmm_model.kinetic_cfl &&
              (statistics.kinetic_substeps > 0 ? statistics.correctors > 0 : statistics.maximum_kinetic_cfl == 0),
        "QBMM restart kinetic interval diagnostics disagree with the configured substep policy.");
}

void validate_forced_family_impulses(const Solver::Vector& acceleration, const Solver::Diagnostics& stats,
    const Solver::State& state, const std::optional<ForcedFamilyInterval>& interval)
{
    const bool advanced = stats.family_transport == QbmmModelOptions::FamilyTransport::NativeImplicit
                              ? stats.correctors > 0
                              : stats.kinetic_substeps > 0 || stats.linear_substeps > 0;
    check(stats.impulse_parts.has_value() == advanced && interval.has_value() == stats.impulse_parts.has_value(),
        "Forced QBMM impulse diagnostics disagree with interval history.");
    if (!interval)
        return;
    check(stats.source_evaluations == stats.correctors && stats.correctors >= 2,
        "Forced QBMM interval requires a source evaluation for each accepted corrector.");
    check(std::isfinite(interval->old_time) && std::isfinite(interval->time_step) && interval->time_step > 0 &&
              state.time > interval->old_time && state.time == interval->old_time + interval->time_step,
        "Forced QBMM impulse interval disagrees with the accepted clock.");

    // Reconstruct the local contribution independently from accepted species stocks. The source-stage
    // replay admits a relative endpoint discrepancy of 64 eps times the sum of both endpoint magnitudes.
    // Allow that discrepancy and the rounding of each cell impulse and the final local sum.
    detail::CompensatedSum<double> mass;
    for (const auto& cell : state.cells)
        for (const auto& phase : cell.phases)
        {
            const auto& species = phase.thermodynamics->catalog().species();
            for (size_t s = 0; s < phase.moles.size(); ++s)
                mass += phase.moles[s] * species[s].molarMass;
        }
    constexpr double eps = std::numeric_limits<double>::epsilon();
    constexpr double quantum = std::numeric_limits<double>::denorm_min();
    for (size_t axis = 0; axis < 3; ++axis)
    {
        const double g = acceleration.component(axis), body = interval->local_body.component(axis);
        const double other = interval->local_other.component(axis), external = interval->local_external.component(axis);
        const double global_body = stats.impulse_parts->body.component(axis);
        const double global_other = stats.impulse_parts->other.component(axis);
        const double global_external = stats.external_impulse.component(axis);
        check(std::isfinite(body) && std::isfinite(other) && std::isfinite(external) && std::isfinite(global_body) &&
                  std::isfinite(global_other) && std::isfinite(global_external),
            "Forced QBMM impulse diagnostics are nonfinite.");
        if (state.cells.empty())
            check(body == 0. && other == 0. && external == 0., "Empty owner has a forced QBMM impulse.");
        if (g == 0.)
        {
            check(body == 0. && global_body == 0. && other == external && global_other == global_external,
                "Forced QBMM impulse is inconsistent with an unforced component.");
            continue;
        }
        check((body == 0. || std::signbit(body) == std::signbit(g)) &&
                  (global_body == 0. || std::signbit(global_body) == std::signbit(g)),
            "Forced QBMM body impulse points against its acceleration.");
        const auto force = mass.value() * g;
        const auto body_error = std::fma(force, interval->time_step, -body);
        const double body_bound = 256 * eps * std::abs(body) + quantum * (1. + static_cast<double>(state.cells.size()));
        check(std::abs(body_error) <= body_bound,
            "Forced QBMM body impulse disagrees with the accepted material mass and interval.");

        detail::CompensatedSum<double> split_error;
        split_error += external;
        split_error += -body;
        split_error += -other;
        const double split_bound =
            eps * std::abs(body) + eps * std::abs(other) + eps * std::abs(external) + 3 * quantum;
        check(std::abs(split_error.value()) <= split_bound,
            "Forced QBMM rank-local external impulse disagrees with its body and other operands.");
    }
}

void require_uniform_forced_family_history(const Solver::Mesh& mesh, const Solver::Vector& force,
    const Solver::Diagnostics& stats, const std::optional<ForcedFamilyInterval>& interval)
{
    RestartHash hash;
    hash.vector(force);
    hash.vector(stats.external_impulse);
    hash.vector(stats.pressure_impulse);
    hash.word(stats.impulse_parts.has_value());
    if (const auto& parts = stats.impulse_parts)
    {
        hash.vector(parts->body);
        hash.vector(parts->other);
        hash.number(interval->old_time);
        hash.number(interval->time_step);
    }
    collective_detail::require_uniform_value(mesh, hash.value, "Forced QBMM restart impulse history");
    if (!interval)
        return;

    // The published totals came from three independent reductions. Normalize each component by a
    // power of two and bound the discrepancy using the sum of rank-local magnitudes. This allows
    // cancellation and different MPI summation orders without using the possibly tiny net impulse.
    std::array<double, 9> local{}, saved{}, magnitudes{}, maximum{};
    for (size_t axis = 0; axis < 3; ++axis)
    {
        local[axis] = interval->local_body.component(axis);
        local[3 + axis] = interval->local_other.component(axis);
        local[6 + axis] = interval->local_external.component(axis);
        saved[axis] = stats.impulse_parts->body.component(axis);
        saved[3 + axis] = stats.impulse_parts->other.component(axis);
        saved[6 + axis] = stats.external_impulse.component(axis);
    }
    const auto& comm = *mesh.owned_cell_map()->getComm();
    if (comm.getSize() == 1)
    {
        check(local == saved, "Forced QBMM archived impulse totals differ from their local operands.");
        return;
    }
    std::ranges::transform(local, magnitudes.begin(), [](double value) { return std::abs(value); });
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, static_cast<int>(local.size()), magnitudes.data(), maximum.data());
    std::array<int, 9> exponents{};
    std::array<double, 18> scaled_local{}, scaled_sum{};
    for (size_t k = 0; k < local.size(); ++k)
    {
        std::frexp(maximum[k], &exponents[k]);
        scaled_local[k] = std::scalbn(local[k], -exponents[k]);
        scaled_local[local.size() + k] = std::abs(scaled_local[k]);
    }
    Teuchos::reduceAll(
        comm, Teuchos::REDUCE_SUM, static_cast<int>(scaled_local.size()), scaled_local.data(), scaled_sum.data());
    for (size_t k = 0; k < local.size(); ++k)
    {
        const double reported = std::scalbn(saved[k], -exponents[k]);
        const double allowance =
            4. * comm.getSize() * std::numeric_limits<double>::epsilon() * scaled_sum[local.size() + k];
        check(std::abs(reported - scaled_sum[k]) <= allowance,
            "Forced QBMM archived impulse totals differ from their rank-local operands.");
    }
}

void require_uniform_restart_kinetic_diagnostics(const Solver::Mesh& mesh, const Solver::Diagnostics& statistics)
{
    collective_detail::require_uniform_value(mesh, statistics.kinetic_substeps, "QBMM restart kinetic substeps");
    collective_detail::require_uniform_value(mesh, statistics.maximum_kinetic_cfl, "QBMM restart maximum kinetic CFL");
}

void validate_restart_linear_diagnostics(const QbmmModelOptions& model, const Solver::Diagnostics& statistics)
{
    const auto in_gate = [](double value, double limit)
    { return std::isfinite(value) && value >= 0 && value <= limit; };
    check(statistics.linear_substeps >= 0 && statistics.linear_substeps <= model.maximum_linear_substeps &&
              statistics.linear_stages == 2 * static_cast<std::uint64_t>(statistics.linear_substeps) &&
              in_gate(statistics.maximum_linear_cfl, model.linear_cfl) &&
              in_gate(statistics.maximum_linear_stage_residual, 1.) &&
              in_gate(statistics.maximum_linear_step_residual, 1.) &&
              (statistics.linear_upstream_returned_packets == 0 ||
                  (model.linear_slope_limiter == QbmmModelOptions::LinearSlopeLimiter::TvdMc &&
                      statistics.linear_stages > 0)) &&
              (statistics.linear_substeps > 0
                      ? statistics.correctors > 0
                      : statistics.maximum_linear_cfl == 0 && statistics.maximum_linear_stage_residual == 0 &&
                            statistics.maximum_linear_step_residual == 0),
        "QBMM restart realizable linear diagnostics disagree with the configured substep policy.");
}

void require_uniform_restart_linear_diagnostics(const Solver::Mesh& mesh, const Solver::Diagnostics& statistics)
{
    collective_detail::require_uniform_value(mesh, statistics.linear_substeps, "QBMM restart linear substeps");
    collective_detail::require_uniform_value(mesh, statistics.linear_stages, "QBMM restart linear stages");
    collective_detail::require_uniform_value(
        mesh, statistics.linear_upstream_returned_packets, "QBMM restart linear upstream returns");
    collective_detail::require_uniform_value(mesh, statistics.maximum_linear_cfl, "QBMM restart maximum linear CFL");
    collective_detail::require_uniform_value(
        mesh, statistics.maximum_linear_stage_residual, "QBMM restart maximum linear stage residual");
    collective_detail::require_uniform_value(
        mesh, statistics.maximum_linear_step_residual, "QBMM restart maximum linear step residual");
}

void canonicalize_restart_kinetic_closure(
    const Solver::Options& options, const Solver::Mesh& mesh, Solver::CellState& cell)
{
    qbmm_native_law_detail::check_kinetic_closures(options, mesh, cell,
        [](const QbmmPopulationSchema& family, const QbmmQuadrature& quadrature, Solver::QbmmKineticClosure& closure)
        {
            const auto canonical = qbmm_native_law_detail::kinetic_drift_momentum(family, quadrature, closure);
            if (canonical == closure.drift_momentum)
                return;

            // Older writers accumulated these two three-product node terms in
            // extended precision. Bound the difference by their absolute
            // contributions, including cancellation between opposing slips.
            constexpr double roundoff = 16 * std::numeric_limits<double>::epsilon();
            std::array<double, 3> bound{};
            for (std::size_t i = 0; i < quadrature.active_atoms; ++i)
            {
                const auto& atom = quadrature.atoms[i];
                const double mass = atom.count * atom.mass_over_scale * family.mass_scale_kg();
                for (std::size_t axis = 0; axis < bound.size(); ++axis)
                    bound[axis] += roundoff * std::abs(mass * closure.node_velocities[i].component(axis));
            }
            for (std::size_t axis = 0; axis < bound.size(); ++axis)
            {
                const double archived = closure.drift_momentum.component(axis);
                check(std::isfinite(archived) && std::isfinite(bound[axis]) &&
                          std::abs(archived - canonical.component(axis)) <= bound[axis],
                    "Kinetic QBMM archive drift momentum disagrees with its retained node slip.");
            }
            closure.drift_momentum = canonical;
        });
}

void validate_restart_fourier_uncertainty(const Solver::Diagnostics& statistics)
{
    if (const auto value = statistics.maximum_fourier_gross_comparison_uncertainty_j)
        check(statistics.source_evaluations >= 2 && statistics.source_evaluations == statistics.correctors &&
                  std::isfinite(*value) && *value >= 0,
            "QBMM restart Fourier gross comparison uncertainty needs at least two source corrector evaluations "
            "and a finite, nonnegative value.");
}

void require_uniform_restart_fourier_uncertainty(const Solver::Mesh& mesh, const Solver::Diagnostics& statistics)
{
    const auto uncertainty = statistics.maximum_fourier_gross_comparison_uncertainty_j;
    collective_detail::require_uniform_value(
        mesh, uncertainty.value_or(-1.), "QBMM restart Fourier gross comparison uncertainty");
    if (uncertainty)
        collective_detail::require_uniform_value(
            mesh, statistics.source_evaluations, "QBMM restart Fourier source evaluation count");
}

void validate_restart_cells(const Solver::Mesh& mesh, const Solver::Options& options, Solver::State& state, bool planar,
    bool initialize_kinetic, std::span<const double> archived_volumes)
{
    constexpr double roundoff_factor = 64 * std::numeric_limits<double>::epsilon();
    const bool retained_kinetic = uses_qbmm_kinetic_transport(options.qbmm_model) && !initialize_kinetic;
    const bool physical_walls = viscous_momentum_detail::enabled(options);
    check(state.thermodynamic_pressure >= options.minimum_pressure &&
              state.thermodynamic_pressure <= options.maximum_pressure,
        "QBMM restart uniform pressure is outside the configured bracket.");
    std::vector<double> phase_volumes, phase_viscosities;
    if (planar || physical_walls || initialize_kinetic)
        phase_volumes.resize(options.phase_roles.size());
    if ((planar || physical_walls) && (qbmm_detail::active_capillarity(options) || !options.eqmom_families.empty()) &&
        !options.mixture_dynamic_viscosity)
        phase_viscosities.resize(options.phase_roles.size());
    std::vector<std::optional<QbmmCapillaryFamilyState>> capillary_states;
    if (retained_kinetic && qbmm_detail::active_capillarity(options))
        capillary_states.resize(options.phase_roles.size());
    for (size_t c = 0; c < state.cells.size(); ++c)
    {
        auto& cell = state.cells[c];
        std::ranges::fill(capillary_states, std::nullopt);
        source_stage_detail::validate_phase_numbers(cell, options.phase_roles);
        check(!retained_kinetic || cell.qbmm_kinetic_eos_volumes.size() == cell.phases.size(),
            "Kinetic QBMM restart EOS traces differ from the physical phase layout.");
        const double absolute_pressure = state.thermodynamic_pressure + cell.mechanical_pressure;
        check(std::isfinite(absolute_pressure) && absolute_pressure > 0,
            "QBMM restart absolute pressure is nonphysical.");
        double common_temperature = 0, total_volume = 0, total_mass = 0;
        for (size_t a = 0; a < cell.phases.size(); ++a)
        {
            const auto& phase = cell.phases[a];
            check(std::all_of(phase.moles.begin(), phase.moles.end(), [](double moles) { return moles >= 0; }),
                "QBMM restart contains negative species moles.");
            check(phase.absolute_pressure > 0 &&
                      std::abs(phase.absolute_pressure - absolute_pressure) <=
                          std::max(roundoff_factor, options.thermal_relative_tolerance) * absolute_pressure,
                "QBMM restart phase pressure disagrees with accepted mechanical and thermodynamic pressure.");
            const double mass = phase_mass(phase);
            check(std::isfinite(mass), "QBMM restart phase mass is unrepresentable.");
            if (mass == 0)
            {
                check(phase.internal_energy == 0 && phase.temperature == 0 &&
                          std::all_of(phase.moles.begin(), phase.moles.end(), [](double moles) { return moles == 0; }),
                    "QBMM restart contains energy, temperature or unrepresentable material in an empty phase.");
                check(!retained_kinetic || cell.qbmm_kinetic_eos_volumes[a] == 0.,
                    "An empty kinetic QBMM restart phase must have zero retained EOS volume.");
                if (!phase_volumes.empty())
                    phase_volumes[a] = 0.;
                continue;
            }
            double volume, energy, caloric;
            if (!options.eqmom_families.empty() && options.eqmom_families[a])
            {
                const auto sample = eqmom_native_detail::sample_accepted_phase(cell, options, a);
                volume = sample.volume;
                energy = sample.energy;
                caloric = sample.caloric_scale;
                if (!phase_viscosities.empty())
                    phase_viscosities[a] = sample.viscosity;
            }
            else if (qbmm_detail::active_capillary_family(options, a))
            {
                auto solved = qbmm_native_law_detail::capillary_family(
                    options, cell, a, phase.temperature, phase.absolute_pressure);
                volume = solved.total_volume_m3;
                energy = solved.total_internal_energy_J;
                caloric = std::abs(phase.temperature * solved.dtotal_internal_energy_dT);
                if (!phase_viscosities.empty())
                {
                    NativeSum viscosity;
                    for (const auto& node : std::span(solved.nodes).first(solved.active_atoms))
                        viscosity += (node.count * node.volume_m3 / volume) * node.point.dynamic_viscosity;
                    phase_viscosities[a] = viscosity.value();
                }
                if (retained_kinetic)
                    capillary_states[a].emplace(std::move(solved));
            }
            else
            {
                const auto point =
                    phase.thermodynamics->evaluate(phase.temperature, phase.absolute_pressure, fractions(phase));
                volume = mass / point.density;
                energy = mass * point.internal_energy;
                caloric = mass * phase.temperature * point.internal_energy_temperature;
                if (!phase_viscosities.empty())
                    phase_viscosities[a] = point.dynamic_viscosity;
            }
            if (retained_kinetic)
            {
                const double retained = cell.qbmm_kinetic_eos_volumes[a];
                check(std::isfinite(retained) && retained > 0 &&
                          std::abs(retained - volume) / volume <= options.volume_relative_tolerance,
                    "Kinetic QBMM restart retained volume is inconsistent with the occupied EOS state.");
            }
            const double roundoff = roundoff_factor * (std::abs(energy) + std::abs(phase.internal_energy) +
                                                          phase.absolute_pressure * volume);
            check(std::isfinite(volume) && volume > 0 && std::isfinite(energy) && std::isfinite(caloric) &&
                      std::isfinite(roundoff) &&
                      std::abs(energy - phase.internal_energy) <=
                          std::min(roundoff, 0.25 * options.conservation_relative_tolerance * caloric),
                "QBMM restart energy is inconsistent with the supplied caloric model.");
            if (options.thermal_mode == PhaseThermalMode::Equilibrium)
            {
                if (common_temperature == 0)
                    common_temperature = phase.temperature;
                check(std::abs(common_temperature - phase.temperature) <= roundoff_factor * common_temperature,
                    "QBMM restart phases do not share a common temperature.");
            }
            total_volume += volume;
            total_mass += mass;
            if (!phase_volumes.empty())
                phase_volumes[a] = volume;
        }
        const double volume = archived_volumes.empty() ? mesh.cell_volume(static_cast<LO>(c)) : archived_volumes[c];
        check(std::isfinite(total_mass) && total_mass > 0 &&
                  std::abs(total_volume - volume) <= options.volume_relative_tolerance * volume,
            "QBMM restart phase EOS volumes do not fill the receiving control volume.");
        for (size_t component = 0; component < 3; ++component)
            check(std::isfinite(total_mass * cell.velocity.component(component)),
                "QBMM restart momentum is unrepresentable.");
        if (planar || physical_walls)
            (void) effective_mixture_viscosity(options, cell.phases, phase_volumes, !physical_walls, phase_viscosities);
        if (initialize_kinetic)
            qbmm_native_law_detail::evaluate_kinetic_closure(options, mesh, cell, volume, phase_volumes,
                qbmm_native_law_detail::kinetic_location(mesh, static_cast<LO>(c)));
        if (retained_kinetic)
            qbmm_native_law_detail::validate_archived_node_slip_gates(options, cell, volume, capillary_states);
    }
}

void validate_restart_physics(const Solver::Mesh& mesh, const Solver::Options& options, Solver::State& state,
    std::span<const double> face_flux, std::optional<RestartPlanarWalls> planar, bool initialize_kinetic)
{
    qbmm_restart_detail::validate_restart_cells(mesh, options, state, planar.has_value(), initialize_kinetic);
    for (size_t f = 0; f < face_flux.size(); ++f)
    {
        check(std::isfinite(face_flux[f]), "QBMM restart face flux is nonfinite.");
        const LO face = static_cast<LO>(f);
        if (!mesh.is_geometry_exterior_face(face))
            continue;
        if (planar)
        {
            const auto area = mesh.face_area_vector(face);
            double expected = 0.;
            if (!planar->composite_sweeps.empty())
                expected = planar->composite_sweeps[f];
            else if (planar->time_step > 0. && area.component(planar->axis) > 0.)
            {
                // The outward upper cap moves along its selected axis. Reuse the native
                // represented centroid, oriented area and sweep evaluation order.
                const auto current = mesh.face_centroid(face);
                auto previous = current;
                previous.component(planar->axis) = planar->old_cap;
                expected = (current - previous).dot(area) / planar->time_step;
            }
            check(std::isfinite(expected) && face_flux[f] == expected,
                "QBMM restart exterior flux differs from the accepted planar wall sweep.");
            for (const auto& drift : state.cells[mesh.owner_cell(face)].drift_velocity)
                check(drift.dot(area) == 0., "Planar QBMM restart requires zero normal phase drift at moving walls.");
        }
        else
            check(face_flux[f] == 0., "QBMM restart face flux flows through a fixed closed wall.");
    }
}

void require_uniform_restart_wall_ledger(const Solver::Mesh& mesh, const Solver::Diagnostics& statistics)
{
    for (size_t axis = 0; axis < 3; ++axis)
        collective_detail::require_uniform_value(
            mesh, statistics.wall_viscous_impulse.component(axis), "QBMM restart viscous wall impulse");
    collective_detail::require_uniform_value(
        mesh, statistics.moving_wall_viscous_work_J, "QBMM restart viscous wall work");
}

void require_uniform_restart_wall_interval(const Solver::Mesh& mesh, const std::optional<PlanarWallInterval>& interval)
{
    collective_detail::require_uniform_value(mesh, int(interval.has_value()), "QBMM restart wall interval presence");
    if (interval)
    {
        collective_detail::require_uniform_value(
            mesh, interval->old_surface, "QBMM restart previous surface elevation");
        collective_detail::require_uniform_value(mesh, interval->time_step, "QBMM restart wall interval duration");
    }
}

void validate_planar_restart_force_interval(const Solver::Vector& force, const Solver::Diagnostics& diagnostics,
    const Solver::State& state, const std::optional<ForcedFamilyInterval>& forced,
    const std::optional<PlanarWallInterval>& wall)
{
    validate_forced_family_impulses(force, diagnostics, state, forced);
    check(forced.has_value() == wall.has_value() && (!forced || forced->time_step == wall->time_step),
        "Planar forced QBMM restart wall and impulse intervals differ.");
}

void require_uniform_restart_state(const Solver::Mesh& mesh, const Solver::State& state, std::uint64_t generation)
{
    collective_detail::require_uniform_value(mesh, state.thermodynamic_pressure, "QBMM restart pressure");
    collective_detail::require_uniform_value(mesh, state.time, "QBMM restart time");
    collective_detail::require_uniform_value(mesh, state.revision, "QBMM restart revision");
    collective_detail::require_uniform_value(mesh, generation, "QBMM restart generation");
}

} // namespace SimpleFluid::Reacting::qbmm_restart_detail
