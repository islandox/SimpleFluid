/** @file LowMachPressureClosure.cc
 * @brief Intersect phase bounds, discover a caloric seed and recover the uniform thermodynamic pressure.
 */

#include "solvers/details/LowMachPressureClosure.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/details/PressureConditionedThermalResolution.hh"
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <numeric>
#include <optional>
#include <span>
#include <vector>

namespace SimpleFluid::Reacting
{
using low_mach_detail::CaloricRangeError;
using low_mach_detail::check;
using low_mach_detail::LO;
using low_mach_detail::phase_mass;
using low_mach_detail::recover_enthalpy;

double LowMachMixtureSolver::Implementation::PressureClosure::constrain_pressure()
{
    double local_domain_volume = 0;
    double local_lower = flow.options.minimum_pressure, local_upper = flow.options.maximum_pressure;
    collective_detail::collective_local_validation(mesh, "Low-Mach pressure validity interval",
        [&]
        {
            if (!has_fourier_stages || (!thermal_batch && !sectional_thermal))
                conditioned_temperature_resolution.clear();
            else if (conditioned_temperature_resolution.empty() && nc != 0)
                conditioned_temperature_resolution.assign(nc, std::vector<double>(np));
            const auto mechanical = flow.mechanical_pressure.local_read_view();
            // The family mask is common to all cells. Overwrite every
            // selected bound before passing the row to the thermal law.
            std::vector<std::optional<ThermodynamicBounds>> frozen_bounds;
            if (thermal_batch && sectional_thermal && nc != 0)
                frozen_bounds.resize(np);
            for (size_t c = 0; c < nc; ++c)
            {
                local_domain_volume += mesh.cell_volume(static_cast<LO>(c));
                trial.cells[c].mechanical_pressure = mechanical(c, 0);
                if (thermal_batch)
                {
                    if (sectional_thermal)
                    {
                        for (std::size_t a = 0; a < np; ++a)
                            if (flow.options.eqmom_families[a])
                                frozen_bounds[a] = eqmom_native_detail::pressure_temperature_bounds(
                                    flow.options, trial.cells[c].phases[a], a);
                    }
                    const auto domain = conditioned_thermal_detail::pressure_bounds_with_frozen_phases(
                        thermal_batch->cells[c], trial.cells[c].phases, frozen_bounds);
                    local_lower = std::max(local_lower, domain.lower - trial.cells[c].mechanical_pressure);
                    local_upper = std::min(local_upper, domain.upper - trial.cells[c].mechanical_pressure);
                }
                for (size_t a = 0; a < np; ++a)
                {
                    const auto& phase = trial.cells[c].phases[a];
                    if (phase_mass(phase) > 0 ||
                        (eqmom_sources && std::ranges::any_of(eqmom_sources->pre_eqmom_moles[c][a],
                                              [](double moles) { return moles > 0; })))
                    {
                        const auto bounds =
                            sectional_thermal ? eqmom_native_detail::pressure_temperature_bounds(flow.options, phase, a)
                                              : phase.thermodynamics->bounds();
                        const double minimum =
                            !sectional_thermal && qbmm_detail::active_capillary_family(flow.options, a)
                                ? 0.
                                : bounds.minimum_pressure;
                        local_lower = std::max(local_lower, minimum - trial.cells[c].mechanical_pressure);
                        local_upper =
                            std::min(local_upper, bounds.maximum_pressure - trial.cells[c].mechanical_pressure);
                    }
                }
            }
        });
    const std::array local{local_lower, -local_upper};
    std::array<double, 2> interval;
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 2, local.data(), interval.data());
    lower = interval[0];
    upper = -interval[1];
    check(std::isfinite(lower) && std::isfinite(upper) && lower <= upper,
        "Low-Mach phases have no common supplied pressure interval.");

    return local_domain_volume;
}

CaloricPressureInterval LowMachMixtureSolver::Implementation::PressureClosure::search_interval(
    const std::exception_ptr& initial_error, std::vector<unsigned char>& supplied_certification)
{
    double local_cert_lower = lower, local_cert_upper = upper;
    double local_search_lower = lower, local_search_upper = upper;
    int local_empty = 0;
    collective_detail::collective_local_validation(mesh, "Local caloric domain discovery",
        [&]
        {
            supplied_certification.assign(nc, 0);
            for (size_t c = 0; c < nc; ++c)
            {
                std::vector<double> offsets(np, trial.cells[c].mechanical_pressure);
                const CaloricPressureQuery query{
                    trial.cells[c].phases, adv_volumes[c], offsets, {lower, upper}, flow.options.thermal_mode};
                // Composite anchors/partial h are NOT certified affine by the final EOS kind/capability.
                auto domain = thermal_batch || capillary || sectional_thermal ? CaloricPressureDomain{}
                                                                              : exact_caloric_pressure_domain(query);
                bool supplied = false;
                if (thermal_batch && !sectional_thermal && thermal_batch->configuration->caloric_domain)
                {
                    const ConditionedCaloricQuery whole{thermal_batch->cells[c], trial.cells[c].phases,
                        caloric_energy_target[c], adv_volumes[c], {lower, upper}, trial.cells[c].mechanical_pressure,
                        flow.options.thermal_mode};
                    domain = thermal_batch->configuration->caloric_domain->evaluate(whole);
                    supplied = true;
                }
                if (!thermal_batch && !capillary && !sectional_thermal &&
                    domain.knowledge == CaloricDomainKnowledge::Unresolved && flow.options.caloric_domain_provider)
                {
                    // MPI-free supplied hook, fenced before global interval work.
                    domain = flow.options.caloric_domain_provider->evaluate(query);
                    supplied = true;
                }
                check(domain.knowledge == CaloricDomainKnowledge::CertifiedConnected ||
                          domain.knowledge == CaloricDomainKnowledge::CertifiedEmpty ||
                          domain.knowledge == CaloricDomainKnowledge::Unresolved,
                    "Invalid supplied caloric domain knowledge.");
                if (domain.knowledge == CaloricDomainKnowledge::CertifiedEmpty)
                {
                    check(!domain.interval, "A certified empty caloric domain cannot carry an interval.");
                    local_empty = 1;
                    continue;
                }
                check(domain.knowledge != CaloricDomainKnowledge::CertifiedConnected || domain.interval.has_value(),
                    "A connected caloric certificate requires an interval.");
                if (!domain.interval)
                    continue;
                const auto interval = *domain.interval;
                check(std::isfinite(interval.lower) && std::isfinite(interval.upper) && interval.lower >= lower &&
                          interval.upper <= upper && interval.lower <= interval.upper,
                    "Supplied caloric interval is outside query bounds.");
                local_search_lower = std::max(local_search_lower, interval.lower);
                local_search_upper = std::min(local_search_upper, interval.upper);
                if (domain.knowledge == CaloricDomainKnowledge::CertifiedConnected)
                {
                    local_cert_lower = std::max(local_cert_lower, interval.lower);
                    local_cert_upper = std::min(local_cert_upper, interval.upper);
                    supplied_certification[c] = supplied ? 1 : 0;
                }
            }
        });
    int certified_empty = 0;
    double cert_lower = 0, cert_upper = 0, search_lower = 0, search_upper = 0;
    const auto comm = mesh.owned_cell_map()->getComm();
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &local_empty, &certified_empty);
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &local_cert_lower, &cert_lower);
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 1, &local_cert_upper, &cert_upper);
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, 1, &local_search_lower, &search_lower);
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 1, &local_search_upper, &search_upper);
    if (certified_empty || cert_lower > cert_upper)
    {
        // Preserve the actual initial caloric error on its originating
        // rank; peers receive the ordinary collective error context.
        collective_detail::collective_local_validation(mesh, "Initial caloric domain certified empty",
            [&]
            {
                if (initial_error)
                    std::rethrow_exception(initial_error);
            });
        throw CaloricRangeError("Initial caloric domain certified empty without a retained range error.");
    }
    lower = cert_lower;
    upper = cert_upper;
    if (search_lower > search_upper)
        throw CaloricDomainUnresolved("Supplied uncertified caloric search brackets have no common interval.");

    return {search_lower, search_upper};
}

bool LowMachMixtureSolver::Implementation::PressureClosure::evaluate_seed(
    double candidate, const std::vector<unsigned char>& supplied_certification)
{
    int local_outside = 0;
    collective_detail::collective_local_validation(mesh, "Caloric seed evaluation",
        [&]
        {
            for (size_t c = 0; c < nc; ++c)
                try
                {
                    thermal[c] = recover_enthalpy(trial.cells[c], adv_volumes[c], candidate, flow.options,
                        forced_explicit_family, thermal_batch ? &thermal_batch->cells[c] : nullptr,
                        caloric_energy_target[c], {},
                        capillary ? std::span(capillary_seeds[c]) : std::span<qbmm_capillary_detail::PressureSeeds>{},
                        eqmom_sources, c);
                }
                catch (const CaloricRangeError&)
                {
                    check(!supplied_certification[c],
                        "Supplied connected caloric certificate contradicts actual EOS recovery.");
                    local_outside = 1;
                }
        });
    int outside = 0;
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_outside, &outside);

    return !outside;
}

// Discovery is entered only for an initial caloric range failure. Never replay a provider's source callback here.
double LowMachMixtureSolver::Implementation::PressureClosure::discover_seed(const std::exception_ptr& initial_error)
{
    std::vector<unsigned char> supplied_certification;
    const auto [search_lower, search_upper] = search_interval(initial_error, supplied_certification);
    std::vector<CaloricPressureInterval> pending;
    collective_detail::collective_local_validation(
        mesh, "Caloric seed-search preparation", [&] { pending.push_back({search_lower, search_upper}); });
    for (int attempt = 0; attempt < flow.options.maximum_caloric_seed_evaluations; ++attempt)
    {
        double candidate = 0;
        int candidate_available = 1;
        collective_detail::collective_local_validation(mesh, "Caloric seed candidate",
            [&]
            {
                if (attempt == 1)
                {
                    candidate = search_lower;
                    return;
                }
                if (attempt == 2)
                {
                    candidate = search_upper;
                    return;
                }
                if (pending.empty())
                {
                    candidate_available = 0;
                    return;
                }
                const auto next = std::max_element(pending.begin(), pending.end(),
                    [](const auto& a, const auto& b) { return a.upper - a.lower < b.upper - b.lower; });
                const auto interval = *next;
                pending.erase(next);
                candidate = std::midpoint(interval.lower, interval.upper);
                if (candidate != interval.lower && candidate != interval.upper)
                {
                    pending.push_back({interval.lower, candidate});
                    pending.push_back({candidate, interval.upper});
                }
            });
        if (!candidate_available)
            break;

        if (evaluate_seed(candidate, supplied_certification))
            return candidate;
    }
    // Finite samples cannot rule out a narrow/disconnected branch.
    throw CaloricDomainUnresolved("Initial caloric domain unresolved within the bounded seed-search budget.");
}

void LowMachMixtureSolver::Implementation::PressureClosure::solve(double pressure_guess)
{
    const double local_domain_volume = constrain_pressure();
    double p0 = vented ? vented->ambient_pressure : std::clamp(pressure_guess, lower, upper);
    check(!vented || (p0 >= lower && p0 <= upper), "Ambient top pressure is outside the trial EOS domain.");
    double last_feasible_pressure = p0;
    bool have_feasible_pressure = false;
    bool saw_positive = false, saw_negative = false;
    for (int pressure_iteration = 0;; ++pressure_iteration)
    {
        double local_volume = 0, local_derivative = 0;
        int local_outside_caloric_range = 0;
        std::exception_ptr local_caloric_error;
        collective_detail::collective_local_validation(mesh, "Low-Mach p0 caloric closure",
            [&]
            {
                for (size_t c = 0; c < nc; ++c)
                {
                    try
                    {
                        thermal[c] =
                            recover_enthalpy(trial.cells[c], adv_volumes[c], p0, flow.options, forced_explicit_family,
                                thermal_batch ? &thermal_batch->cells[c] : nullptr, caloric_energy_target[c],
                                conditioned_temperature_resolution.empty() ? std::span<double>{}
                                                                           : conditioned_temperature_resolution[c],
                                capillary ? std::span(capillary_seeds[c])
                                          : std::span<qbmm_capillary_detail::PressureSeeds>{},
                                eqmom_sources, c, vented && vented->coupled);
                        local_volume += thermal[c].volume;
                        local_derivative += thermal[c].derivative;
                    }
                    catch (const CaloricRangeError&)
                    {
                        // Only this known validity-range condition is a
                        // search signal. Provider/derivative errors escape.
                        local_outside_caloric_range = 1;
                        if (!local_caloric_error)
                            local_caloric_error = std::current_exception();
                    }
                }
            });
        int outside_caloric_range = 0;
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_outside_caloric_range,
            &outside_caloric_range);
        if (outside_caloric_range)
        {
            if (vented)
                collective_detail::collective_local_validation(mesh, "Vented ambient caloric state",
                    [&]
                    {
                        if (local_caloric_error)
                            std::rethrow_exception(local_caloric_error);
                    });
            if (!have_feasible_pressure)
            {
                p0 = discover_seed(local_caloric_error);
                continue;
            }
            check(pressure_iteration < flow.options.maximum_pressure_iterations,
                "Low-Mach caloric pressure backtracking did not converge.");
            const double next = std::midpoint(p0, last_feasible_pressure);
            check(
                next != p0 && next != last_feasible_pressure, "Low-Mach caloric pressure interval cannot be resolved.");
            p0 = next;
            continue;
        }
        last_feasible_pressure = p0;
        have_feasible_pressure = true;
        // Reduce only complete caloric sweeps. Backtracking and discovery
        // above cannot consume a partial volume or pressure derivative.
        const std::array local{local_domain_volume, local_volume, local_derivative};
        std::array<double, 3> global;
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 3, local.data(), global.data());
        const auto [domain_volume, total_volume, derivative] = global;
        const double residual = total_volume - domain_volume;
        if (vented)
        {
            result.vented_surface =
                VentedSurfaceDiagnostics{.mesh_volume_m3 = domain_volume, .volume_residual_m3 = residual};
            vented_volume_ratio = total_volume / domain_volume;
            break;
        }
        if (std::abs(residual) <= std::min(flow.options.volume_relative_tolerance * domain_volume,
                                      0.1 * flow.options.continuity_tolerance * dt))
            break;
        check(pressure_iteration < flow.options.maximum_pressure_iterations,
            "Uniform low-Mach pressure closure did not converge.");
        check(std::isfinite(derivative) && derivative < 0, "Low-Mach mixture has unstable pressure susceptibility.");
        if (residual > 0)
        {
            saw_positive = true;
            lower = std::max(lower, p0);
        }
        else if (residual < 0)
        {
            saw_negative = true;
            upper = std::min(upper, p0);
        }
        double next = p0 - residual / derivative;
        if (!std::isfinite(next) || next <= lower || next >= upper)
            next = std::midpoint(lower, upper);
        if (next == p0 && saw_positive && saw_negative &&
            std::abs(residual) <= flow.options.volume_relative_tolerance * domain_volume)
            break;
        check(next != p0 && next >= lower && next <= upper,
            "Low-Mach bounded pressure interval cannot resolve physical volume closure.");
        p0 = next;
    }
    trial.thermodynamic_pressure = p0;
}
} // namespace SimpleFluid::Reacting
