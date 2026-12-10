/** @file LowMachVesselThermal.cc
 * @brief Hidden Low-Mach wall-energy integration and ThermalStepParticipant transaction support.
 */
#include "solvers/details/LowMachVesselThermal.hh"

#include "solvers/SafeguardedAitken.hh"
#include "solvers/details/LowMachEqmomNativeThermal.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <Teuchos_CommHelpers.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting::vessel_thermal_detail
{
namespace
{
using low_mach_detail::check;
using low_mach_detail::LO;
using low_mach_detail::NativeSum;
using low_mach_detail::ScalarField;

[[nodiscard]] double common_cell_temperature(
    const LowMachMixtureSolver::CellState& cell, std::size_t recipient_phase, bool require_positive)
{
    double chosen = 0.0;
    bool found = false;
    if (recipient_phase < cell.phases.size() && low_mach_detail::phase_mass(cell.phases[recipient_phase]) > 0.0)
    {
        chosen = cell.phases[recipient_phase].temperature;
        found = true;
    }
    if (!found)
    {
        for (const auto& phase : cell.phases)
            if (low_mach_detail::phase_mass(phase) > 0.0)
            {
                chosen = phase.temperature;
                found = true;
                break;
            }
    }
    if (!found)
    {
        for (const auto& phase : cell.phases)
            if (phase.temperature > 0.0)
                return phase.temperature;
        return 0.0;
    }
    if (require_positive)
        check(std::isfinite(chosen) && chosen > 0.0,
            "Vessel-thermal equilibrium cell requires a finite positive temperature.");
    return chosen;
}

[[nodiscard]] ScalarField make_temperature_field(const SP<const LowMachMixtureSolver::Mesh>& mesh,
    const LowMachMixtureSolver::State& state, std::size_t recipient_phase, const char* name,
    std::vector<double>* owned_out = nullptr)
{
    ScalarField field(mesh, name);
    const std::size_t nc = state.cells.size();
    if (owned_out)
        owned_out->resize(nc);
    collective_detail::collective_local_validation(*mesh, name,
        [&]
        {
            for (std::size_t c = 0; c < nc; ++c)
            {
                const double t = common_cell_temperature(state.cells[c], recipient_phase, true);
                if (owned_out)
                    (*owned_out)[c] = t;
                field.set_owned_value(static_cast<LO>(c), t);
            }
        });
    field.sync_ghosts();
    return field;
}

[[nodiscard]] std::pair<double, double> cell_temperature_bounds(
    const LowMachMixtureSolver::CellState& cell, const LowMachMixtureSolver::Options& options)
{
    double lo = 0.0;
    double hi = std::numeric_limits<double>::infinity();
    bool occupied = false;
    for (std::size_t a = 0; a < cell.phases.size(); ++a)
    {
        const auto& phase = cell.phases[a];
        if (low_mach_detail::phase_mass(phase) <= 0.0)
            continue;
        occupied = true;
        const auto bounds = eqmom_native_detail::pressure_temperature_bounds(options, phase, a);
        lo = std::max(lo, bounds.minimum_temperature);
        hi = std::min(hi, bounds.maximum_temperature);
    }
    check(!occupied || (std::isfinite(lo) && std::isfinite(hi) && lo <= hi),
        "Equilibrium cell has an empty common EOS temperature interval.");
    return {lo, hi};
}

[[nodiscard]] double cell_heat_capacity(
    const LowMachMixtureSolver::CellState& cell, const LowMachMixtureSolver::Options& options)
{
    NativeSum sum;
    for (std::size_t a = 0; a < cell.phases.size(); ++a)
    {
        const auto& phase = cell.phases[a];
        const double mass = low_mach_detail::phase_mass(phase);
        if (mass <= 0.0)
            continue;
        const double temperature = phase.temperature;
        const double pressure = phase.absolute_pressure;
        if (!(std::isfinite(temperature) && temperature > 0.0 && std::isfinite(pressure) && pressure > 0.0))
            continue;
        if (eqmom_native_detail::active_capillary_family(options, a) ||
            qbmm_detail::active_capillary_family(options, a))
        {
            const double capacity = eqmom_native_detail::sample_accepted_phase(cell, options, a).enthalpy_temperature;
            if (capacity > 0.0)
                sum += capacity;
            continue;
        }
        const auto point = phase.thermodynamics->evaluate(temperature, pressure, low_mach_detail::fractions(phase));
        const double rho = std::max(point.density, 1.0e-30);
        const double cp = point.internal_energy_temperature - pressure * point.density_temperature / (rho * rho);
        if (std::isfinite(cp) && cp > 0.0)
            sum += mass * cp;
    }
    return sum.value();
}

void write_cell_equilibrium_temperature(
    LowMachMixtureSolver::CellState& cell, std::size_t recipient_phase, double temperature)
{
    for (std::size_t a = 0; a < cell.phases.size(); ++a)
    {
        auto& phase = cell.phases[a];
        if (a == recipient_phase || low_mach_detail::phase_mass(phase) > 0.0 || phase.temperature > 0.0)
            phase.temperature = temperature;
    }
}
} // namespace

struct Transaction::AitkenHolder
{
    SimpleFluid::SafeguardedAitken filter;
    explicit AitkenHolder(double min_relaxation)
        : filter(SimpleFluid::SafeguardedAitkenOptions{.initial_relaxation = 1.0,
              .fallback_relaxation = std::max(0.5, min_relaxation),
              .minimum_relaxation = min_relaxation,
              .maximum_relaxation = 1.0,
              .maximum_residual_growth = 2.0})
    {
    }
};

std::string validate_uniform_signature(
    const LowMachMixtureSolver::Mesh& mesh, const Participant& participant, std::string_view context)
{
    std::string signature;
    collective_detail::collective_local_validation(mesh, std::string(context) + " participant signature",
        [&]
        {
            signature = participant.configuration_signature();
            check(signature.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
                "ThermalStepParticipant configuration signature exceeds MPI message limit.");
        });
    collective_detail::require_uniform_value(mesh, signature.size(), std::string(context) + " signature length");
    std::string rank_zero_signature(signature.size(), '\0');
    if (!signature.empty())
    {
        if (mesh.owned_cell_map()->getComm()->getRank() == 0)
            rank_zero_signature = signature;
        Teuchos::broadcast(*mesh.owned_cell_map()->getComm(), 0, static_cast<int>(rank_zero_signature.size()),
            rank_zero_signature.data());
    }
    collective_detail::collective_local_validation(mesh, std::string(context) + " signature consistency",
        [&]
        {
            check(rank_zero_signature == signature,
                "ThermalStepParticipant configuration signature differs across MPI ranks.");
        });
    return signature;
}

Transaction::Transaction(SP<Participant> participant, std::size_t recipient_phase, double interval_start_s,
    double time_step_s, std::string expected_signature, SP<const Participant::State> substep_baseline,
    double minimum_relaxation)
    : d_participant(std::move(participant)), d_recipient_phase(recipient_phase), d_interval_start_s(interval_start_s),
      d_time_step_s(time_step_s), d_expected_signature(std::move(expected_signature)),
      d_substep_baseline(std::move(substep_baseline)), d_minimum_relaxation(minimum_relaxation),
      d_aitken(std::make_unique<AitkenHolder>(minimum_relaxation))
{
}

Transaction::~Transaction() = default;

void Transaction::begin_flow_preview(const LowMachMixtureSolver::Mesh& mesh,
    const LowMachMixtureSolver::Options& options, const LowMachMixtureSolver::State& accepted)
{
    const std::size_t nc = accepted.cells.size();
    double local_recipient_mass = 0.0;
    collective_detail::collective_local_validation(mesh, "Vessel thermal mode and recipient capability",
        [&]
        {
            check(bool(d_participant) && bool(d_substep_baseline),
                "Vessel thermal transaction is missing its live participant or substep baseline.");
            check(options.thermal_mode == PhaseThermalMode::Equilibrium,
                "Phase 4 vessel thermal coupling requires PhaseThermalMode::Equilibrium.");
            check(d_recipient_phase < options.phase_roles.size() &&
                      options.phase_roles[d_recipient_phase].role == LowMachMixtureSolver::PhaseRole::BulkLiquid,
                "Vessel thermal recipient phase must designate a PhaseRole::BulkLiquid phase.");
            for (const auto& cell : accepted.cells)
                local_recipient_mass += low_mach_detail::phase_mass(cell.phases[d_recipient_phase]);
        });
    const std::string signature = validate_uniform_signature(mesh, *d_participant, "Vessel thermal flow preview");
    collective_detail::collective_local_validation(mesh, "Vessel thermal signature match",
        [&]
        {
            check(signature == d_expected_signature,
                "ThermalStepParticipant configuration signature changed during preview.");
        });
    double global_recipient_mass = 0.0;
    Teuchos::reduceAll(
        *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_recipient_mass, &global_recipient_mass);
    collective_detail::collective_local_validation(mesh, "Vessel thermal recipient occupancy",
        [&]
        {
            check(std::isfinite(global_recipient_mass) && global_recipient_mass > 0.0,
                "Vessel thermal coupling requires an occupied liquid thermal recipient phase.");
        });

    d_has_previous_guess = false;
    d_has_nonzero_flux = false;
    d_evaluations = 0;
    d_last_residual = 0.0;
    d_current_guess_T.assign(nc, 0.0);
    d_current_cell_power.assign(nc, 0.0);
    d_previous_guess_T.assign(nc, 0.0);
    d_previous_cell_power.assign(nc, 0.0);
    d_wall_conductances.assign(nc, 0.0);
    d_active_boundary_cell.assign(nc, 0);
    d_next_cell_temperature.assign(nc, 0.0);
    d_current_face_receipts.clear();
    d_local_outward_energy_j = 0.0;
    d_global_outward_energy_j = 0.0;
    d_aitken->filter.reset();
}

void Transaction::evaluate_trial_flux(const SP<const LowMachMixtureSolver::Mesh>& mesh_sp,
    const LowMachMixtureSolver::Options& options, const LowMachMixtureSolver::State& thermodynamic_guess,
    const LowMachMixtureSolver::State& trial_state, std::span<const std::vector<double>> advected_volumes,
    std::vector<double>& cell_wall_heat_added_j)
{
    const auto& mesh = *mesh_sp;
    const std::size_t nc = trial_state.cells.size();
    check(options.thermal_mode == PhaseThermalMode::Equilibrium,
        "Vessel thermal trial requires PhaseThermalMode::Equilibrium.");

    restore_substep_baseline(mesh);
    const std::string signature = validate_uniform_signature(mesh, *d_participant, "Vessel thermal trial");
    collective_detail::collective_local_validation(mesh, "Vessel thermal signature lock",
        [&]
        {
            check(signature == d_expected_signature,
                "ThermalStepParticipant configuration signature changed within preview.");
        });

    ScalarField candidate_T = make_temperature_field(
        mesh_sp, thermodynamic_guess, d_recipient_phase, "vessel_thermal_candidate_temperature", &d_current_guess_T);

    SP<const BoundaryCache> cache;
    d_has_trial_mutation = true;
    collective_detail::collective_local_validation(mesh, "Vessel thermal participant preview_trial",
        [&] { cache = d_participant->preview_trial(mesh_sp, candidate_T); });

    cell_wall_heat_added_j.assign(nc, 0.0);
    d_current_cell_power.assign(nc, 0.0);
    d_active_boundary_cell.assign(nc, 0);
    d_current_face_receipts.clear();
    d_local_outward_energy_j = 0.0;
    d_has_nonzero_flux = false;

    std::vector<detail::binary64::Sum> cell_outward_energy(nc);
    detail::binary64::Sum total_outward_energy;
    int local_nonzero_flux = 0;

    collective_detail::collective_local_validation(mesh, "Vessel thermal boundary flux validation and integration",
        [&]
        {
            check(bool(cache), "ThermalStepParticipant::preview_trial returned a null boundary cache.");
            check(bool(cache->mesh) && cache->mesh.get() == mesh_sp.get(),
                "ThermalStepParticipant boundary flux cache mesh identity does not match the current trial mesh.");

            std::vector<int> sorted_batches;
            sorted_batches.reserve(cache->value.size());
            for (const auto& [batch_id, fluxes] : cache->value)
            {
                const auto batch_it = mesh.boundary_batches().find(batch_id);
                check(batch_it != mesh.boundary_batches().end() && fluxes.size() == batch_it->second.face_lids.size(),
                    "ThermalStepParticipant returned an unknown or mis-sized boundary batch.");
                for (std::size_t k = 0; k < fluxes.size(); ++k)
                {
                    const LO face = batch_it->second.face_lids[k];
                    check(face >= 0 && static_cast<std::size_t>(face) < mesh.num_faces() &&
                              mesh.is_geometry_exterior_face(face),
                        "ThermalStepParticipant boundary flux batch contains an interior or invalid face.");
                    check(std::isfinite(fluxes[k]), "ThermalStepParticipant returned a nonfinite boundary heat flux.");
                    if (fluxes[k] != 0.0)
                        local_nonzero_flux = 1;
                }
                sorted_batches.push_back(batch_id);
            }
            std::ranges::sort(sorted_batches);

            for (const int batch_id : sorted_batches)
            {
                const auto& batch = mesh.boundary_batches().at(batch_id);
                const auto& fluxes = cache->value.at(batch_id);
                for (std::size_t k = 0; k < batch.face_lids.size(); ++k)
                {
                    const LO face = batch.face_lids[k];
                    if (!mesh.is_owned_face(face))
                        continue;
                    const LO owner = mesh.owner_cell(face);
                    check(owner >= 0 && static_cast<std::size_t>(owner) < nc && mesh.is_owned_cell(owner),
                        "Owned exterior wall face owner cell is out of range or non-owned.");

                    const double q = fluxes[k];
                    const double area = mesh.face_area(face);
                    check(
                        std::isfinite(area) && area >= 0.0, "Vessel thermal boundary face has an invalid trial area.");
                    if (area == 0.0 && q != 0.0)
                        check(false, "Zero-area wall face cannot carry nonzero heat flux.");

                    const std::size_t c = static_cast<std::size_t>(owner);
                    if (area > 0.0)
                        d_active_boundary_cell[c] = 1;

                    if (q != 0.0)
                    {
                        const double recipient_mass =
                            low_mach_detail::phase_mass(trial_state.cells[c].phases[d_recipient_phase]);
                        const double recipient_volume = advected_volumes[c][d_recipient_phase];
                        check(recipient_mass > 0.0 && recipient_volume > 0.0,
                            "Dry thermal recipient phase cannot absorb nonzero boundary heat flux.");
                    }

                    const auto qf_terms = detail::binary64::product_terms({d_time_step_s, area, q});
                    for (const double part : qf_terms.components())
                    {
                        cell_outward_energy[c] += part;
                        total_outward_energy += part;
                    }
                    d_current_cell_power[c] += area * q;
                    d_current_face_receipts.push_back({batch_id, static_cast<std::size_t>(face),
                        static_cast<std::uint64_t>(mesh.face_global_id(face)), c,
                        static_cast<std::uint64_t>(mesh.cell_global_id(owner)), area, q, qf_terms.value()});
                }
            }

            for (std::size_t c = 0; c < nc; ++c)
                cell_wall_heat_added_j[c] = -cell_outward_energy[c].value();
            d_local_outward_energy_j = total_outward_energy.value();
        });
    int global_nonzero_flux = 0;
    Teuchos::reduceAll(
        *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_nonzero_flux, &global_nonzero_flux);
    d_has_nonzero_flux = (global_nonzero_flux != 0);
    ++d_evaluations;
}

double Transaction::evaluate_residual(const SP<const LowMachMixtureSolver::Mesh>& mesh,
    const LowMachMixtureSolver::Options&, const LowMachMixtureSolver::State& trial_state)
{
    ScalarField recovered_T =
        make_temperature_field(mesh, trial_state, d_recipient_phase, "vessel_thermal_recovered_temperature");
    double local_residual = 0.0;
    collective_detail::collective_local_validation(*mesh, "Vessel thermal participant residual",
        [&]
        {
            local_residual = d_participant->residual(recovered_T);
            check(std::isfinite(local_residual) && local_residual >= 0.0,
                "ThermalStepParticipant::residual returned an invalid residual.");
        });
    double global_residual = 0.0;
    Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local_residual, &global_residual);
    d_last_residual = global_residual;
    return global_residual;
}

void Transaction::prepare_next_guess(const LowMachMixtureSolver::Mesh& mesh,
    const LowMachMixtureSolver::Options& options, const LowMachMixtureSolver::State& current_guess_state,
    const LowMachMixtureSolver::State& recovered_state)
{
    const std::size_t nc = recovered_state.cells.size();
    std::vector<double> raw_delta(nc, 0.0);
    std::vector<double> weights(nc, 0.0);
    std::vector<double> T_guess(nc, 0.0);
    std::vector<double> T_min(nc, 0.0);
    std::vector<double> T_max(nc, 0.0);

    collective_detail::collective_local_validation(mesh, "Vessel thermal corrector guess step",
        [&]
        {
            for (std::size_t c = 0; c < nc; ++c)
            {
                const double tg = common_cell_temperature(current_guess_state.cells[c], d_recipient_phase, false);
                const double tr = common_cell_temperature(recovered_state.cells[c], d_recipient_phase, false);
                T_guess[c] = tg;
                const auto [lo, hi] = cell_temperature_bounds(recovered_state.cells[c], options);
                T_min[c] = lo;
                T_max[c] = hi;
                if (!(tg > 0.0 && tr > 0.0))
                    continue;

                const double diff = tr - tg;
                if (d_has_previous_guess && d_active_boundary_cell[c])
                {
                    const double dTg = d_current_guess_T[c] - d_previous_guess_T[c];
                    const double scale = 1.0e-12 * std::max(1.0, std::abs(d_current_guess_T[c]));
                    if (std::abs(dTg) > scale)
                    {
                        const double dP = d_current_cell_power[c] - d_previous_cell_power[c];
                        const double slope = dP / dTg;
                        if (std::isfinite(slope))
                            d_wall_conductances[c] = std::max(0.0, slope);
                    }
                }

                const double capacity = cell_heat_capacity(recovered_state.cells[c], options);
                if (!d_has_previous_guess)
                {
                    if (std::abs(diff) > 0.5)
                        raw_delta[c] = std::copysign(std::min(0.1 * std::abs(diff), 1.0), diff);
                    else
                        raw_delta[c] = diff;
                    weights[c] = 0.0;
                }
                else
                {
                    const double denom = capacity + d_time_step_s * d_wall_conductances[c];
                    raw_delta[c] =
                        (capacity > 0.0 && std::isfinite(denom) && denom > 0.0) ? (capacity * diff / denom) : diff;
                    weights[c] = std::max(1.0e-30, capacity > 0.0 ? capacity : mesh.cell_volume(static_cast<LO>(c)));
                }
            }
        });

    double relaxation = 1.0;
    if (d_has_previous_guess)
    {
        SimpleFluid::SafeguardedAitken::Products local{};
        collective_detail::collective_local_validation(
            mesh, "Vessel thermal Aitken preparation", [&] { local = d_aitken->filter.prepare(raw_delta, weights); });
        SimpleFluid::SafeguardedAitken::Products global{};
        Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, static_cast<int>(local.size()),
            local.data(), global.data());
        relaxation = d_aitken->filter.finish(global);
    }

    d_next_cell_temperature.assign(nc, 0.0);
    collective_detail::collective_local_validation(mesh, "Vessel thermal EOS clamp",
        [&]
        {
            for (std::size_t c = 0; c < nc; ++c)
            {
                if (!(T_guess[c] > 0.0))
                    continue;
                double next_T = std::fma(relaxation, raw_delta[c], T_guess[c]);
                if (T_max[c] > T_min[c])
                {
                    if (next_T <= T_min[c])
                        next_T = std::nextafter(T_min[c], T_max[c]);
                    if (next_T >= T_max[c])
                        next_T = std::nextafter(T_max[c], T_min[c]);
                    next_T = std::clamp(next_T, T_min[c], T_max[c]);
                }
                d_next_cell_temperature[c] = next_T;
            }
        });

    d_previous_guess_T = d_current_guess_T;
    d_previous_cell_power = d_current_cell_power;
    d_has_previous_guess = true;
}

void Transaction::apply_standalone_guess_updates(const LowMachMixtureSolver::Mesh&,
    const LowMachMixtureSolver::Options&, LowMachMixtureSolver::State& next_guess_state,
    std::span<const unsigned char> updated_by_fourier)
{
    if (!d_has_nonzero_flux && std::ranges::all_of(d_wall_conductances, [](double g) { return g == 0.0; }))
        return;
    for (std::size_t c = 0; c < next_guess_state.cells.size(); ++c)
    {
        if (!updated_by_fourier.empty() && updated_by_fourier[c])
            continue;
        if (d_next_cell_temperature[c] > 0.0)
            write_cell_equilibrium_temperature(
                next_guess_state.cells[c], d_recipient_phase, d_next_cell_temperature[c]);
    }
}

std::pair<std::shared_ptr<const Candidate>, LowMachMixtureSolver::VesselThermalReceipt>
Transaction::capture_converged_result(const LowMachMixtureSolver::Mesh& mesh, std::uint64_t geometry_epoch)
{
    double global_outward = 0.0;
    Teuchos::reduceAll(
        *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &d_local_outward_energy_j, &global_outward);
    d_global_outward_energy_j = global_outward;

    SP<const Participant::State> candidate_state;
    collective_detail::collective_local_validation(mesh, "Vessel thermal candidate state capture",
        [&]
        {
            candidate_state = d_participant->capture_state();
            check(bool(candidate_state), "ThermalStepParticipant::capture_state returned null on convergence.");
        });

    auto candidate = std::make_shared<Candidate>();
    candidate->state = std::move(candidate_state);

    LowMachMixtureSolver::VesselThermalReceipt receipt;
    receipt.configuration_signature = d_expected_signature;
    receipt.recipient_phase = d_recipient_phase;
    receipt.interval_start_s = d_interval_start_s;
    receipt.time_step_s = d_time_step_s;
    receipt.geometry_epoch = geometry_epoch;
    receipt.evaluations = d_evaluations;
    receipt.maximum_residual = d_last_residual;
    receipt.outward_energy_j = global_outward;
    receipt.fluid_heat_added_j = -global_outward;
    receipt.face_receipts = d_current_face_receipts;
    return {std::move(candidate), std::move(receipt)};
}

void Transaction::restore_substep_baseline(const LowMachMixtureSolver::Mesh& mesh)
{
    if (!d_has_trial_mutation)
        return;
    collective_detail::collective_local_validation(
        mesh, "Vessel thermal restore substep baseline", [&] { d_participant->restore_state(*d_substep_baseline); });
    d_has_trial_mutation = false;
}
} // namespace SimpleFluid::Reacting::vessel_thermal_detail
