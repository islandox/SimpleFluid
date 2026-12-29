/** @file LowMachCarrierTransport.cc
 * @brief Native Low-Mach scalar, QBMM block and unbound carrier transport.
 */
#include "solvers/details/LowMachCarrierTransport.hh"

#include "FVM/ALEControlVolumeState.hh"
#include "FVM/TransportSystemFactory.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/details/LinearSolveTiming.hh"
#include "solvers/details/LowMachEqmomNative.hh"
#include "solvers/details/LowMachHeightTiming.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include "solvers/details/LowMachQbmmState.hh"
#include "solvers/details/LowMachQbmmTransport.hh"
#include "solvers/details/LowMachTransportConsistency.hh"
#include "utils/details/FloatingPointMode.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace low_mach_detail
{
/** Resolve the default identity exactly once so every rank sees the same carrier key. */
FVM::CarrierId resolved_carrier_identity(const Solver::PhaseRoleDescriptor& role, std::size_t phase_index)
{
    switch (role.role)
    {
        case Solver::PhaseRole::BulkLiquid:
            return FVM::CarrierId{FVM::CarrierKind::Liquid,
                role.identity.empty() ? "liquid_" + std::to_string(phase_index) : role.identity};
        case Solver::PhaseRole::BulkGas:
            return FVM::CarrierId{FVM::CarrierKind::BulkGas,
                role.identity.empty() ? "bulk_gas_" + std::to_string(phase_index) : role.identity};
        case Solver::PhaseRole::DispersedGas:
            return FVM::CarrierId{FVM::CarrierKind::Population, role.identity};
    }
    throw std::logic_error("Unknown Low-Mach phase role in carrier identity resolution.");
}

} // namespace low_mach_detail

namespace
{
using low_mach_detail::check;
using low_mach_detail::FaceField;
using low_mach_detail::fractions;
using low_mach_detail::LO;
using low_mach_detail::phase_mass;
using low_mach_detail::ScalarField;
using low_mach_detail::Solver;
} // namespace

FVM::TransportSystem<Solver::Pack> LowMachMixtureSolver::Implementation::assemble_phase_transport(
    const FaceField& phase_flux, double dt, const FVM::ALEControlVolumeState* ale)
{
    using Factory = FVM::TransportSystemFactory<Pack, Mesh>;
    return Factory::assemble(typename Factory::WeightedScalarTerms{.history = {old_scalar, dt},
                                 .face_fluxes = phase_flux,
                                 .coefficients = {unit, unit, zero},
                                 .sources = {.source = [](LO) { return 0.0; }}},
        typename Factory::WeightedScalarBoundary{
            .condition = [](int, size_t) { return BoundaryCondition{BoundaryConditionType::Neumann, 0}; },
            .value = [](int, size_t) { return 0.0; }},
        typename Factory::WeightedScalarOptions{.discretization = {.time = FVM::ScalarTimeScheme::BackwardEuler,
                                                    .convection = FVM::ScalarConvectionScheme::Upwind},
            .correction = {FVM::NonOrthogonalTreatment::Implicit, nullptr}},
        typename Factory::WeightedScalarContext{.geometry_cache = &momentum_driver.d_geometry, .ale = ale});
}

std::vector<Solver::QbmmFaceFlux> LowMachMixtureSolver::Implementation::transport_qbmm(const State& previous,
    State& candidate, size_t phase, const FaceField& phase_flux, double dt, Diagnostics& statistics,
    const FVM::ALEControlVolumeState* ale)
{
    const size_t species = eos[phase]->catalog().species().size(), cells = previous.cells.size();
    std::vector<std::vector<double>> old_amount, amount;
    collective_detail::collective_local_validation(*mesh, "Native QBMM block assembly input",
        [&]
        {
            if (qbmm_block_workspaces.empty())
                qbmm_block_workspaces.resize(options.qbmm_families.size());
            old_amount.assign(species + 4, std::vector<double>(cells));
            for (size_t c = 0; c < cells; ++c)
            {
                const auto& cell = previous.cells[c];
                for (size_t s = 0; s < species; ++s)
                    old_amount[s][c] = cell.phases[phase].moles[s];
                old_amount[species][c] = *cell.phase_numbers[phase];
                old_amount[species + 1][c] = cell.qbmm_shape[phase]->H2;
                old_amount[species + 2][c] = cell.qbmm_shape[phase]->H3;
                old_amount[species + 3][c] = cell.phases[phase].internal_energy;
                const double volume = ale ? ale->old_cell_volumes()[c] : mesh->cell_volume(static_cast<LO>(c));
                const double trace =
                    transport_consistency_detail::transport_concentration(old_amount[species][c], volume);
                old_scalar.set_owned_value(static_cast<LO>(c), trace);
            }
        });
    old_scalar.sync_ghosts();
    // One native concrete operator owns the complete family, including signed phase energy.
    const auto system = assemble_phase_transport(phase_flux, dt, ale);
    auto block = transport_consistency_detail::enforce_block(mesh, old_amount, phase_flux, dt, amount, *system.matrix,
        *system.rhs, options.linear, options.conservation_relative_tolerance, species, ale,
        qbmm_block_workspaces[phase]);
    std::array<double, 2> local_h1{}, global_h1{};
    std::array<double, 1> local_h1_unit{}, global_h1_unit{};
    std::array<qbmm_detail::StockBudget, 1> h1_budget;
    collective_detail::collective_local_validation(*mesh, "Native represented QBMM transport block",
        [&]
        {
            const auto& family = *options.qbmm_families[phase];
            for (size_t c = 0; c < cells; ++c)
            {
                auto& cell = candidate.cells[c];
                for (size_t s = 0; s < species; ++s)
                    cell.phases[phase].moles[s] = amount[s][c];
                cell.phase_numbers[phase] = amount[species][c];
                cell.qbmm_shape[phase] = QbmmShapeState{amount[species + 1][c], amount[species + 2][c]};
                cell.phases[phase].internal_energy = amount[species + 3][c];
                const double old_h1 = family.scaled_mass(previous.cells[c].phases[phase].moles);
                const double new_h1 = family.scaled_mass(cell.phases[phase].moles);
                h1_budget[0].add({new_h1, -old_h1});
            }
            // No source/thermodynamic callback may see a split or unrealizable block.
            qbmm_detail::validate_transport(options, candidate);
            std::vector<double> normalized_species;
            for (const auto& packet : block.owned_flux)
            {
                double maximum_rate = 0;
                for (const double rate : packet.species_molar_flux)
                    maximum_rate = std::max(maximum_rate, std::abs(rate));
                bool absent;
                if (std::fpclassify(maximum_rate) == FP_SUBNORMAL)
                {
                    // Move the common subnormal exponent out of the rates before
                    // the schema multiplies them by their species molar masses.
                    int mass_exponent = std::numeric_limits<int>::min();
                    for (size_t s = 0; s < species; ++s)
                        if (const double rate = packet.species_molar_flux[s]; rate != 0)
                            mass_exponent = std::max(mass_exponent,
                                std::ilogb(rate) + std::ilogb(family.catalog().species()[s].molarMass) + 2);
                    mass_exponent += static_cast<int>(std::bit_width(species - 1));
                    const int h1_exponent = mass_exponent - std::ilogb(family.mass_scale_kg());
                    const int headroom =
                        std::numeric_limits<double>::max_exponent - 1 - std::max(mass_exponent, h1_exponent);
                    const int shift = std::clamp(headroom, 0, -1 - std::ilogb(maximum_rate));
                    normalized_species.resize(species);
                    for (size_t s = 0; s < species; ++s)
                        normalized_species[s] = std::scalbn(packet.species_molar_flux[s], shift);
                    const double scaled_h1 = family.scaled_mass_change(normalized_species);
                    const double h1 = std::scalbn(scaled_h1, -shift);
                    // Preserve the schema's represented-H1 gate at the physical scale.
                    check(scaled_h1 == 0 || (h1 != 0 && std::abs(std::scalbn(h1, shift) / scaled_h1 - 1.) <=
                                                            64 * std::numeric_limits<double>::epsilon()),
                        "QBMM face H1 cannot be represented within the roundoff budget.");
                    absent = h1 == 0;
                }
                else
                    absent = family.scaled_mass_change(packet.species_molar_flux) == 0;
                check(absent == (packet.population_number_flux == 0) && absent == (packet.shape_flux.H2 == 0) &&
                          absent == (packet.shape_flux.H3 == 0),
                    "QBMM canonical material and moment face packet presence differs.");
            }
        });
    const auto comm = mesh->owned_cell_map()->getComm();
    transport_consistency_detail::sum_qbmm_stock_budgets(
        *comm, h1_budget, local_h1_unit, global_h1_unit, local_h1, global_h1);
    check(qbmm_detail::budget_error(global_h1[0], global_h1[1],
              transport_consistency_detail::qbmm_closed_budget_tolerance(comm->getSize())) <= 1,
        "QBMM transport fails its closed derived H1 budget.");
    statistics.transport_consistency_refinements += block.sweeps;
    auto& block_transport = statistics.qbmm_block_transport;
    ++block_transport.families;
    block_transport.sweeps += static_cast<std::size_t>(block.sweeps);
    block_transport.halo_cell_imports += block.halo_cell_imports;
    block_transport.halo_face_imports += block.halo_face_imports;
    block_transport.halo_exchange_seconds += block.halo_exchange_seconds;
    block_transport.consistency_repair_seconds += block.consistency_repair_seconds;
    for (size_t q = 0; q < block.components.size(); ++q)
    {
        const auto& component = block.components[q];
        statistics.transport_linear.add(component.linear);
        statistics.maximum_initial_transport_residual =
            std::max(statistics.maximum_initial_transport_residual, component.initial_residual);
        double* residual = q < species        ? &statistics.maximum_species_transport_residual
                           : q == species     ? &statistics.maximum_population_transport_residual
                           : q == species + 3 ? &statistics.maximum_energy_transport_residual
                                              : &statistics.maximum_shape_transport_residual;
        *residual = std::max(*residual, component.final_residual);
    }
    return std::move(block.owned_flux);
}

void LowMachMixtureSolver::Implementation::transport(std::span<const double> old_amount, const FaceField& phase_flux,
    double dt, std::vector<double>& new_amount, Diagnostics& statistics,
    transport_consistency_detail::Quantity quantity, const FVM::ALEControlVolumeState* ale)
{
    collective_detail::collective_local_validation(*mesh, "Accepted low-Mach transport concentration",
        [&]
        {
            for (size_t c = 0; c < old_amount.size(); ++c)
            {
                const double value =
                    old_amount[c] / (ale ? ale->old_cell_volumes()[c] : mesh->cell_volume(static_cast<LO>(c)));
                check(std::isfinite(old_amount[c]) && std::isfinite(value) && (old_amount[c] == 0 || value != 0) &&
                          (quantity == transport_consistency_detail::Quantity::Energy || old_amount[c] >= 0),
                    "Accepted phase transport inventory/concentration is invalid or unrepresentable.");
                old_scalar.set_owned_value(static_cast<LO>(c), value);
            }
        });
    old_scalar.sync_ghosts();
    scalar.owned_data().update(1.0, old_scalar.owned_data(), 0.0);
    height_timing_detail::Timer assembly(&LowMachHeightTiming::carrier_assembly_seconds);
    auto system = assemble_phase_transport(phase_flux, dt, ale);
    assembly.stop();
    auto* timing = height_timing_detail::current;
    linear_timing_detail::Scope linear_work(timing ? &timing->carrier : nullptr);
    transport_solver.notify_operator_values_changed();
    const auto result = transport_solver.solve_with_statistics(
        system.matrix, *system.rhs, scalar.owned_data(), carrier_transport_linear);
    if (!result.converged)
        throw std::runtime_error("Low-Mach phase transport failed true linear residual gate.");
    height_timing_detail::Timer repair(&LowMachHeightTiming::carrier_repair_seconds);
    const auto consistent =
        transport_consistency_detail::enforce(mesh, old_amount, phase_flux, dt, scalar, new_amount, *system.matrix,
            *system.rhs, result, carrier_transport_linear, options.conservation_relative_tolerance, quantity, ale);
    repair.stop();
    statistics.transport_linear.add(consistent.linear);
    statistics.transport_consistency_refinements += consistent.refinements;
    statistics.maximum_initial_transport_residual =
        std::max(statistics.maximum_initial_transport_residual, consistent.initial_residual);
    if (quantity == transport_consistency_detail::Quantity::Species)
        statistics.maximum_species_transport_residual =
            std::max(statistics.maximum_species_transport_residual, consistent.final_residual);
    else if (quantity == transport_consistency_detail::Quantity::Energy)
        statistics.maximum_energy_transport_residual =
            std::max(statistics.maximum_energy_transport_residual, consistent.final_residual);
    else
        statistics.maximum_population_transport_residual =
            std::max(statistics.maximum_population_transport_residual, consistent.final_residual);
}

struct LowMachMixtureSolver::Implementation::UnboundCarrierTransport
{
    using Factory = FVM::TransportSystemFactory<Pack, Mesh>;
    using Quantity = transport_consistency_detail::Quantity;
    using MultiVector = Pack::multi_vector_type;
    using SpeciesIndices = std::unordered_map<std::uint64_t, std::size_t>;

    struct GroupColumns
    {
        std::size_t group_index, phase;
        std::vector<std::vector<double>> old_amounts;
        std::vector<Quantity> quantities;
        std::vector<std::size_t> species_indices;
        std::vector<bool> active;
    };

    Implementation& solver;
    const State& accepted_state;
    State& trial_state;
    const std::vector<std::unique_ptr<FaceField>>& phase_fluxes;
    double dt;
    Diagnostics& statistics;
    std::vector<CarrierSpeciesSlot>& species_slots;
    double& local_caloric_transport;
    double& local_energy_transport;
    const FVM::ALEControlVolumeState* ale;
    bool refine_fourier_transport;
    std::span<std::optional<ScalarField>> carrier_densities;

    const std::size_t nc = accepted_state.cells.size();
    const std::size_t np = solver.eos.size();
    const SpeciesCatalog& catalog = solver.eos.front()->catalog();
    const std::size_t ns = catalog.species().size();
    const Teuchos::RCP<const Teuchos::Comm<int>> comm = solver.mesh->owned_cell_map()->getComm();
    Diagnostics::TransportMultiRhsDiagnostics& multi_diag = statistics.transport_multi_rhs;

    void run(int corrector_iteration);
    std::vector<FVM::PlannedColumnEntry> plan_columns(int corrector_iteration) const;
    void transport_group(
        const FVM::CarrierTransportPlan& plan, std::size_t group_index, const SpeciesIndices& species_index_by_id);
    MultiVector& pack_group(
        const FVM::CarrierTransportPlan& plan, const SpeciesIndices& species_index_by_id, GroupColumns& columns);
    FVM::MultiColumnTransportSystem<Pack> assemble_group(
        const GroupColumns& columns, std::span<const std::span<const double>> old_spans);
    LinearSolveStatistics solve_group(
        const FVM::MultiColumnTransportSystem<Pack>& system, MultiVector& buffer_mv, const std::vector<bool>& active);
    void recover_group(const GroupColumns& columns, const std::vector<std::vector<double>>& new_amounts,
        const transport_consistency_detail::BatchedResult& consistent);
    void accumulate_energy_transport(const GroupColumns& columns, std::size_t column_index);
};

std::vector<FVM::PlannedColumnEntry> LowMachMixtureSolver::Implementation::UnboundCarrierTransport::plan_columns(
    int corrector_iteration) const
{
    std::vector<FVM::PlannedColumnEntry> entries;
    entries.reserve(np * (ns + 2));
    for (std::size_t a = 0; a < np; ++a)
    {
        if (solver.is_qbmm_bound(a) || eqmom_native_detail::bound(solver.options, a))
            continue;
        const auto& role = solver.options.phase_roles[a];
        const auto carrier = low_mach_detail::resolved_carrier_identity(role, a);
        FVM::TransportOperatorKey key;
        key.mesh_identity = solver.mesh.get();
        key.geometry_epoch = solver.epoch;
        key.has_ale = (ale != nullptr);
        key.ale_old_geometry_epoch = ale ? ale->old_geometry_epoch() : 0;
        key.ale_new_geometry_epoch = ale ? ale->new_geometry_epoch() : 0;
        key.time_step = dt;
        key.discretization = {
            .time = FVM::ScalarTimeScheme::BackwardEuler, .convection = FVM::ScalarConvectionScheme::Upwind};
        key.non_orthogonal_treatment = FVM::NonOrthogonalTreatment::Implicit;
        key.storage_weight = {&solver.unit, 1};
        key.advection_flux = {phase_fluxes[a].get(), static_cast<std::uint64_t>(corrector_iteration + 1)};
        key.advection_weight = {&solver.unit, 1};
        key.diffusivity = {&solver.zero, 1};

        if (role.role == PhaseRole::DispersedGas)
        {
            entries.push_back(FVM::PlannedColumnEntry{FVM::TransportColumn{carrier, FVM::QuantityKind::PopulationNumber,
                                                          std::nullopt, carrier.identity, {.allow_negative = false}, a},
                key});
        }
        for (std::size_t s = 0; s < ns; ++s)
        {
            entries.push_back(FVM::PlannedColumnEntry{FVM::TransportColumn{carrier, FVM::QuantityKind::SpeciesMoles,
                                                          catalog.species()[s].id, {}, {.allow_negative = false}, a},
                key});
        }
        entries.push_back(FVM::PlannedColumnEntry{FVM::TransportColumn{carrier, FVM::QuantityKind::InternalEnergy,
                                                      std::nullopt, {}, {.allow_negative = true}, a},
            key});
    }
    return entries;
}

void LowMachMixtureSolver::Implementation::UnboundCarrierTransport::run(int corrector_iteration)
{
    const auto entries = plan_columns(corrector_iteration);
    if (entries.empty())
        return;
    const auto plan = FVM::build_carrier_transport_plan(
        entries, FVM::CarrierTransportPlanOptions{.allow_cross_carrier_sharing = false});
    solver.transport_workspaces.resize(plan.operator_groups.size());
    solver.carrier_buffers.resize(plan.operator_groups.size());
    species_slots.assign(np * ns, {});

    multi_diag = {};
    multi_diag.operator_groups = plan.operator_groups.size();
    multi_diag.transported_columns = plan.columns.size();

    SpeciesIndices species_index_by_id;
    species_index_by_id.reserve(ns);
    for (std::size_t s = 0; s < ns; ++s)
        species_index_by_id[catalog.species()[s].id] = s;

    for (std::size_t g = 0; g < plan.operator_groups.size(); ++g)
        transport_group(plan, g, species_index_by_id);

    multi_diag.execution_mode = multi_diag.batched_krylov_solves > 0
                                    ? MultiRhsExecutionMode::BatchedKrylov
                                    : (multi_diag.column_serial_solves > 0 ? MultiRhsExecutionMode::ColumnSerial
                                                                           : MultiRhsExecutionMode::SingleRhs);
}

auto LowMachMixtureSolver::Implementation::UnboundCarrierTransport::pack_group(const FVM::CarrierTransportPlan& plan,
    const SpeciesIndices& species_index_by_id, GroupColumns& columns) -> MultiVector&
{
    const auto& mesh = *solver.mesh;
    const auto& group = plan.operator_groups[columns.group_index];
    const std::size_t a = columns.phase;
    const std::size_t ncols = group.plan_column_indices.size();
    const auto old_volume = [&](std::size_t c)
    { return ale ? ale->old_cell_volumes()[c] : mesh.cell_volume(static_cast<LO>(c)); };
    std::vector<double> local_max_abs, global_max_abs;
    const auto pack_start = std::chrono::steady_clock::now();
    auto& buffer_mv = solver.carrier_buffers[columns.group_index].ensure(mesh.owned_cell_map(), ncols);
    collective_detail::collective_local_validation(mesh, "Accepted low-Mach batched transport concentration",
        [&]
        {
            check(ncols < static_cast<std::size_t>(std::numeric_limits<int>::max()),
                "Carrier column count exceeds the collective range.");
            // Zero diffusion and upwind transport include every interior
            // neighbor for either sign of the flux. Agree any layout miss
            // together with column activity before entering assembly.
            if (columns.group_index == 0)
                solver.carrier_assemblies.resize(plan.operator_groups.size());
            const auto& cached = solver.carrier_assemblies[columns.group_index];
            local_max_abs.resize(ncols + 1);
            global_max_abs.resize(ncols + 1);
            local_max_abs.back() = cached.matrix.is_null() || cached.layout != mesh.topology().layout_generation() ||
                                   cached.matrix->getRowMap().getRawPtr() != mesh.owned_cell_map().getRawPtr() ||
                                   cached.matrix->getColMap().getRawPtr() != mesh.overlap_cell_map().getRawPtr() ||
                                   cached.rhs.is_null() || cached.rhs->getNumVectors() != ncols;
            for (std::size_t k = 0; k < ncols; ++k)
            {
                const auto& col_meta = plan.columns[group.plan_column_indices[k]];
                check(col_meta.source_index == a, "Low-Mach cross-carrier operator sharing is disabled.");
                auto sol_col = buffer_mv.getDataNonConst(k);
                if (col_meta.quantity == FVM::QuantityKind::PopulationNumber)
                {
                    columns.quantities[k] = Quantity::Population;
                    for (std::size_t c = 0; c < nc; ++c)
                    {
                        const double val = *accepted_state.cells[c].phase_numbers[a];
                        const double conc = val / old_volume(c);
                        check(std::isfinite(val) && std::isfinite(conc) && (val == 0 || conc != 0) && val >= 0,
                            "Population number concentration is not representable.");
                        columns.old_amounts[k][c] = val;
                        sol_col[c] = conc;
                        local_max_abs[k] = std::max(local_max_abs[k], std::abs(val));
                    }
                }
                else if (col_meta.quantity == FVM::QuantityKind::SpeciesMoles)
                {
                    columns.quantities[k] = Quantity::Species;
                    const std::size_t s = species_index_by_id.at(*col_meta.species_id);
                    columns.species_indices[k] = s;
                    for (std::size_t c = 0; c < nc; ++c)
                    {
                        const double val = accepted_state.cells[c].phases[a].moles[s];
                        const double conc = val / old_volume(c);
                        check(std::isfinite(val) && std::isfinite(conc) && (val == 0 || conc != 0) && val >= 0,
                            "Accepted phase transport inventory/concentration is invalid or unrepresentable.");
                        columns.old_amounts[k][c] = val;
                        sol_col[c] = conc;
                        local_max_abs[k] = std::max(local_max_abs[k], std::abs(val));
                    }
                }
                else
                {
                    columns.quantities[k] = Quantity::Energy;
                    for (std::size_t c = 0; c < nc; ++c)
                    {
                        const double val = accepted_state.cells[c].phases[a].internal_energy;
                        const double conc = val / old_volume(c);
                        check(std::isfinite(val) && std::isfinite(conc) && (val == 0 || conc != 0),
                            "Accepted phase transport inventory/concentration is invalid or unrepresentable.");
                        columns.old_amounts[k][c] = val;
                        sol_col[c] = conc;
                        local_max_abs[k] = std::max(local_max_abs[k], std::abs(val));
                    }
                }
            }
        });
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, static_cast<int>(local_max_abs.size()), local_max_abs.data(),
        global_max_abs.data());
    if (global_max_abs.back() != 0.)
        solver.carrier_assemblies[columns.group_index] = {};
    for (std::size_t k = 0; k < ncols; ++k)
    {
        columns.active[k] = global_max_abs[k] > 0.0;
        if (columns.active[k])
            ++multi_diag.active_columns;
    }
    multi_diag.pack_unpack_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - pack_start).count();
    return buffer_mv;
}

FVM::MultiColumnTransportSystem<Solver::Pack>
LowMachMixtureSolver::Implementation::UnboundCarrierTransport::assemble_group(
    const GroupColumns& columns, std::span<const std::span<const double>> old_spans)
{
    std::vector<FVM::MultiColumnScalarInput<Pack, Mesh>> inputs(old_spans.size());
    for (std::size_t k = 0; k < old_spans.size(); ++k)
    {
        inputs[k] = FVM::MultiColumnScalarInput<Pack, Mesh>{.extensive_old_inventories = old_spans[k],
            .source = [](LO) { return 0.0; },
            .boundary_value = [](int, std::size_t) { return 0.0; },
            .neumann_flux = [](int, std::size_t) { return 0.0; },
            .allow_negative = (columns.quantities[k] == Quantity::Energy)};
    }

    const auto asm_start = std::chrono::steady_clock::now();
    auto& cached = solver.carrier_assemblies[columns.group_index];
    // Reassemble every coefficient and RHS. Drop any numeric preconditioner
    // before overwriting matrix storage from the preceding solve.
    solver.transport_solver.notify_operator_values_changed();
    FVM::MultiColumnTransportSystem<Pack> system;
    try
    {
        system = Factory::assemble_multi_column(typename Factory::MultiColumnWeightedTerms{.time_step = dt,
                                                    .face_fluxes = *phase_fluxes[columns.phase],
                                                    .coefficients = {solver.unit, solver.unit, solver.zero},
                                                    .columns = std::move(inputs)},
            typename Factory::MultiColumnWeightedBoundary{
                .condition = [](int, std::size_t) { return BoundaryCondition{BoundaryConditionType::Neumann, 0}; }},
            typename Factory::WeightedScalarOptions{.discretization = {.time = FVM::ScalarTimeScheme::BackwardEuler,
                                                        .convection = FVM::ScalarConvectionScheme::Upwind},
                .correction = {FVM::NonOrthogonalTreatment::Implicit, nullptr}},
            typename Factory::MultiColumnWeightedContext{.cached_matrix = cached.matrix,
                .geometry_cache = &solver.momentum_driver.d_geometry,
                .ale = ale,
                .symbolic_plan = &cached.plan,
                .cached_rhs = cached.rhs});
        cached.layout = solver.mesh->topology().layout_generation();
        cached.matrix = system.matrix;
        cached.rhs = system.rhs;
    }
    catch (...)
    {
        // Interrupted fill must never become the next corrector's input.
        cached = {};
        throw;
    }
    multi_diag.matrix_assembly_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - asm_start).count();
    ++multi_diag.matrix_assemblies;
    return system;
}

LinearSolveStatistics LowMachMixtureSolver::Implementation::UnboundCarrierTransport::solve_group(
    const FVM::MultiColumnTransportSystem<Pack>& system, MultiVector& buffer_mv, const std::vector<bool>& active)
{
    MultiRhsSolveOptions multi_opts;
    multi_opts.solver = solver.carrier_transport_linear;
    multi_opts.active_columns = active;
    auto linear_result =
        solver.transport_solver.solve_multi_rhs_with_statistics(system.matrix, *system.rhs, buffer_mv, multi_opts);
    if (!linear_result.converged)
        throw std::runtime_error("Low-Mach phase transport failed true linear residual gate.");

    multi_diag.preconditioner_builds += linear_result.preconditioner_builds;
    multi_diag.operator_apply_calls += linear_result.operator_apply_calls;
    multi_diag.operator_column_applies += linear_result.operator_column_applies;
    multi_diag.max_batch_width = std::max(multi_diag.max_batch_width, linear_result.max_batch_width);
    multi_diag.batch_krylov_iterations += linear_result.batch_krylov_iterations;
    multi_diag.column_serial_iterations += linear_result.column_serial_iterations;
    multi_diag.preconditioner_setup_seconds += linear_result.timings.preconditioner_setup_seconds;
    multi_diag.linear_solve_seconds += linear_result.timings.solve_seconds;
    multi_diag.pack_unpack_seconds += linear_result.timings.pack_unpack_seconds;
    switch (linear_result.execution_mode)
    {
        case MultiRhsExecutionMode::BatchedKrylov:
            ++multi_diag.batched_krylov_solves;
            break;
        case MultiRhsExecutionMode::ColumnSerial:
            ++multi_diag.column_serial_solves;
            break;
        case MultiRhsExecutionMode::SingleRhs:
            ++multi_diag.single_rhs_solves;
            break;
    }
    return linear_result;
}

void LowMachMixtureSolver::Implementation::UnboundCarrierTransport::accumulate_energy_transport(
    const GroupColumns& columns, std::size_t column_index)
{
    const auto& mesh = *solver.mesh;
    auto& cached = carrier_densities[columns.phase];
    // Field construction and halo import are collective. Invalidate on
    // every owner if one of them cannot reuse its accepted density.
    bool stable = SimpleFluid::detail::floating_point_mode() == FE_TONEAREST;
    const int local = stable && cached && cached->mesh_ptr().get() == &mesh &&
                      cached->owned_data().getMap().get() == mesh.owned_cell_map().get() &&
                      cached->overlap_data().getMap().get() == mesh.overlap_cell_map().get();
    int reuse = 0;
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 1, &local, &reuse);
    if (!reuse)
    {
        try
        {
            cached.emplace(solver.mesh, "caloric_transport_characteristic", false);
            collective_detail::collective_local_validation(mesh, "Low-Mach caloric transport scales",
                [&]
                {
                    const auto values = cached->owned_write_view();
                    for (std::size_t c = 0; c < nc; ++c)
                    {
                        const auto& phase = accepted_state.cells[c].phases[columns.phase];
                        // Keep the ledger's m * T * cv order. The equilibrium
                        // caloric scale rounds the heat capacity first.
                        double caloric = 0.;
                        if (const double mass = phase_mass(phase); mass > 0.)
                            caloric = mass * phase.temperature *
                                      phase.thermodynamics
                                          ->evaluate(phase.temperature, phase.absolute_pressure, fractions(phase))
                                          .internal_energy_temperature;
                        stable = stable && SimpleFluid::detail::floating_point_mode() == FE_TONEAREST;
                        values(c, 0) =
                            caloric / (ale ? ale->old_cell_volumes()[c] : mesh.cell_volume(static_cast<LO>(c)));
                    }
                });
            cached->sync_ghosts();
        }
        catch (...)
        {
            cached.reset();
            throw;
        }
    }
    {
        const auto caloric = cached->local_read_view();
        const auto energy_overlap =
            solver.transport_workspaces[columns.group_index].conc_overlap->getData(column_index);
        for (std::size_t f = 0; f < mesh.num_owned_faces(); ++f)
        {
            const LO face = static_cast<LO>(f);
            if (mesh.is_boundary_face(face))
                continue;
            const double phi = phase_fluxes[columns.phase]->local_value(face);
            const LO owner = mesh.owner_cell(face);
            const LO donor = phi >= 0 ? owner : mesh.opposite_or_periodic_neighbor_cell(face, owner);
            local_energy_transport += dt * std::abs(phi * energy_overlap[donor]);
            local_caloric_transport += dt * std::abs(phi * caloric(donor, 0));
        }
    }
    if (!stable)
        cached.reset();
}

void LowMachMixtureSolver::Implementation::UnboundCarrierTransport::recover_group(const GroupColumns& columns,
    const std::vector<std::vector<double>>& new_amounts, const transport_consistency_detail::BatchedResult& consistent)
{
    const auto& mesh = *solver.mesh;
    const std::size_t a = columns.phase;
    const auto new_volume = [&](std::size_t c)
    { return ale ? ale->new_cell_volumes()[c] : mesh.cell_volume(static_cast<LO>(c)); };
    const auto unpack_start = std::chrono::steady_clock::now();
    for (std::size_t k = 0; k < columns.quantities.size(); ++k)
    {
        multi_diag.column_consistency_sweeps.push_back(consistent.column_refinements[k]);
        if (columns.quantities[k] == Quantity::Species)
        {
            statistics.maximum_species_transport_residual =
                std::max(statistics.maximum_species_transport_residual, consistent.column_final_residuals[k]);
            const std::size_t s = columns.species_indices[k];
            species_slots[a * ns + s] = {columns.group_index, k};
            for (std::size_t c = 0; c < nc; ++c)
                trial_state.cells[c].phases[a].moles[s] = new_amounts[k][c];
        }
        else if (columns.quantities[k] == Quantity::Population)
        {
            statistics.maximum_population_transport_residual =
                std::max(statistics.maximum_population_transport_residual, consistent.column_final_residuals[k]);
            collective_detail::collective_local_validation(mesh, "Transported population numbers",
                [&]
                {
                    for (std::size_t c = 0; c < nc; ++c)
                    {
                        check(std::isfinite(new_amounts[k][c]) && new_amounts[k][c] >= 0,
                            "Population transport produced a negative/nonfinite number.");
                        trial_state.cells[c].phase_numbers[a] = new_amounts[k][c];
                        const double concentration = new_amounts[k][c] / new_volume(c);
                        check(
                            std::isfinite(concentration), "Transported population concentration is not representable.");
                    }
                });
        }
        else
        {
            statistics.maximum_energy_transport_residual =
                std::max(statistics.maximum_energy_transport_residual, consistent.column_final_residuals[k]);
            for (std::size_t c = 0; c < nc; ++c)
                trial_state.cells[c].phases[a].internal_energy = new_amounts[k][c];
            accumulate_energy_transport(columns, k);
        }
    }
    multi_diag.pack_unpack_seconds +=
        std::chrono::duration<double>(std::chrono::steady_clock::now() - unpack_start).count();
}

void LowMachMixtureSolver::Implementation::UnboundCarrierTransport::transport_group(
    const FVM::CarrierTransportPlan& plan, std::size_t group_index, const SpeciesIndices& species_index_by_id)
{
    const auto& group = plan.operator_groups[group_index];
    const std::size_t ncols = group.plan_column_indices.size();
    GroupColumns columns{.group_index = group_index,
        .phase = plan.columns[group.plan_column_indices.front()].source_index,
        .old_amounts = std::vector<std::vector<double>>(ncols, std::vector<double>(nc, 0.0)),
        .quantities = std::vector<Quantity>(ncols),
        .species_indices = std::vector<std::size_t>(ncols, ns),
        .active = std::vector<bool>(ncols, false)};
    auto& buffer_mv = pack_group(plan, species_index_by_id, columns);
    std::vector<std::span<const double>> old_spans(ncols);
    for (std::size_t k = 0; k < ncols; ++k)
        old_spans[k] = columns.old_amounts[k];
    height_timing_detail::Timer assembly(&LowMachHeightTiming::carrier_assembly_seconds);
    const auto system = assemble_group(columns, old_spans);
    assembly.stop();
    auto* timing = height_timing_detail::current;
    linear_timing_detail::Scope linear_work(timing ? &timing->carrier : nullptr);
    const auto linear_result = solve_group(system, buffer_mv, columns.active);

    std::vector<std::vector<double>> new_amounts;
    height_timing_detail::Timer repair(&LowMachHeightTiming::carrier_repair_seconds);
    const auto consistent = transport_consistency_detail::enforce_batch(solver.mesh, old_spans, columns.quantities,
        columns.active, *phase_fluxes[columns.phase], dt, buffer_mv, new_amounts, *system.matrix, *system.rhs,
        linear_result, solver.carrier_transport_linear, solver.options.conservation_relative_tolerance, ale,
        solver.transport_workspaces[group_index], refine_fourier_transport);

    repair.stop();
    statistics.transport_linear.add(consistent.linear);
    statistics.transport_consistency_refinements += consistent.total_refinements;
    statistics.maximum_initial_transport_residual =
        std::max(statistics.maximum_initial_transport_residual, consistent.initial_residual);
    multi_diag.halo_cell_imports += consistent.halo_cell_imports;
    multi_diag.halo_face_imports += consistent.halo_face_imports;
    multi_diag.halo_exchange_seconds += consistent.halo_exchange_seconds;
    multi_diag.consistency_repair_seconds += consistent.consistency_repair_seconds;
    recover_group(columns, new_amounts, consistent);
}

void LowMachMixtureSolver::Implementation::transport_unbound_carriers(const State& accepted_state, State& trial_state,
    const std::vector<std::unique_ptr<FaceField>>& phase_fluxes, double dt, int corrector_iteration,
    Diagnostics& statistics, std::vector<CarrierSpeciesSlot>& species_slots, double& local_caloric_transport,
    double& local_energy_transport, const FVM::ALEControlVolumeState* ale, bool refine_fourier_transport,
    std::span<std::optional<ScalarField>> carrier_densities)
{
    UnboundCarrierTransport{*this, accepted_state, trial_state, phase_fluxes, dt, statistics, species_slots,
        local_caloric_transport, local_energy_transport, ale, refine_fourier_transport, carrier_densities}
        .run(corrector_iteration);
}
} // namespace SimpleFluid::Reacting
