#include "solvers/details/LowMachQbmmAlgebraicSlip.hh"

#include "equations/CollectiveValidation.hh"
#include "equations/details/AlgebraicPopulationSlip.hh"
#include "equations/details/Celata2007Slip.hh"
#include "solvers/details/LowMachQbmmCelata2007Slip.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <cmath>

namespace SimpleFluid::Reacting
{
namespace
{
using Flow = LowMachMixtureSolver;
using LO = Flow::Pack::local_ordinal_type;
namespace binary64 = SimpleFluid::detail::binary64;
using qbmm_detail::require;

bool positive(double value)
{
    return std::isfinite(value) && value > 0.;
}
} // namespace

AlgebraicSlipEvaluation evaluate_algebraic_qbmm_family_slip(const Flow::CellState& cell, std::size_t phase,
    const Flow::Options& flow_options, double bulk_volume_m3, const AlgebraicQbmmLiquidProperties& liquid,
    const AlgebraicSlipOptions& options, AlgebraicFamilyRadiusMode radius_mode)
{
    algebraic_slip_detail::validate_options(options);
    algebraic_slip_detail::validate_liquid(liquid, options.model);
    require(positive(bulk_volume_m3) && phase < cell.phases.size() &&
                flow_options.qbmm_families.size() == cell.phases.size() &&
                flow_options.phase_roles.size() == cell.phases.size() && flow_options.qbmm_families[phase] &&
                flow_options.phase_roles[phase].role == Flow::PhaseRole::DispersedGas &&
                phase < cell.phase_numbers.size() && cell.phase_numbers[phase] && phase < cell.qbmm_shape.size() &&
                cell.qbmm_shape[phase],
        "Algebraic QMOM slip requires an EOS-indexed dispersed family and represented stocks.");
    require(
        radius_mode == AlgebraicFamilyRadiusMode::VolumeMean || radius_mode == AlgebraicFamilyRadiusMode::SauterMean,
        "Unknown algebraic QMOM family radius mode.");
    const auto& family = *flow_options.qbmm_families[phase];
    const auto& catalog = family.catalog();
    const auto view = qbmm_native_law_detail::kinetic_cell_view(family, cell, phase);
    require(invert_qbmm_moments(qbmm_cell_moments(family, view)).valid(),
        "Algebraic QMOM slip requires realizable family moments.");
    if (view.number == 0.)
        return {};

    const auto& donor = cell.phases[phase];
    require(donor.thermodynamics && donor.thermodynamics->kind() == EOSKind::Gas &&
                donor.thermodynamics->catalog().fingerprint() == catalog.fingerprint(),
        "Algebraic QMOM slip requires a gas EOS in the dispersed family's catalog.");
    std::optional<std::size_t> liquid_phase;
    binary64::Sum gas_volume;
    double phase_volume = 0.;
    const double phase_mass = binary64::product({family.scaled_mass(donor.moles), family.mass_scale_kg()});
    QbmmGeometryView geometry;
    for (std::size_t p = 0; p < cell.phases.size(); ++p)
    {
        const auto& physical = cell.phases[p];
        require(bool(physical.thermodynamics), "Algebraic QMOM slip requires the physical phase EOS bindings.");
        const bool gas = physical.thermodynamics->kind() == EOSKind::Gas;
        if (flow_options.phase_roles[p].role == Flow::PhaseRole::BulkLiquid)
        {
            require(!liquid_phase && !gas, "Algebraic QMOM slip needs one carrier-liquid EOS.");
            liquid_phase = p;
        }
        if (!gas)
            continue;

        double volume;
        if (qbmm_detail::active_capillary_family(flow_options, p))
        {
            require(flow_options.qbmm_families[p] && p < cell.phase_numbers.size() && cell.phase_numbers[p] &&
                        p < cell.qbmm_shape.size() && cell.qbmm_shape[p] &&
                        physical.thermodynamics->catalog().fingerprint() == catalog.fingerprint(),
                "Algebraic QMOM slip requires represented capillary family stocks and EOS.");
            const auto capillary = qbmm_native_law_detail::capillary_family(
                flow_options, cell, p, physical.temperature, physical.absolute_pressure);
            volume = capillary.total_volume_m3;
            if (p == phase)
                geometry = qbmm_geometry(capillary, bulk_volume_m3);
        }
        else
        {
            volume = celata2007_detail::phase_geometry(physical, catalog).volume;
            if (p == phase)
                geometry = qbmm_geometry(family, view, bulk_volume_m3, binary64::product({volume}, phase_mass));
        }
        gas_volume += volume;
        if (p == phase)
            phase_volume = volume;
    }
    require(liquid_phase.has_value(), "Algebraic QMOM slip needs an occupied carrier-liquid phase.");
    const auto& carrier = cell.phases[*liquid_phase];
    const auto physical_liquid = celata2007_detail::phase_geometry(carrier, catalog);
    const auto concentration = qbmm_phase_concentrations(carrier.moles, physical_liquid.volume);
    const auto gas_concentration = qbmm_phase_concentrations(donor.moles, phase_volume);
    require(
        concentration && gas_concentration, "Algebraic QMOM slip needs occupied liquid and gas concentration bases.");
    const double radius = celata2007_detail::family_radius(phase_volume,
        radius_mode == AlgebraicFamilyRadiusMode::SauterMean
            ? binary64::product({geometry.area_density, bulk_volume_m3})
            : 0.,
        view.number, radius_mode);
    const double rho_g = binary64::product({phase_mass}, phase_volume);
    const QbmmNodeSlipInput input{binary64::product({phase_mass}, view.number), 2. * radius, view.number,
        bulk_volume_m3, phase_volume, donor.absolute_pressure, donor.temperature,
        binary64::product({gas_volume.value()}, bulk_volume_m3), geometry.number_density, geometry.area_density,
        *gas_concentration, std::span<const double>(*concentration), carrier.temperature, family.fingerprint(),
        catalog.fingerprint(), family.population(), {}};
    return algebraic_slip_detail::evaluate_qbmm(input, catalog, liquid, options, rho_g);
}

std::vector<AlgebraicSlipEvaluation> populate_algebraic_qbmm_family_drift(const Flow::Mesh& mesh, Flow::State& state,
    std::size_t phase, const Flow::Options& flow_options, const AlgebraicQbmmLiquidProperties& liquid,
    const AlgebraicSlipOptions& options, AlgebraicFamilyRadiusMode radius_mode, AlgebraicWallPolicy wall_policy)
{
    celata2007_detail::validate_walls(mesh, wall_policy, {});
    algebraic_slip_detail::validate_collective_options(mesh, options, radius_mode);
    collective_detail::require_uniform_value(mesh, static_cast<unsigned long long>(phase), "Algebraic QMOM slip phase");
    std::vector<AlgebraicSlipEvaluation> diagnostics;
    std::vector<std::vector<Flow::Vector>> drift;
    collective_detail::collective_local_validation(mesh, "Algebraic QMOM drift preparation",
        [&]
        {
            const auto execution = acquire_mesh_execution(mesh);
            algebraic_slip_detail::validate_liquid(liquid, options.model);
            require(state.cells.size() == mesh.num_owned_cells() &&
                        flow_options.qbmm_model.velocity == QbmmModelOptions::Velocity::SuppliedPhaseSlip &&
                        phase < flow_options.qbmm_families.size() && flow_options.qbmm_families[phase],
                "Algebraic QMOM drift requires owned cells and a SuppliedPhaseSlip family.");
            diagnostics.reserve(state.cells.size());
            drift.reserve(state.cells.size());
            for (std::size_t c = 0; c < state.cells.size(); ++c)
            {
                const auto cell = static_cast<LO>(c);
                const auto& stock = state.cells[c];
                diagnostics.push_back(evaluate_algebraic_qbmm_family_slip(
                    stock, phase, flow_options, mesh.cell_volume(cell), liquid, options, radius_mode));
                auto row = stock.drift_velocity;
                require(row.empty() || row.size() == stock.phases.size(), "Algebraic QMOM drift layout differs.");
                row.resize(stock.phases.size());
                row[phase] = celata2007_detail::wall_drift(mesh, cell, diagnostics.back().velocity, wall_policy, {});
                drift.push_back(std::move(row));
            }
        });
    for (std::size_t c = 0; c < drift.size(); ++c)
        state.cells[c].drift_velocity.swap(drift[c]);
    return diagnostics;
}
} // namespace SimpleFluid::Reacting
