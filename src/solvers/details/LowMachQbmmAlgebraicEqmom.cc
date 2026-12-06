#include "solvers/details/LowMachQbmmAlgebraicSlip.hh"

#include "equations/CollectiveValidation.hh"
#include "equations/details/AlgebraicPopulationSlip.hh"
#include "equations/details/Celata2007Slip.hh"
#include "solvers/details/LowMachEqmomFacade.hh"
#include "solvers/details/LowMachQbmmCelata2007Slip.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <cmath>
#include <numbers>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
namespace
{
using eqmom_solver_detail::private_cell;
using eqmom_transport_detail::eqmom_gas_volume_fraction;
using eqmom_transport_detail::EqmomTransportFieldState;
using eqmom_transport_detail::recover_eqmom_cell;
namespace binary64 = SimpleFluid::detail::binary64;

EqmomTransportFieldState recovery_fields(const EqmomSolverBinding& binding)
{
    return {binding.schema, binding.gas, {}, binding.surface_tension, binding.domain, binding.branch};
}

AlgebraicLiquidProperties liquid_properties(const AlgebraicEqmomLiquidProperties& provider, const EqmomSolverCell& cell,
    double temperature, const EqmomSolverBinding& binding)
{
    AlgebraicLiquidProperties liquid;
    if (const auto* fixed = std::get_if<AlgebraicLiquidProperties>(&provider.source))
        liquid = *fixed;
    else
    {
        const auto& evaluate = std::get<1>(provider.source);
        if (!evaluate || !(std::isfinite(temperature) && temperature > 0.))
            throw std::invalid_argument("Algebraic EQMOM liquid callback requires a recovered gas temperature.");
        liquid = evaluate(cell, temperature);
    }
    if (!liquid.sigma && binding.surface_tension)
        liquid.sigma = binding.surface_tension->evaluate(temperature).sigma_N_per_m;
    return liquid;
}

AlgebraicSlipEvaluation evaluate_family(const EqmomSolverCell& cell, const EqmomSolverBinding& binding,
    const EqmomTransportFieldState& fields, double bulk_volume, const AlgebraicEqmomLiquidProperties& provider,
    const AlgebraicSlipOptions& options, AlgebraicFamilyRadiusMode mode)
{
    if (mode != AlgebraicFamilyRadiusMode::VolumeMean && mode != AlgebraicFamilyRadiusMode::SauterMean)
        throw std::invalid_argument("Unknown algebraic EQMOM family radius mode.");
    const auto recovered = recover_eqmom_cell(fields, private_cell(cell));
    const double alpha = eqmom_gas_volume_fraction(recovered.volume_m3, bulk_volume);
    if (cell.number == 0.)
        return {};
    const double rho_g = binary64::product({recovered.mass_kg}, recovered.volume_m3);
    binary64::Sum area;
    if (mode == AlgebraicFamilyRadiusMode::SauterMean)
        for (const auto& sample : recovered.samples)
            area.append(binary64::product_terms(
                {sample.point.weight, 4. * std::numbers::pi, sample.radius_m, sample.radius_m}));
    const double radius = celata2007_detail::family_radius(recovered.volume_m3, area.value(), cell.number, mode);
    const auto liquid = liquid_properties(provider, cell, recovered.temperature_K, binding);
    return evaluate_algebraic_bubble_slip(radius, liquid.rho_l, rho_g, liquid.mu_l, liquid.sigma, alpha, options);
}
} // namespace

AlgebraicSlipEvaluation evaluate_algebraic_eqmom_sample_slip(const EqmomSlipSample& sample, const EqmomSolverCell& cell,
    const EqmomSolverBinding& binding, const AlgebraicEqmomLiquidProperties& provider,
    const AlgebraicSlipOptions& options)
{
    algebraic_slip_detail::validate_options(options);
    if (!(std::isfinite(sample.point.weight) && sample.point.weight > 0. &&
            std::isfinite(sample.point.physical_mass_kg) && sample.point.physical_mass_kg > 0. &&
            std::isfinite(sample.volume_m3) && sample.volume_m3 > 0. && std::isfinite(sample.temperature_K) &&
            sample.temperature_K >= 0.))
        throw std::invalid_argument("Algebraic EQMOM slip needs a represented occupied quadrature sample.");
    const double rho_g = binary64::product({sample.point.physical_mass_kg}, sample.volume_m3);
    double temperature = sample.temperature_K;
    if (temperature == 0.)
    {
        const auto* fixed = std::get_if<AlgebraicLiquidProperties>(&provider.source);
        if (!fixed || (!fixed->sigma && binding.surface_tension))
            temperature = recover_eqmom_cell(recovery_fields(binding), private_cell(cell)).temperature_K;
    }
    const auto liquid = liquid_properties(provider, cell, temperature, binding);
    return evaluate_algebraic_bubble_slip(
        sample.radius_m, liquid.rho_l, rho_g, liquid.mu_l, liquid.sigma, sample.gas_volume_fraction, options);
}

AlgebraicEqmomSampleSlip make_algebraic_eqmom_sample_slip(
    EqmomSolverBinding binding, AlgebraicEqmomLiquidProperties liquid, AlgebraicSlipOptions options)
{
    algebraic_slip_detail::validate_options(options);
    return [binding = std::move(binding), liquid = std::move(liquid), options](
               const EqmomSlipSample& sample, const EqmomSolverCell& cell)
    { return evaluate_algebraic_eqmom_sample_slip(sample, cell, binding, liquid, options).velocity; };
}

AlgebraicSlipEvaluation evaluate_algebraic_eqmom_family_slip(const EqmomSolverCell& cell,
    const EqmomSolverBinding& binding, double bulk_volume_m3, const AlgebraicEqmomLiquidProperties& liquid,
    const AlgebraicSlipOptions& options, AlgebraicFamilyRadiusMode mode)
{
    algebraic_slip_detail::validate_options(options);
    return evaluate_family(cell, binding, recovery_fields(binding), bulk_volume_m3, liquid, options, mode);
}

std::vector<AlgebraicSlipEvaluation> populate_algebraic_eqmom_family_drift(const EqmomMesh& mesh,
    EqmomSolverState& state, const AlgebraicEqmomLiquidProperties& liquid, const AlgebraicSlipOptions& options,
    AlgebraicFamilyRadiusMode mode, AlgebraicWallPolicy wall_policy, std::string_view top_boundary)
{
    eqmom_solver_detail::require_bindings(mesh, state);
    celata2007_detail::validate_walls(mesh, wall_policy, top_boundary);
    algebraic_slip_detail::validate_collective_options(mesh, options, mode);
    std::vector<AlgebraicSlipEvaluation> diagnostics;
    std::vector<EqmomVector> drifts;
    collective_detail::collective_local_validation(mesh, "Algebraic EQMOM drift preparation",
        [&]
        {
            const auto execution = acquire_mesh_execution(mesh);
            if (state.cells.size() != mesh.num_owned_cells())
                throw std::invalid_argument("Algebraic EQMOM drift requires native owned-cell order.");
            const auto fields = recovery_fields(state.binding);
            diagnostics.reserve(state.cells.size());
            drifts.reserve(state.cells.size());
            for (std::size_t c = 0; c < state.cells.size(); ++c)
            {
                const auto cell = static_cast<eqmom_transport_detail::LO>(c);
                diagnostics.push_back(evaluate_family(
                    state.cells[c], state.binding, fields, mesh.cell_volume(cell), liquid, options, mode));
                drifts.push_back(
                    celata2007_detail::wall_drift(mesh, cell, diagnostics.back().velocity, wall_policy, top_boundary));
            }
        });
    for (std::size_t c = 0; c < drifts.size(); ++c)
        state.cells[c].drift_velocity = drifts[c];
    return diagnostics;
}
} // namespace SimpleFluid::Reacting
