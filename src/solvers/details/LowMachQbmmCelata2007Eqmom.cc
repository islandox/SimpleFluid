#include "solvers/LowMachQbmmCelata2007Slip.hh"

#include "equations/CollectiveValidation.hh"
#include "equations/details/Celata2007Slip.hh"
#include "solvers/details/LowMachEqmomFacade.hh"
#include "solvers/details/LowMachQbmmCelata2007Slip.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting
{
namespace
{
using eqmom_solver_detail::private_cell;
using eqmom_transport_detail::EqmomTransportFieldState;
using eqmom_transport_detail::recover_eqmom_cell;
using EqmomLiquidEvaluator = std::function<Celata2007LiquidProperties(const EqmomSolverCell&, double)>;

EqmomTransportFieldState recovery_fields(const EqmomSolverBinding& binding)
{
    return {binding.schema, binding.gas, {}, binding.surface_tension, binding.domain, binding.branch};
}

Celata2007LiquidProperties eqmom_liquid_properties(const Celata2007EqmomLiquidProperties& provider,
    const EqmomSolverCell& cell, double temperature, const EqmomSolverBinding& binding)
{
    Celata2007LiquidProperties liquid;
    if (const auto* fixed = std::get_if<Celata2007LiquidProperties>(&provider.source))
        liquid = *fixed;
    else
    {
        const auto* evaluator = std::get_if<EqmomLiquidEvaluator>(&provider.source);
        if (!evaluator || !*evaluator)
            throw std::invalid_argument("Celata EQMOM liquid properties require a callable evaluator.");
        if (!(temperature > 0))
            throw std::invalid_argument("Celata EQMOM liquid property evaluation requires recovered gas temperature.");
        liquid = (*evaluator)(cell, temperature);
    }

    if (!liquid.sigma && binding.surface_tension)
        liquid.sigma = binding.surface_tension->evaluate(temperature).sigma_N_per_m;
    if (!liquid.sigma)
        throw std::invalid_argument("Celata EQMOM slip requires liquid surface tension or a bound surface law.");
    return liquid;
}

void validate_radius_mode(Celata2007FamilyRadiusMode mode)
{
    if (mode != Celata2007FamilyRadiusMode::VolumeMean && mode != Celata2007FamilyRadiusMode::SauterMean)
        throw std::invalid_argument("Unknown Celata EQMOM family radius mode.");
}

Celata2007SlipEvaluation evaluate_family(const EqmomSolverCell& cell, const EqmomSolverBinding& binding,
    const EqmomTransportFieldState& fields, const Celata2007EqmomLiquidProperties& properties,
    const Celata2007SlipOptions& options, Celata2007FamilyRadiusMode mode)
{
    const auto recovered = recover_eqmom_cell(fields, private_cell(cell));
    if (cell.number == 0)
        return {};

    const double rho_g = recovered.mass_kg / recovered.volume_m3;
    if (!(std::isfinite(rho_g) && rho_g > 0))
        throw std::invalid_argument("Celata EQMOM family gas density is unrepresentable.");
    SimpleFluid::detail::binary64::Sum area;
    if (mode == Celata2007FamilyRadiusMode::SauterMean)
        for (const auto& sample : recovered.samples)
        {
            const double diameter = 2 * sample.radius_m;
            area.append(SimpleFluid::detail::binary64::product_terms(
                {sample.point.weight, std::numbers::pi, diameter, diameter}));
        }
    const double radius = celata2007_detail::family_radius(recovered.volume_m3, area.value(), cell.number, mode);
    const auto liquid = eqmom_liquid_properties(properties, cell, recovered.temperature_K, binding);
    return celata2007_detail::evaluate(radius, liquid.rho_l, rho_g, liquid.mu_l, *liquid.sigma, options);
}
} // namespace

Celata2007SlipEvaluation evaluate_celata2007_eqmom_sample_slip(const EqmomSlipSample& sample,
    const EqmomSolverCell& cell, const EqmomSolverBinding& binding, const Celata2007EqmomLiquidProperties& properties,
    const Celata2007SlipOptions& options)
{
    celata2007_detail::validate_options(options);
    if (!(std::isfinite(sample.point.weight) && sample.point.weight > 0 &&
            std::isfinite(sample.point.physical_mass_kg) && sample.point.physical_mass_kg > 0 &&
            std::isfinite(sample.volume_m3) && sample.volume_m3 > 0 && std::isfinite(sample.radius_m) &&
            sample.radius_m > 0 && std::isfinite(sample.temperature_K) && sample.temperature_K >= 0))
        throw std::invalid_argument("Celata EQMOM slip requires a valid occupied quadrature sample.");
    const double rho_g = sample.point.physical_mass_kg / sample.volume_m3;
    if (!(std::isfinite(rho_g) && rho_g > 0))
        throw std::invalid_argument("Celata EQMOM sample gas density is unrepresentable.");

    double temperature = sample.temperature_K;
    if (temperature == 0)
    {
        const auto* fixed = std::get_if<Celata2007LiquidProperties>(&properties.source);
        if (!fixed || (!fixed->sigma && binding.surface_tension))
            temperature = recover_eqmom_cell(recovery_fields(binding), private_cell(cell)).temperature_K;
    }
    const auto liquid = eqmom_liquid_properties(properties, cell, temperature, binding);
    return celata2007_detail::evaluate(sample.radius_m, liquid.rho_l, rho_g, liquid.mu_l, *liquid.sigma, options);
}

Celata2007EqmomSampleSlip make_celata2007_eqmom_sample_slip(
    EqmomSolverBinding binding, Celata2007EqmomLiquidProperties properties, Celata2007SlipOptions options)
{
    celata2007_detail::validate_options(options);
    return [binding = std::move(binding), properties = std::move(properties), options](
               const EqmomSlipSample& sample, const EqmomSolverCell& cell)
    { return evaluate_celata2007_eqmom_sample_slip(sample, cell, binding, properties, options).velocity; };
}

Celata2007SlipEvaluation evaluate_celata2007_eqmom_family_slip(const EqmomSolverCell& cell,
    const EqmomSolverBinding& binding, const Celata2007EqmomLiquidProperties& properties,
    const Celata2007SlipOptions& options, Celata2007FamilyRadiusMode mode)
{
    celata2007_detail::validate_options(options);
    validate_radius_mode(mode);
    return evaluate_family(cell, binding, recovery_fields(binding), properties, options, mode);
}

std::vector<Celata2007SlipEvaluation> populate_celata2007_eqmom_family_drift(const EqmomMesh& mesh,
    EqmomSolverState& state, const Celata2007EqmomLiquidProperties& properties, const Celata2007SlipOptions& options,
    Celata2007FamilyRadiusMode mode, Celata2007WallPolicy wall_policy, std::string_view top_boundary)
{
    eqmom_solver_detail::require_bindings(mesh, state);
    celata2007_detail::validate_walls(mesh, wall_policy, top_boundary);
    celata2007_detail::validate_collective_options(mesh, options, mode);
    std::vector<Celata2007SlipEvaluation> evaluations;
    std::vector<EqmomVector> drift;
    collective_detail::collective_local_validation(mesh, "Celata EQMOM family drift",
        [&]
        {
            const auto execution = acquire_mesh_execution(mesh);
            if (state.cells.size() != mesh.num_owned_cells())
                throw std::invalid_argument("Celata EQMOM drift requires native owned-cell order.");
            const auto fields = recovery_fields(state.binding);
            evaluations.reserve(state.cells.size());
            drift.reserve(state.cells.size());
            for (std::size_t c = 0; c < state.cells.size(); ++c)
            {
                auto evaluation = evaluate_family(state.cells[c], state.binding, fields, properties, options, mode);
                drift.push_back(celata2007_detail::wall_drift(
                    mesh, static_cast<eqmom_transport_detail::LO>(c), evaluation.velocity, wall_policy, top_boundary));
                evaluations.push_back(evaluation);
            }
        });

    for (std::size_t c = 0; c < state.cells.size(); ++c)
        state.cells[c].drift_velocity = drift[c];
    return evaluations;
}
} // namespace SimpleFluid::Reacting
