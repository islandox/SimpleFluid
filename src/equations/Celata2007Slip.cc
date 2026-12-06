#include "equations/details/Celata2007Slip.hh"

#include "MoM/QbmmCapillaryThermodynamics.hh"
#include "equations/ReactingGasProperties.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <array>
#include <cmath>
#include <numbers>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
namespace binary64 = SimpleFluid::detail::binary64;
constexpr double pi = std::numbers::pi;

void require(bool condition, const char* message)
{
    if (!condition)
        throw std::invalid_argument(message);
}

bool positive(double value)
{
    return std::isfinite(value) && value > 0.;
}

bool finite(vec3<double> v)
{
    return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
}

double magnitude(vec3<double> v)
{
    return std::hypot(v.x, v.y, v.z);
}
} // namespace

namespace celata2007_detail
{
double liquid_density(const QbmmNodeSlipInput& input, const SpeciesCatalog& catalog)
{
    const auto species = catalog.species();
    const auto& concentrations = input.carrier_liquid_concentration_mol_per_m3;
    require(input.catalog_fingerprint == catalog.fingerprint() && concentrations &&
                concentrations->size() == species.size(),
        "Celata2007 needs a physical carrier-liquid concentration row in the bound catalog.");
    binary64::Sum density;
    for (std::size_t s = 0; s < species.size(); ++s)
    {
        const double amount = (*concentrations)[s];
        require(std::isfinite(amount) && amount >= 0., "Celata2007 liquid concentration is invalid.");
        density.append(binary64::product_terms({amount, species[s].molarMass}));
    }
    require(positive(density.value()), "Celata2007 carrier-liquid density must be finite and positive.");
    return density.value();
}

double qbmm_atom_density(const QbmmNodeSlipInput& input)
{
    require(positive(input.mass_kg_per_bubble) && positive(input.diameter_m) && positive(input.count),
        "Celata2007 needs an occupied QMOM atom with finite positive mass, diameter and count.");
    int exponent = 0;
    const double diameter = input.diameter_m;
    const auto density =
        binary64::normalized_ratio({6., input.mass_kg_per_bubble}, {pi, diameter, diameter, diameter}, exponent);
    const double rho_g = binary64::checked_scale(density.value(), exponent);
    require(positive(rho_g), "Celata2007 QMOM atom density is unrepresentable.");
    if (const auto* node = input.capillary_node)
    {
        const double area = binary64::product({pi, diameter, diameter});
        require(positive(node->density_kg_per_m3) && positive(node->area_m2) &&
                    binary64::close(node->density_kg_per_m3, rho_g, qbmm_reconstruction_tolerance) &&
                    binary64::close(node->area_m2, area, qbmm_reconstruction_tolerance),
            "Celata2007 QMOM atom diameter conflicts with capillary geometry.");
    }
    return rho_g;
}

PhaseGeometry phase_geometry(const PhaseThermalState& phase, const SpeciesCatalog& catalog)
{
    require(phase.thermodynamics && phase.thermodynamics->catalog().fingerprint() == catalog.fingerprint() &&
                phase.moles.size() == catalog.species().size(),
        "Celata2007 phase EOS and catalog differ.");
    binary64::Sum mass, amount;
    for (std::size_t s = 0; s < phase.moles.size(); ++s)
    {
        const double moles = phase.moles[s];
        require(std::isfinite(moles) && moles >= 0., "Celata2007 phase stock is invalid.");
        amount += moles;
        mass.append(binary64::product_terms({moles, catalog.species()[s].molarMass}));
    }
    if (amount.value() == 0.)
        return {};
    require(positive(amount.value()) && positive(mass.value()), "Celata2007 phase inventory is unrepresentable.");
    std::vector<double> fraction;
    fraction.reserve(phase.moles.size());
    for (double moles : phase.moles)
        fraction.push_back(moles / amount.value());
    const auto point = phase.thermodynamics->evaluate(phase.temperature, phase.absolute_pressure, fraction);
    return {mass.value(), binary64::product({mass.value()}, point.density)};
}

void validate_options(const Celata2007SlipOptions& options)
{
    require(finite(options.gravity_m_per_s2) && std::isfinite(magnitude(options.gravity_m_per_s2)),
        "Celata2007 gravity must have finite components and magnitude.");
    require(options.gate == QbmmApplicabilityGate::ReportOnly || options.gate == QbmmApplicabilityGate::RejectOutside,
        "Celata2007 applicability gate is invalid.");
    require(options.max_iterations >= 1 && positive(options.relative_tolerance),
        "Celata2007 needs a positive iteration limit and finite positive relative tolerance.");
}

Celata2007SlipEvaluation evaluate(
    double radius, double rho_l, double rho_g, double mu_l, double sigma, const Celata2007SlipOptions& options)
{
    validate_options(options);
    const double diameter = 2. * radius;
    require(positive(radius) && positive(diameter) && positive(rho_l) && std::isfinite(rho_g) && rho_g >= 0. &&
                rho_g < rho_l && positive(mu_l) && positive(sigma),
        "Celata2007 needs a finite positive sphere, lighter gas, positive viscosity and positive surface tension.");

    Celata2007SlipEvaluation evaluation{.radius = radius,
        .diameter = diameter,
        .rho_l = rho_l,
        .rho_g = rho_g,
        .mu_l = mu_l,
        .sigma = sigma,
        .occupied = true};
    const double g = magnitude(options.gravity_m_per_s2);
    if (g == 0.)
        return evaluation;

    const auto result = BubbleGasPhysics::celata2007_bubble_rise_velocity(
        radius, rho_l, rho_g, mu_l, sigma, g, options.max_iterations, options.relative_tolerance);
    require(result.converged && positive(result.velocity) && positive(result.reynolds) &&
                std::isfinite(result.eotvos) && result.eotvos >= 0. && positive(result.drag_coefficient) &&
                std::isfinite(result.residual),
        "Celata2007 terminal-velocity solve did not converge to a representable result.");
    require(options.gate == QbmmApplicabilityGate::ReportOnly || result.within_experimental_range,
        "Celata2007 terminal slip is outside the experimental diameter, Reynolds or Eotvos range.");

    evaluation.velocity = (options.gravity_m_per_s2 / g) * -result.velocity;
    evaluation.speed = result.velocity;
    evaluation.reynolds = result.reynolds;
    evaluation.eotvos = result.eotvos;
    evaluation.drag_coefficient = result.drag_coefficient;
    evaluation.within_experimental_range = result.within_experimental_range;
    return evaluation;
}

double family_radius(double volume, double area, double number, Celata2007FamilyRadiusMode mode)
{
    require(positive(volume) && positive(number), "Celata2007 occupied family needs finite positive volume and count.");
    if (mode == Celata2007FamilyRadiusMode::SauterMean)
    {
        require(positive(area), "Celata2007 Sauter radius needs finite positive interfacial area.");
        return binary64::product({3., volume}, area);
    }
    require(mode == Celata2007FamilyRadiusMode::VolumeMean, "Unknown Celata2007 family radius mode.");
    int exponent = 0;
    const auto cubic = binary64::normalized_ratio({3., volume}, {4. * pi, number}, exponent);
    const double radius = std::scalbn(std::cbrt(std::scalbn(cubic.value(), exponent % 3)), exponent / 3);
    require(positive(radius), "Celata2007 volume-mean radius is not representable.");
    return radius;
}

void validate_liquid(const Celata2007QbmmLiquidProperties& liquid)
{
    if (const auto* value = std::get_if<double>(&liquid.mu_l))
        require(positive(*value), "Celata2007 needs positive finite liquid viscosity.");
    else
        require(bool(std::get<1>(liquid.mu_l)), "Celata2007 needs a liquid viscosity evaluator.");

    if (const auto* value = std::get_if<double>(&liquid.sigma))
        require(positive(*value), "Celata2007 needs positive finite surface tension.");
    else
    {
        const auto& law = std::get<1>(liquid.sigma);
        require(law && !law->identically_zero, "Celata2007 needs a positive surface-tension provider.");
    }
}

Celata2007SlipEvaluation evaluate_qbmm(const QbmmNodeSlipInput& input, const SpeciesCatalog& catalog,
    const Celata2007QbmmLiquidProperties& liquid, const Celata2007SlipOptions& options, double rho_g)
{
    require(positive(input.temperature_K), "Celata2007 QBMM needs positive finite gas temperature.");
    const double rho_l = liquid_density(input, catalog);
    const double mu_l =
        std::holds_alternative<double>(liquid.mu_l) ? std::get<double>(liquid.mu_l) : std::get<1>(liquid.mu_l)(input);
    const double sigma = std::holds_alternative<double>(liquid.sigma)
                             ? std::get<double>(liquid.sigma)
                             : std::get<1>(liquid.sigma)->evaluate(input.temperature_K).sigma_N_per_m;
    return evaluate(input.diameter_m * .5, rho_l, rho_g, mu_l, sigma, options);
}
} // namespace celata2007_detail

Celata2007SlipEvaluation evaluate_celata2007_slip(
    double radius, double rho_l, double rho_g, double mu_l, double sigma, const Celata2007SlipOptions& options)
{
    return celata2007_detail::evaluate(radius, rho_l, rho_g, mu_l, sigma, options);
}

Celata2007SlipEvaluation evaluate_celata2007_qbmm_node_slip(const QbmmNodeSlipInput& input,
    const SpeciesCatalog& catalog, const Celata2007QbmmLiquidProperties& liquid, const Celata2007SlipOptions& options)
{
    celata2007_detail::validate_liquid(liquid);
    const double rho_g = celata2007_detail::qbmm_atom_density(input);
    return celata2007_detail::evaluate_qbmm(input, catalog, liquid, options, rho_g);
}

std::shared_ptr<const QbmmNodeSlipLaw> make_celata2007_qbmm_node_slip_law(std::shared_ptr<const SpeciesCatalog> catalog,
    Celata2007QbmmLiquidProperties liquid, Celata2007SlipOptions options, std::string identity, std::uint64_t revision,
    bool bind_body_acceleration)
{
    require(bool(catalog), "Celata2007 QMOM node law requires a catalog.");
    celata2007_detail::validate_options(options);
    celata2007_detail::validate_liquid(liquid);
    const auto gate = magnitude(options.gravity_m_per_s2) == 0. ? QbmmApplicabilityGate::ReportOnly : options.gate;
    QbmmLawMetadata metadata{std::move(identity), revision, QbmmLawKind::NodeSlip,
        "Celata2007 terminal rise of a spherical atom in SI liquid properties", "m/s", gate, true,
        {{QbmmRangeVariable::DiameterM, .5e-3, 4.e-3, {}}}};
    validate_qbmm_law_metadata(metadata, catalog->species().size());
    const auto acceleration = bind_body_acceleration ? std::optional{options.gravity_m_per_s2} : std::nullopt;
    return std::make_shared<const QbmmNodeSlipLaw>(QbmmNodeSlipLaw{std::move(metadata),
        [catalog = std::move(catalog), liquid = std::move(liquid), options, acceleration](
            const QbmmNodeSlipInput& input)
        {
            require(!acceleration || input.body_acceleration_m_per_s2 == acceleration,
                "Celata2007 QMOM node input disagrees with its bound body acceleration.");
            const auto result = evaluate_celata2007_qbmm_node_slip(input, *catalog, liquid, options);
            return std::array{result.velocity.x, result.velocity.y, result.velocity.z};
        },
        acceleration});
}
} // namespace SimpleFluid::Reacting
