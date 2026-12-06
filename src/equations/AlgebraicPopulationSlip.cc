#include "equations/details/AlgebraicPopulationSlip.hh"

#include "MoM/QbmmCapillaryThermodynamics.hh"
#include "equations/details/Celata2007Slip.hh"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting
{
namespace
{
void require(bool condition, const char* message)
{
    if (!condition)
        throw std::invalid_argument(message);
}

bool positive(double value)
{
    return std::isfinite(value) && value > 0.;
}

bool needs_surface_tension(AlgebraicBubbleSlipModel model) noexcept
{
    return model != AlgebraicBubbleSlipModel::Stokes && model != AlgebraicBubbleSlipModel::SchillerNaumann;
}
} // namespace

namespace algebraic_slip_detail
{
void validate_options(const AlgebraicSlipOptions& options)
{
    if (options.model < AlgebraicBubbleSlipModel::Celata2007 ||
        options.model > AlgebraicBubbleSlipModel::Tomiyama1998FullyContaminated ||
        (options.gate != QbmmApplicabilityGate::ReportOnly && options.gate != QbmmApplicabilityGate::RejectOutside))
        throw std::invalid_argument("Unknown algebraic bubble slip model or applicability gate.");
    const auto& gravity = options.gravity_m_per_s2;
    if (!(std::isfinite(gravity.x) && std::isfinite(gravity.y) && std::isfinite(gravity.z) &&
            std::isfinite(std::hypot(gravity.x, gravity.y, gravity.z))) ||
        options.max_iterations < 1 || !(std::isfinite(options.relative_tolerance) && options.relative_tolerance > 0.))
        throw std::invalid_argument("Algebraic slip requires finite gravity and positive terminal-solve controls.");
    const auto& rz = options.richardson_zaki;
    const bool relative = rz.mode == RichardsonZakiMode::RelativeVelocity;
    if (!relative && rz.mode != RichardsonZakiMode::DirectExponent)
        throw std::invalid_argument("Unknown Richardson–Zaki exponent mode.");
    if (const auto n = rz.constant_exponent; n && !(std::isfinite(*n) && *n >= (relative ? 1. : 0.)))
        throw std::invalid_argument("Richardson–Zaki exponent must be finite and must not amplify slip.");
    if (const auto cap = rz.maximum_void_fraction; cap && !(std::isfinite(*cap) && *cap > 0. && *cap < 1.))
        throw std::invalid_argument("Richardson–Zaki applicability cap must be strictly between zero and one.");
}

void validate_liquid(const AlgebraicQbmmLiquidProperties& liquid, AlgebraicBubbleSlipModel model)
{
    if (const auto* value = std::get_if<double>(&liquid.mu_l))
        require(positive(*value), "Algebraic QMOM slip needs positive finite liquid viscosity.");
    else
        require(bool(std::get<1>(liquid.mu_l)), "Algebraic QMOM slip needs a liquid viscosity evaluator.");

    require(liquid.sigma || !needs_surface_tension(model), "This algebraic QMOM slip model needs surface tension.");
    if (!liquid.sigma)
        return;
    if (const auto* value = std::get_if<double>(&*liquid.sigma))
        require(positive(*value), "Algebraic QMOM slip needs positive finite surface tension.");
    else
    {
        const auto& law = std::get<1>(*liquid.sigma);
        require(law && !law->identically_zero, "Algebraic QMOM slip needs a positive surface-tension provider.");
    }
}

AlgebraicSlipEvaluation evaluate_qbmm(const QbmmNodeSlipInput& input, const SpeciesCatalog& catalog,
    const AlgebraicQbmmLiquidProperties& liquid, const AlgebraicSlipOptions& options, double rho_g)
{
    require(positive(input.temperature_K), "Algebraic QMOM slip needs positive finite gas temperature.");
    const double rho_l = celata2007_detail::liquid_density(input, catalog);
    const auto* constant_viscosity = std::get_if<double>(&liquid.mu_l);
    const double mu_l = constant_viscosity ? *constant_viscosity : std::get<1>(liquid.mu_l)(input);
    std::optional<double> sigma;
    if (liquid.sigma)
    {
        const auto* constant_tension = std::get_if<double>(&*liquid.sigma);
        sigma = constant_tension ? *constant_tension
                                 : std::get<1>(*liquid.sigma)->evaluate(input.temperature_K).sigma_N_per_m;
    }
    return evaluate_algebraic_bubble_slip(
        input.diameter_m * .5, rho_l, rho_g, mu_l, sigma, input.gas_volume_fraction, options);
}
} // namespace algebraic_slip_detail

AlgebraicSlipEvaluation evaluate_algebraic_bubble_slip(double radius, double rho_l, double rho_g, double mu_l,
    std::optional<double> sigma, double gas_volume_fraction, const AlgebraicSlipOptions& options)
{
    algebraic_slip_detail::validate_options(options);
    if (!(std::isfinite(gas_volume_fraction) && gas_volume_fraction >= 0. && gas_volume_fraction < 1.))
        throw std::invalid_argument("Algebraic bubble slip requires a finite gas volume fraction in [0, 1).");

    const auto& gravity = options.gravity_m_per_s2;
    const double g = std::hypot(gravity.x, gravity.y, gravity.z);
    const double diameter = 2. * radius;
    if (!std::isfinite(diameter))
        throw std::invalid_argument("Algebraic bubble diameter is outside the representable range.");
    const auto terminal = solve_algebraic_bubble_terminal_velocity(
        options.model, radius, rho_l, rho_g, mu_l, sigma, g, options.max_iterations, options.relative_tolerance);
    const auto& rz = options.richardson_zaki;
    const bool allowed_by_alpha = !rz.maximum_void_fraction || gas_volume_fraction <= *rz.maximum_void_fraction;
    if (options.gate == QbmmApplicabilityGate::RejectOutside &&
        (!allowed_by_alpha || (g > 0. && !terminal.within_experimental_range)))
        throw std::invalid_argument("Algebraic bubble slip is outside its experimental applicability range.");

    AlgebraicSlipEvaluation result{.speed = terminal.speed,
        .terminal_speed = terminal.speed,
        .gas_volume_fraction = gas_volume_fraction,
        .radius = radius,
        .diameter = diameter,
        .rho_l = rho_l,
        .rho_g = rho_g,
        .mu_l = mu_l,
        .sigma = sigma.value_or(0.),
        .reynolds = terminal.reynolds,
        .eotvos = terminal.eotvos,
        .morton = terminal.morton,
        .drag_coefficient = terminal.drag_coefficient,
        .within_experimental_range = terminal.within_experimental_range && allowed_by_alpha,
        .occupied = true};
    if (rz.enabled)
    {
        const double n = rz.constant_exponent ? *rz.constant_exponent : richardson_zaki_exponent(terminal.reynolds);
        result.richardson_zaki_exponent = n;
        const double power = rz.mode == RichardsonZakiMode::RelativeVelocity ? n - 1. : n;
        if (gas_volume_fraction != 0. && power != 0.)
        {
            const double logarithm = power * std::log1p(-gas_volume_fraction);
            result.hindrance_factor = std::exp(logarithm);
            if (terminal.speed > 0. && result.hindrance_factor < std::numeric_limits<double>::min())
                result.speed = std::exp(std::log(terminal.speed) + logarithm);
            else
                result.speed = terminal.speed * result.hindrance_factor;
        }
    }
    if (g > 0.)
        result.velocity = (gravity / g) * -result.speed;
    return result;
}

AlgebraicSlipEvaluation evaluate_algebraic_qbmm_node_slip(const QbmmNodeSlipInput& input, const SpeciesCatalog& catalog,
    const AlgebraicQbmmLiquidProperties& liquid, const AlgebraicSlipOptions& options)
{
    algebraic_slip_detail::validate_options(options);
    algebraic_slip_detail::validate_liquid(liquid, options.model);
    const double rho_g = celata2007_detail::qbmm_atom_density(input);
    return algebraic_slip_detail::evaluate_qbmm(input, catalog, liquid, options, rho_g);
}

std::shared_ptr<const QbmmNodeSlipLaw> make_algebraic_qbmm_node_slip_law(std::shared_ptr<const SpeciesCatalog> catalog,
    AlgebraicQbmmLiquidProperties liquid, AlgebraicSlipOptions options, std::string identity, std::uint64_t revision,
    bool bind_body_acceleration)
{
    require(bool(catalog), "Algebraic QMOM node slip needs a catalog.");
    algebraic_slip_detail::validate_options(options);
    algebraic_slip_detail::validate_liquid(liquid, options.model);
    const auto gate = options.gravity_m_per_s2 == vec3<double>{} ? QbmmApplicabilityGate::ReportOnly : options.gate;
    QbmmLawMetadata metadata{std::move(identity), revision, QbmmLawKind::NodeSlip,
        "Algebraic terminal rise of a spherical atom using SI liquid properties and total gas volume fraction", "m/s",
        gate, true, {}};
    if (options.model == AlgebraicBubbleSlipModel::Celata2007)
        metadata.ranges.push_back({QbmmRangeVariable::DiameterM, .5e-3, 4.e-3, {}});
    validate_qbmm_law_metadata(metadata, catalog->species().size());
    const auto acceleration = bind_body_acceleration ? std::optional{options.gravity_m_per_s2} : std::nullopt;
    return std::make_shared<const QbmmNodeSlipLaw>(QbmmNodeSlipLaw{std::move(metadata),
        [catalog = std::move(catalog), liquid = std::move(liquid), options, acceleration](
            const QbmmNodeSlipInput& input)
        {
            require(!acceleration || input.body_acceleration_m_per_s2 == acceleration,
                "Algebraic QMOM node input disagrees with its bound body acceleration.");
            const auto result = evaluate_algebraic_qbmm_node_slip(input, *catalog, liquid, options);
            return std::array{result.velocity.x, result.velocity.y, result.velocity.z};
        },
        acceleration});
}
} // namespace SimpleFluid::Reacting
