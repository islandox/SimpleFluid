#include "solvers/details/LowMachQbmmAlgebraicSlip.hh"

#include "equations/CollectiveValidation.hh"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
namespace algebraic_slip_detail
{
bool needs_surface_tension(AlgebraicBubbleSlipModel model) noexcept
{
    return model != AlgebraicBubbleSlipModel::Stokes && model != AlgebraicBubbleSlipModel::SchillerNaumann;
}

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

void validate_collective_options(
    const EqmomMesh& mesh, const AlgebraicSlipOptions& options, AlgebraicFamilyRadiusMode mode)
{
    using collective_detail::require_uniform_value;
    collective_detail::collective_local_validation(mesh, "Algebraic drift options",
        [&]
        {
            validate_options(options);
            if (mode != AlgebraicFamilyRadiusMode::VolumeMean && mode != AlgebraicFamilyRadiusMode::SauterMean)
                throw std::invalid_argument("Unknown algebraic family radius mode.");
        });
    for (std::size_t axis = 0; axis < 3; ++axis)
        require_uniform_value(mesh, options.gravity_m_per_s2.component(axis), "Algebraic drift gravity");
    require_uniform_value(mesh, static_cast<int>(options.gate), "Algebraic drift gate");
    require_uniform_value(mesh, static_cast<int>(options.model), "Algebraic drift model");
    require_uniform_value(mesh, options.max_iterations, "Algebraic drift iteration limit");
    require_uniform_value(mesh, options.relative_tolerance, "Algebraic drift tolerance");
    require_uniform_value(mesh, static_cast<int>(mode), "Algebraic family radius mode");
    const auto& rz = options.richardson_zaki;
    require_uniform_value(mesh, int(rz.enabled), "Richardson–Zaki activation");
    require_uniform_value(mesh, static_cast<int>(rz.mode), "Richardson–Zaki mode");
    require_uniform_value(mesh, rz.constant_exponent.value_or(-1.), "Richardson–Zaki constant exponent");
    require_uniform_value(mesh, rz.maximum_void_fraction.value_or(-1.), "Richardson–Zaki applicability cap");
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
} // namespace SimpleFluid::Reacting
