#include "equations/BubbleAlgebraicSlip.hh"

#include "equations/ReactingGasProperties.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <tuple>

namespace SimpleFluid::Reacting
{
namespace
{
using Model = AlgebraicBubbleSlipModel;
using BubbleGasPhysics::require_non_negative;
using BubbleGasPhysics::require_positive;

struct ScaledValue
{
    double fraction;
    int exponent;
};

ScaledValue scaled_ratio(
    std::initializer_list<double> factors, std::initializer_list<double> divisors = {}, int exponent_offset = 0)
{
    int exponent, shift;
    const double ratio = detail::binary64::normalized_ratio(factors, divisors, exponent).value();
    const double fraction = std::frexp(ratio, &shift);
    return {fraction, exponent + shift + exponent_offset};
}

bool scaled_less(ScaledValue a, ScaledValue b)
{
    if (a.fraction == 0. || b.fraction == 0.)
        return a.fraction < b.fraction;
    return std::tie(a.exponent, a.fraction) < std::tie(b.exponent, b.fraction);
}

double represented_value(ScaledValue value, const char* name)
{
    try
    {
        return detail::binary64::checked_scale(value.fraction, value.exponent);
    }
    catch (const std::invalid_argument&)
    {
        throw std::domain_error(std::string(name) + " is outside the representable range.");
    }
}

bool needs_surface_tension(Model model)
{
    switch (model)
    {
        case Model::Stokes:
        case Model::SchillerNaumann:
            return false;
        case Model::Celata2007:
        case Model::Tomiyama1998Pure:
        case Model::Tomiyama1998SlightlyContaminated:
        case Model::Tomiyama1998FullyContaminated:
            return true;
    }
    throw std::invalid_argument("Unknown algebraic bubble slip model.");
}

ScaledValue drag_coefficient(Model model, double reynolds, double eotvos)
{
    if (model == Model::Stokes)
        return scaled_ratio({24.}, {reynolds});

    const double correction = 1. + .15 * std::pow(reynolds, .687);
    switch (model)
    {
        case Model::SchillerNaumann:
            return std::max(scaled_ratio({24. * correction}, {reynolds}), scaled_ratio({.44}), scaled_less);
        case Model::Tomiyama1998Pure:
        case Model::Tomiyama1998SlightlyContaminated:
        case Model::Tomiyama1998FullyContaminated: {
            double numerator = 24. * correction;
            if (model == Model::Tomiyama1998Pure)
                numerator = std::min(16. * correction, 48.);
            else if (model == Model::Tomiyama1998SlightlyContaminated)
                numerator = std::min(numerator, 72.);

            const auto deformation = scaled_ratio({8. / 3., eotvos}, {eotvos + 4.});
            return std::max(scaled_ratio({numerator}, {reynolds}), deformation, scaled_less);
        }
        case Model::Stokes:
        case Model::Celata2007:
            break;
    }
    throw std::invalid_argument("Unknown algebraic bubble drag model.");
}

double relative_residual(ScaledValue force, ScaledValue target)
{
    int shift;
    const double fraction = std::frexp(force.fraction / target.fraction, &shift);
    const int exponent = force.exponent - target.exponent + shift;
    if (exponent > std::numeric_limits<double>::max_exponent)
        return std::numeric_limits<double>::infinity();
    if (exponent < -std::numeric_limits<double>::digits)
        return -1.;
    return std::scalbn(fraction, exponent) - 1.;
}

double solve_reynolds(Model model, double eotvos, ScaledValue target, int max_iterations, double relative_tolerance)
{
    // All drag branches give a strictly increasing C_D(Re) Re². Evaluate the
    // force in scaled units so the bracket can span the positive binary64 range.
    const auto residual = [&](double reynolds)
    {
        const auto drag = drag_coefficient(model, reynolds, eotvos);
        return relative_residual(scaled_ratio({reynolds, reynolds, drag.fraction}, {}, drag.exponent), target);
    };
    double lower = std::numeric_limits<double>::denorm_min();
    double upper = std::numeric_limits<double>::max();
    const double lower_residual = residual(lower);
    const double upper_residual = residual(upper);
    if (lower_residual == 0.)
        return lower;
    if (upper_residual == 0.)
        return upper;
    if (lower_residual > 0. || upper_residual < 0.)
        throw std::domain_error("Terminal bubble Reynolds number is outside the representable range.");

    for (int iteration = 0; iteration < max_iterations; ++iteration)
    {
        int lower_exponent, upper_exponent;
        std::frexp(lower, &lower_exponent);
        std::frexp(upper, &upper_exponent);
        // Bisect exponents first for a wide bracket, then bisect Reynolds number.
        const double midpoint = upper_exponent - lower_exponent > 1
                                    ? std::scalbn(.75, std::midpoint(lower_exponent, upper_exponent))
                                    : std::midpoint(lower, upper);
        const double value = residual(midpoint);
        if (std::abs(value) <= relative_tolerance)
            return midpoint;
        if (midpoint == lower || midpoint == upper)
            break;
        if (value < 0.)
            lower = midpoint;
        else
            upper = midpoint;
    }
    throw std::runtime_error("Algebraic bubble terminal-velocity solve did not converge.");
}

} // namespace

double algebraic_bubble_drag_coefficient(Model model, double reynolds, double eotvos)
{
    require_positive(reynolds, "bubble Reynolds number");
    require_non_negative(eotvos, "bubble Eotvos number");
    if (model == Model::Celata2007)
    {
        const double drag = BubbleGasPhysics::celata2007_drag_coefficient(reynolds, eotvos);
        if (!std::isfinite(drag) || drag <= 0.)
            throw std::domain_error("Celata2007 drag coefficient is outside the representable range.");
        return drag;
    }
    return represented_value(drag_coefficient(model, reynolds, eotvos), "Bubble drag coefficient");
}

AlgebraicBubbleTerminalResult solve_algebraic_bubble_terminal_velocity(Model model, double radius, double rho_l,
    double rho_g, double mu_l, std::optional<double> sigma, double gravity, int max_iterations,
    double relative_tolerance)
{
    if (needs_surface_tension(model) && !sigma)
        throw std::invalid_argument("Selected bubble drag model requires surface tension.");
    if (sigma)
        require_positive(*sigma, "surface tension");
    require_positive(radius, "bubble radius");
    require_positive(rho_l, "liquid density");
    require_non_negative(rho_g, "gas density");
    require_positive(mu_l, "liquid dynamic viscosity");
    require_non_negative(gravity, "gravity magnitude");
    require_positive(relative_tolerance, "bubble terminal-velocity tolerance");
    if (rho_g >= rho_l)
        throw std::invalid_argument("Bubble gas density must be less than liquid density.");
    if (max_iterations < 1)
        throw std::invalid_argument("Bubble terminal-velocity iteration limit must be positive.");
    if (gravity == 0.)
        return {};

    const double density_difference = rho_l - rho_g;
    AlgebraicBubbleTerminalResult result;
    if (sigma)
    {
        const auto morton =
            scaled_ratio({gravity, density_difference, mu_l, mu_l, mu_l, mu_l}, {rho_l, rho_l, *sigma, *sigma, *sigma});
        try
        {
            result.morton = represented_value(morton, "Bubble Morton number");
        }
        catch (const std::domain_error&)
        {
            if (model != Model::Celata2007)
                throw;
        }
    }
    if (model == Model::Celata2007)
    {
        const auto celata = BubbleGasPhysics::celata2007_bubble_rise_velocity(
            radius, rho_l, rho_g, mu_l, *sigma, gravity, max_iterations, relative_tolerance);
        if (!celata.converged || !std::isfinite(celata.velocity) || celata.velocity <= 0. ||
            !std::isfinite(celata.reynolds) || celata.reynolds <= 0. || !std::isfinite(celata.eotvos) ||
            !std::isfinite(celata.drag_coefficient) || celata.drag_coefficient <= 0. || !std::isfinite(celata.residual))
            throw std::runtime_error("Celata2007 terminal-velocity solve did not converge to a representable result.");
        return {celata.velocity, celata.reynolds, celata.eotvos, result.morton, celata.drag_coefficient,
            celata.within_experimental_range};
    }
    if (sigma)
        result.eotvos = represented_value(
            scaled_ratio({4., gravity, radius, radius, density_difference}, {*sigma}), "Bubble Eotvos number");

    if (model == Model::Stokes)
    {
        result.speed = represented_value(
            scaled_ratio({2. / 9., radius, radius, density_difference, gravity}, {mu_l}), "Stokes terminal speed");
        result.reynolds =
            represented_value(scaled_ratio({2., rho_l, result.speed, radius}, {mu_l}), "Bubble Reynolds number");
        result.within_experimental_range = result.reynolds <= 1.;
    }
    else
    {
        // C_D u² = (8/3) r g (rho_l-rho_g) / rho_l, with Re = 2 rho_l r u / mu_l.
        const auto target =
            scaled_ratio({32. / 3., rho_l, density_difference, gravity, radius, radius, radius}, {mu_l, mu_l});
        result.reynolds = solve_reynolds(model, result.eotvos, target, max_iterations, relative_tolerance);
        result.speed =
            represented_value(scaled_ratio({result.reynolds, mu_l}, {2., rho_l, radius}), "Bubble terminal speed");
        if (model == Model::SchillerNaumann)
            result.within_experimental_range = result.reynolds <= 1000.;
        else
            result.within_experimental_range = result.reynolds >= .001 && result.reynolds <= 1.e5 &&
                                               result.eotvos >= .01 && result.eotvos <= 1000. &&
                                               result.morton >= 1.e-14 && result.morton <= 1.e7;
    }
    result.drag_coefficient = algebraic_bubble_drag_coefficient(model, result.reynolds, result.eotvos);
    return result;
}

double richardson_zaki_exponent(double reynolds)
{
    require_non_negative(reynolds, "bubble Reynolds number");
    if (reynolds < .2)
        return 4.65;
    if (reynolds < 1.)
        return 4.35 * std::pow(reynolds, -.03);
    if (reynolds < 500.)
        return 4.45 * std::pow(reynolds, -.1);
    return 2.39;
}

} // namespace SimpleFluid::Reacting
