/** @file EqmomRigidFilmBounds.hh
 * @brief Conservative ideal-gas Celata / rigid Feng-Michaelides enclosure.
 */
#pragma once
#include "MoM/details/EqmomPopulationStepper.hh"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <numbers>

namespace SimpleFluid::Reacting::eqmom_source_detail
{
// For the ideal capillary law with solve_bubble_radius's default residual
// tolerance. The slip and transfer liquid properties may differ.
struct SIMPLEFLUID_EQUATIONS_LOCAL RigidFilmBounds
{
    double diffusivity, density, viscosity, molar_mass, temperature, pressure, tension, henry;
    double slip_density, slip_viscosity, gravity, slip_tolerance = 1e-10;
    double coefficient_factor = 1.;

    std::optional<FrozenMassFilmLaw::Bounds> operator()(double a, double b, std::uint32_t) const noexcept
    {
        // Keep the proof in the normal range, including dimensionless groups.
        if (std::fegetround() != FE_TONEAREST ||
            !(1e-40 <= a && a <= b && b <= 1. && slip_tolerance > 0 && slip_tolerance <= 1e-6))
            return {};
        for (double x : {diffusivity, density, viscosity, molar_mass, temperature, pressure, tension, henry,
                 slip_density, slip_viscosity, gravity, coefficient_factor})
            if (!(1e-16 <= x && x <= 1e12))
                return {};

        constexpr double pi = std::numbers::pi, R = 8.31446261815324, sphere = 4 * pi / 3;
        const double laplace = 2 * tension;
        const auto rhs = [&](double mass) { return mass / molar_mass * R * temperature; };
        const auto seed = [&](double target)
        { return std::min(std::cbrt(target / sphere / pressure), std::sqrt(target / sphere / laplace)); };
        const auto polynomial = [&](double r) { return sphere * r * r * (pressure * r + laplace); };
        // Monotone positive polynomial. Validate both bracket ends directly,
        // with slack beyond the 1e-12 residual and binary64 evaluation error.
        const double lo = .5 * seed(rhs(a)), hi = 1.000001 * seed(rhs(b));
        if (!(1e-16 <= lo && lo < hi && hi <= 1 && polynomial(lo) < rhs(a) * (1 - 1e-9) &&
                polynomial(hi) > rhs(b) * (1 + 1e-9)))
            return {};
        const double pmax = pressure + laplace / lo;
        if (!(pmax * molar_mass / (R * temperature) < .999999 * slip_density))
            return {};

        // Cd >= 24/Re regardless of which Celata drag wins. Substitution
        // into Cd*u^2 <= (1+tol)*8*r*g/3 gives the Stokes upper envelope.
        // 1e-5 covers the allowed force residual plus rounding in both Re's.
        const double vmax = 1.00001 * (2. / 9.) * slip_density * gravity * hi * hi / slip_viscosity;
        const double re = 2 * density * vmax * hi / viscosity;
        const double pe = re * (viscosity / (density * diffusivity));
        if (!(re < 1 && pe <= 10000))
            return {};

        // Enclose the union of the rigid Sherwood branches, including
        // both convex blends. On [0,1], -x^2 log x <= 1/(2e). The middle
        // branch is <8 through 250, the high fit <26 through 10000.
        // No monotonicity assumption on velocity or on Sh/r.
        const double sh_max = pe <= 1 ? 3. : pe <= 200 ? 8. : 32.;
        constexpr double down = 1 - 1e-9, up = 1 + 1e-9;
        return FrozenMassFilmLaw::Bounds{{down * coefficient_factor * diffusivity / (2 * hi), down * 4 * pi * lo * lo,
                                             down * henry * (pressure + laplace / hi)},
            {up * coefficient_factor * sh_max * diffusivity / (2 * lo), up * 4 * pi * hi * hi, up * henry * pmax}};
    }
};
} // namespace SimpleFluid::Reacting::eqmom_source_detail
