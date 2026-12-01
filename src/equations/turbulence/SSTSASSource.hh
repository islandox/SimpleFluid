/**
 * @file SSTSASSource.hh
 * @brief  Local SAS omega source for the existing SST-1994 parent.
 */
#pragma once

#include "equations/turbulence/SSTKOmegaEquation.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <array>
#include <limits>

namespace SimpleFluid
{
/** Dimensionless controls; the timestep passed to evaluate must be physical. */
struct SSTSASOptions
{
    bool enabled = true;
    bool diagnostics = false;
    real_t zeta2 = 3.51;
    real_t sigma_phi = 2.0 / 3.0;
    real_t c = 2.0;
    real_t cs = 0.11;
    real_t delta_multiplier = 1.0;
    bool time_limiter = true;
    real_t cap_time_fraction = 0.1;
};

/** Supplied invariants, independent of mesh operations and FV integration. */
struct SSTSASInputs
{
    KOmegaState state;
    real_t strain_squared = 0; ///< 2 S_ij S_ij, in 1/s2.
    real_t velocity_laplacian_magnitude = 0; ///< |laplacian(U)|, in 1/(m s).
    real_t grad_k_magnitude = 0; ///< |grad(k)|, in m/s2.
    real_t grad_omega_magnitude = 0; ///< |grad(omega)|, in 1/(m s).
    real_t delta = 1; ///< Filter width in m.
    real_t time_step = 1; ///< Physical timestep in s.
    real_t beta_star = 0.09;
    real_t beta = 0.075;
    real_t gamma = 0.5531666666666667;
    real_t kappa = 0.41; ///< The active parent coefficient, also coordinated with walls.
};

/** @brief Evaluated local SAS length scales, source terms, and limiter flags.
 *
 * Lengths are in metres and `production`, `damping`, `Q_raw`, and
 * `Q_applied` are in 1/s2. `Q_raw` already uses the grid-limited length scale
 * `Lvk`; `Q_applied` adds the optional timestep cap to that source.
 * `values()` returns the eleven values in declaration order, with limiter
 * booleans converted to 0/1.
 */
struct SSTSASResult
{
    real_t L{}, Lvk_flow{}, Lvk_grid{}, Lvk{}, delta{};
    real_t production{}, damping{}, Q_raw{}, Q_applied{};
    bool grid_limiter_active{}, time_limiter_active{};
    std::array<real_t, 11> values() const
    {
        return {L, Lvk_flow, Lvk_grid, Lvk, delta, production, damping,
                Q_raw, Q_applied, real_t(grid_limiter_active), real_t(time_limiter_active)};
    }
};

/** Global owned-cell statistics for the source assembled in the accepted step. */
struct SSTSASStatistics
{
    bool valid = false; ///< False before an accepted step or after a field-only restart.
    real_t active_cell_fraction{}, cap_active_cell_fraction{}; ///< Strict Q>0 and Qraw>cap.
    real_t min_source{}, max_source{}; ///< Applied source, in 1/s2.
    real_t volume_mean_source{}, volume_integrated_source{}; ///< 1/s2 and m3/s2.
    real_t active_volume_fraction{}, cap_active_volume_fraction{};
};

/**
 * Algebra reference: OpenFOAM Foundation v13 kOmegaSSTSAS::Qsas.
 * No OpenFOAM code or parent closure is imported. See docs/modeling/sst_sas.md.
 */
class SSTSASSource
{
public:
    explicit SSTSASSource(SSTSASOptions options = {}) : d_options(options)
    {
        for (const auto value : {options.zeta2, options.sigma_phi, options.cs,
                                options.delta_multiplier, options.cap_time_fraction})
            turbulence_detail::require_positive(value, "SAS coefficient");
        turbulence_detail::require_non_negative(options.c, "SAS damping coefficient");
    }

    real_t filter_width(real_t volume) const
    {
        turbulence_detail::require_positive(volume, "SAS cell volume");
        int exponent;
        const auto width =
            detail::binary64::normalized_ratio({d_options.delta_multiplier, std::cbrt(volume)}, {}, exponent);
        return checked(width.value(), exponent);
    }

    SSTSASResult evaluate(const SSTSASInputs& in) const
    {
        turbulence_detail::validate(in.state);
        for (const auto value : {in.delta, in.time_step, in.beta_star, in.beta, in.gamma, in.kappa})
            turbulence_detail::require_positive(value, "SAS positive input");
        for (const auto value : {in.strain_squared, in.velocity_laplacian_magnitude,
                                in.grad_k_magnitude, in.grad_omega_magnitude})
            turbulence_detail::require_non_negative(value, "SAS invariant");
        using detail::binary64::normalized_ratio;
        // Keep the sign of beta - gamma*beta_star even when the product
        // or the subsequent ratio cannot be materialized in binary64.
        int beta_exponent, star_exponent, gamma_exponent;
        const double beta = std::frexp(in.beta, &beta_exponent);
        const double star = std::frexp(in.beta_star, &star_exponent);
        const double gamma = std::frexp(in.gamma, &gamma_exponent);
        const int scale = std::max(beta_exponent, star_exponent + gamma_exponent);
        const double margin = std::fma(-std::scalbn(gamma, star_exponent + gamma_exponent - scale), star,
            std::scalbn(beta, beta_exponent - scale));
        if (!(margin > 0))
            throw std::invalid_argument("SAS requires beta/beta_star - gamma > 0.");

        SSTSASResult out;
        if (!d_options.enabled)
            return out;

        const double k = in.state.k, omega = in.state.omega;
        const double s = std::sqrt(in.strain_squared), h = in.velocity_laplacian_magnitude;
        int length_exponent, grid_exponent, flow_exponent = 0;
        const double length =
            normalized_ratio({std::sqrt(k)}, {std::sqrt(std::sqrt(in.beta_star)), omega}, length_exponent).value();
        int root_exponent;
        double root = normalized_ratio({in.kappa, d_options.zeta2, star}, {margin}, root_exponent).value();
        root_exponent += star_exponent - scale;
        if (root_exponent % 2 != 0)
        {
            root *= 2;
            --root_exponent;
        }
        const double grid = normalized_ratio({d_options.cs, in.delta, std::sqrt(root)}, {}, grid_exponent).value();
        grid_exponent += root_exponent / 2;

        // The zero-curvature limit has unbounded flow length and zero production.
        const double flow = h == 0 ? 0 : normalized_ratio({in.kappa, s}, {h}, flow_exponent).value();
        out.grid_limiter_active = h != 0 && greater(grid, grid_exponent, flow, flow_exponent);
        int production_exponent = 0;
        detail::CompensatedSum<double> production;
        if (h != 0 && s != 0)
        {
            if (out.grid_limiter_active)
            {
                production = normalized_ratio(
                    {d_options.zeta2, in.kappa, length, length, s, s}, {grid, grid}, production_exponent);
                production_exponent += 2 * (length_exponent - grid_exponent);
            }
            else
            {
                production = normalized_ratio({d_options.zeta2, length, length, h, h}, {in.kappa}, production_exponent);
                production_exponent += 2 * length_exponent;
            }
        }
        int k_gradient_exponent, omega_gradient_exponent;
        const double k_gradient = normalized_ratio({in.grad_k_magnitude}, {k}, k_gradient_exponent).value();
        const double omega_gradient =
            normalized_ratio({in.grad_omega_magnitude}, {omega}, omega_gradient_exponent).value();
        const bool use_k = greater(k_gradient, k_gradient_exponent, omega_gradient, omega_gradient_exponent);
        const double gradient = use_k ? k_gradient : omega_gradient;
        int damping_exponent;
        const auto damping =
            normalized_ratio({2, d_options.c, k, gradient, gradient}, {d_options.sigma_phi}, damping_exponent);
        damping_exponent += 2 * (use_k ? k_gradient_exponent : omega_gradient_exponent);

        // Subtract the product terms at a common scale before rounding the
        // source or comparing it to the time cap.
        const int raw_exponent = damping.value() == 0      ? production_exponent
                                 : production.value() == 0 ? damping_exponent
                                                           : std::max(production_exponent, damping_exponent);
        detail::CompensatedSum<double> difference;
        for (const double part : production.components())
            difference += std::scalbn(part, production_exponent - raw_exponent);
        for (const double part : damping.components())
            difference += -std::scalbn(part, damping_exponent - raw_exponent);
        const double raw = std::max(difference.value(), 0.);
        int cap_exponent;
        const double cap = normalized_ratio({omega}, {d_options.cap_time_fraction, in.time_step}, cap_exponent).value();
        out.L = checked(length, length_exponent);
        // Largest finite real encodes an unbounded flow length.
        out.Lvk_flow = h == 0 ? std::numeric_limits<real_t>::max()
                              : std::min(std::scalbn(flow, flow_exponent), std::numeric_limits<real_t>::max());
        out.Lvk_grid = checked(grid, grid_exponent);
        out.Lvk = std::max(out.Lvk_flow, out.Lvk_grid);
        out.delta = in.delta;
        out.production = checked(production.value(), production_exponent);
        out.damping = checked(damping.value(), damping_exponent);
        out.Q_raw = checked(raw, raw_exponent);
        out.time_limiter_active = d_options.time_limiter && greater(raw, raw_exponent, cap, cap_exponent);
        out.Q_applied = out.time_limiter_active ? checked(cap, cap_exponent) : out.Q_raw;
        return out;
    }

private:
    static bool greater(double a, int a_exponent, double b, int b_exponent)
    {
        if (a == 0 || b == 0)
            return a > b;
        int a_shift, b_shift;
        a = std::frexp(a, &a_shift);
        b = std::frexp(b, &b_shift);
        const int ae = a_exponent + a_shift, be = b_exponent + b_shift;
        return ae == be ? a > b : ae > be;
    }

    static real_t checked(double value, int exponent)
    {
        try
        {
            return detail::binary64::checked_scale(value, exponent);
        }
        catch (const std::invalid_argument&)
        {
            throw std::overflow_error("SAS result is not representable.");
        }
    }
    SSTSASOptions d_options;
};
} // namespace SimpleFluid
