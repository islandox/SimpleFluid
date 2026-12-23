/** @file LowMachQbmmLinearLimiter.cc
 *  @brief Donor trace reconstruction, certification, and upstream packet return.
 */
#include "solvers/details/LowMachQbmmLinearTransportDetail.hh"

#include "solvers/details/LowMachQbmmCapillaryRecovery.hh"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace SimpleFluid::Reacting::qbmm_linear_detail::implementation
{
using namespace qbmm_explicit_detail;

namespace
{

// Compare two products in a common binary scale when either product or
// its FMA residual could leave the normal range. The caller uses only the
// sign or the ratio to the sum of the magnitudes.
double cross_difference(double a, double b, double c, double d, double* gross = nullptr)
{
    double left = a * b, right = c * d;
    if (!product_has_range(left, a, b) || !product_has_range(right, c, d) ||
        (gross && std::max(std::abs(left), std::abs(right)) > std::numeric_limits<double>::max() / 2.))
    {
        // Match like factors so both cross-products receive the same scale.
        const int a_shift = std::ilogb(std::max(std::abs(a), std::abs(c)));
        const int b_shift = std::ilogb(std::max(std::abs(b), std::abs(d)));
        a = std::scalbn(a, -a_shift);
        c = std::scalbn(c, -a_shift);
        b = std::scalbn(b, -b_shift);
        d = std::scalbn(d, -b_shift);
        left = a * b;
        right = c * d;
    }
    if (gross)
        *gross = std::abs(left) + std::abs(right);
    return product_difference(a, b, c, d, left, right);
}

Accumulator material_mass_terms(const QbmmPopulationSchema& family, std::span<const double> moles)
{
    return qbmm_explicit_detail::material_mass_terms(moles, family.catalog());
}

void check_material_block(const QbmmPopulationSchema& family, Block& block)
{
    block[H1] = family.scaled_mass(moles(block));
    const auto moments = std::span(block).first(H3 + 1);
    require(std::ranges::all_of(moments, [](double value) { return std::isfinite(value) && value > 0; }) ||
                std::ranges::all_of(moments, [](double value) { return value == 0; }),
        "A represented QBMM linear material block must have coincident positive moments or exact absence.");
    require(std::isfinite(block[U]) && (block[H0] != 0 || block[U] == 0),
        "A represented QBMM linear vacuum must have zero energy.");
}

} // namespace

double material_mass(const QbmmPopulationSchema& family, std::span<const double> moles)
{
    return material_mass_terms(family, moles).value();
}

std::span<const double> moles(const Block& block)
{
    return std::span(block).subspan(FirstSpecies);
}

void store_block(Flow::CellState& stock, size_t phase, const Block& block)
{
    *stock.phase_numbers[phase] = block[H0];
    *stock.qbmm_shape[phase] = {block[H2], block[H3]};
    stock.phases[phase].internal_energy = block[U];
    std::ranges::copy(moles(block), stock.phases[phase].moles.begin());
}

void check_realizable(const QbmmPopulationSchema& family, Block& block, const char* context)
{
    check_material_block(family, block);
    const auto quadrature = invert_qbmm_moments({block[H0], block[H1], block[H2], block[H3]});
    if (!quadrature.valid())
    {
        std::ostringstream message;
        message << "QBMM linear " << context << " is not realizable (" << qbmm_inversion_status_name(quadrature.status)
                << "). H0 through H3 = " << std::setprecision(std::numeric_limits<double>::max_digits10) << block[H0]
                << ", " << block[H1] << ", " << block[H2] << ", " << block[H3] << '.';
        throw std::invalid_argument(message.str());
    }
}

void withdrawal(
    const QbmmPopulationSchema& family, const Block& trace, double h, double outward, double volume, Block& transfer)
{
    for (size_t q = 0; q < transfer.size(); ++q)
    {
        if (q == H1 || q == W)
            continue; // H1 is derived below. W is the physical EOS volume packet.
        transfer[q] = qbmm_detail::product({h, outward, trace[q]}, volume, eps);
    }
    // The transfer is the certified trace times the positive factor
    // h*phi/V. Its rounded channels are balance receipts. Re-inverting
    // those independently rounded channels can move an exact singleton
    // across the shifted determinant boundary solely by rescaling it.
    transfer[W] = 0.;
    check_material_block(family, transfer);
    const auto expected = qbmm_detail::product({h, outward, trace[H1]}, volume);
    const auto actual = transfer[H1];
    double gross;
    const auto difference = cross_difference(expected, 1., actual, 1., &gross);
    require(relative_difference(difference, gross) <= 2 * qbmm_reconstruction_tolerance,
        "QBMM linear species-derived H1 transfer differs from the certified face trace.");
}

namespace
{
double stock_difference(const CellStencil& stencil, size_t neighbor, double center, double other)
{
    const double other_volume = stencil.neighbors[neighbor].volume;
    if (stencil.volume == other_volume)
        return other - center;

    const double left = stencil.volume * other, right = other_volume * center;
    if (product_has_range(left, stencil.volume, other) && product_has_range(right, other_volume, center))
        return product_difference(stencil.volume, other, other_volume, center, left, right) / other_volume;

    const int volume_shift = std::ilogb(std::max(stencil.volume, other_volume));
    const double stock_magnitude = std::max(std::abs(center), std::abs(other));
    if (stock_magnitude == 0.)
        return 0.;
    const int stock_shift = std::ilogb(stock_magnitude);
    const double a = std::scalbn(stencil.volume, -volume_shift), c = std::scalbn(other_volume, -volume_shift);
    const double b = std::scalbn(other, -stock_shift), d = std::scalbn(center, -stock_shift);
    return std::scalbn(product_difference(a, b, c, d, a * b, c * d) / c, stock_shift);
}

double density_jump(const CellStencil& stencil, size_t neighbor, double center, double other, double difference)
{
    const double other_volume = stencil.neighbors[neighbor].volume;
    // A constant density can differ in its last bits when each cell stores
    // its own rounded extensive amount. A zero-to-positive jump stays active.
    if (difference == 0.)
        return 0.;
    const auto magnitude = stencil.volume * other / other_volume + center;
    return relative_difference(difference, magnitude) > 2 * eps ? difference : 0.;
}

double unit_ratio(double numerator, double denominator)
{
    if (numerator == 0. || denominator == 0.)
        return numerator == denominator ? 1. : 0.;
    if (std::signbit(numerator) != std::signbit(denominator))
        return 0.;
    const auto left = std::abs(numerator), right = std::abs(denominator);
    return left >= right ? 1. : left / right;
}

double mc_factor(double jump, double projected)
{
    // r = upstream/jump, phi_MC = min(2r, (1+r)/2, 2).
    // Divide by the centered branch so the result scales the existing
    // physical face increment. This also avoids overflowing a large r.
    const auto magnitude = std::max(std::abs(jump), std::abs(projected));
    if (magnitude == 0.)
        return 0.;
    const auto minimum = std::numeric_limits<double>::min();
    const auto small = [minimum](double value) { return value != 0. && std::abs(value) < minimum; };
    // Scale both operands when either lacks range or doubling can overflow.
    const int shift = small(jump) || small(projected) || magnitude > std::numeric_limits<double>::max() / 8.
                          ? -std::ilogb(magnitude)
                          : 0;
    const double j = shift == 0 ? jump : std::scalbn(jump, shift);
    const double p = shift == 0 ? projected : std::scalbn(projected, shift);
    // After rescaling, a still-tiny jump limits the MC factor by its ratio.
    // Evaluate that ratio before rounding the jump to subnormal precision.
    if (jump != 0. && !std::isnormal(j))
        return unit_ratio(2 * jump, projected);
    const double upstream = 2 * p - j;
    if (upstream == 0. || std::signbit(upstream) != std::signbit(j) || p == 0.)
        return 0.;
    return std::min(unit_ratio(2 * upstream, p), unit_ratio(2 * j, p));
}

double project_column(std::span<const Block> increments, std::span<const double> weights, size_t column)
{
    Accumulator projection;
    for (size_t k = 0; k < weights.size(); ++k)
    {
        const double value = increments[k][column];
        const double term = weights[k] * value;
        projection += term;
        projection += fused(weights[k], value, -term);
    }
    return projection.value();
}

double reconstruct_channel(double center, double slope, double factor)
{
    if (factor == 0. || slope == 0.)
        return center;
    const double value = fused(factor, slope, center);
    if (std::isnormal(value) || !std::isfinite(value))
        return represented(value);
    if (center == 0.)
        return qbmm_detail::product({factor, slope}, 1., eps);

    // Reconstruct from the original operands when the trace itself is
    // subnormal. An exact cancellation is distinct from a trace lost to zero.
    int slope_exponent, factor_exponent, center_exponent;
    const auto slope_fraction = std::frexp(slope, &slope_exponent);
    const auto factor_fraction = std::frexp(factor, &factor_exponent);
    std::frexp(center, &center_exponent);
    const int product_exponent = slope_exponent + factor_exponent;
    const int exponent = std::max(product_exponent, center_exponent);
    const double scaled = fused(
        factor_fraction, std::scalbn(slope_fraction, product_exponent - exponent), std::scalbn(center, -exponent));
    return qbmm_detail::checked_scale(scaled, exponent, eps);
}

bool limits_density(size_t channel)
{
    return channel == H0 || channel == H2 || channel == H3 || channel >= FirstSpecies;
}

} // namespace

bool DensityBounds::Stock::operator<(const Stock& other) const
{
    return cross_difference(amount, other.volume, other.amount, volume) < 0.;
}

void DensityBounds::assign(const CellStencil& stencil, const Block& center, std::span<const Block> neighbors)
{
    channels.clear();
    for (size_t q = 0; q < center.size(); ++q)
    {
        if (!limits_density(q))
            continue;
        Stock low{center[q], stencil.volume}, high = low;
        for (size_t k = 0; k < neighbors.size(); ++k)
        {
            const Stock sample{neighbors[k][q], stencil.neighbors[k].volume};
            low = std::min(low, sample);
            high = std::max(high, sample);
        }
        if (high.amount != 0.)
            channels.push_back({q, low, high});
    }
}

void DensityBounds::check(const Block& stock, double volume) const
{
    for (const auto& channel : channels)
    {
        const auto bounded = [&](const Stock& limit, double sign)
        {
            double gross;
            const auto excess = cross_difference(stock[channel.column], limit.volume, limit.amount, volume, &gross);
            return sign * excess <= (2 * eps) * gross;
        };
        require(bounded(channel.minimum, -1.) && bounded(channel.maximum, 1.),
            "QBMM TVD-MC density exceeds the donor stencil bounds.");
    }
}

EnergyStock EnergyStock::from(const QbmmPopulationSchema& family, const Block& block)
{
    const auto [high, correction] = material_mass_terms(family, moles(block)).components();
    return {block[U], high, correction};
}

void EnergyStock::scale(int energy_shift, int mass_shift)
{
    energy = std::scalbn(energy, -energy_shift);
    mass = std::scalbn(mass, -mass_shift);
    mass_correction = std::scalbn(mass_correction, -mass_shift);
}

void TraceScratch::resize(size_t width, const std::vector<CellStencil>& stencils, bool tvd_mc)
{
    size_t n_neighbors = 0, n_traces = 0;
    for (const auto& stencil : stencils)
    {
        n_neighbors = std::max(n_neighbors, stencil.neighbors.size());
        n_traces = std::max(n_traces, stencil.traces.size());
    }
    center.resize(width);
    transfer.resize(width);
    remainder.resize(width);
    retained.resize(width);
    neighbors.resize(n_neighbors);
    increments.resize(n_neighbors);
    slopes.resize(n_traces);
    traces.resize(n_traces);
    for (size_t k = 0; k < n_neighbors; ++k)
    {
        neighbors[k].resize(width);
        increments[k].resize(width);
    }
    for (size_t f = 0; f < n_traces; ++f)
    {
        slopes[f].resize(width);
        traces[f].block.resize(width);
    }
    thermal.moles.resize(width - FirstSpecies);
    composition.resize(width - FirstSpecies);
    if (tvd_mc)
    {
        jumps.resize(n_neighbors);
        for (auto& jump : jumps)
            jump.resize(width);
        bounds.channels.reserve(width);
        energy.reserve(n_neighbors);
        occupied_displacements.reserve(n_neighbors);
        energy_jumps.reserve(n_neighbors);
        energy_weights.reserve(n_neighbors);
        mc.resize(n_traces);
        energy_fit.reserve(n_neighbors);
    }
}

namespace
{
struct EnergyBounds
{
    using Stock = EnergyStock;
    std::optional<Stock> minimum, maximum;

    static double difference(const Stock& lhs, const Stock& rhs)
    {
        const double left = rhs.mass * lhs.energy, right = lhs.mass * rhs.energy;
        Accumulator delta;
        delta += product_difference(rhs.mass, lhs.energy, lhs.mass, rhs.energy, left, right);
        delta += rhs.mass_correction * lhs.energy;
        delta += -lhs.mass_correction * rhs.energy;
        return delta.value();
    }

    static void scale_pair(Stock& lhs, Stock& rhs)
    {
        if (lhs.energy == 0. && rhs.energy == 0.)
            return;
        const int energy_shift = std::ilogb(std::max(std::abs(lhs.energy), std::abs(rhs.energy)));
        const int mass_shift = std::ilogb(std::max(lhs.mass, rhs.mass));
        lhs.scale(energy_shift, mass_shift);
        rhs.scale(energy_shift, mass_shift);
    }

    static bool less(Stock lhs, Stock rhs)
    {
        scale_pair(lhs, rhs);
        return difference(lhs, rhs) < 0.;
    }

    void include(const QbmmPopulationSchema& family, const Block& block)
    {
        if (block[H0] == 0)
            return;
        const auto stock = Stock::from(family, block);
        require(stock.mass > 0., "An occupied QBMM linear stencil stock needs positive mass.");
        if (!minimum || less(stock, *minimum))
            minimum = stock;
        if (!maximum || less(*maximum, stock))
            maximum = stock;
    }

    static bool at_most(Stock lhs, Stock rhs, double relative_slack = 2 * eps)
    {
        scale_pair(lhs, rhs);
        const auto excess = difference(lhs, rhs);
        if (excess <= 0.)
            return true;
        // The stock representation bounds each rounding by one epsilon.
        // At C <= 1/2 the outgoing rounding contributes at most one epsilon
        // relative to a first-order retained channel, and rounding that
        // channel contributes at most one more. Measure the resulting
        // envelope against the cross operands, with no absolute floor.
        const auto scale = rhs.mass * std::abs(lhs.energy) + lhs.mass * std::abs(rhs.energy);
        return excess <= relative_slack * scale;
    }

    static bool indistinguishable(const Stock& lhs, const Stock& rhs)
    {
        // Independent species and energy sums can round a constant ratio
        // differently. Ignore this uncertainty when selecting the MC ratio.
        // The face and remainder energy certificates keep their own bounds.
        constexpr double slope_slack = 8 * eps;
        return at_most(lhs, rhs, slope_slack) && at_most(rhs, lhs, slope_slack);
    }

    double reflected_slope_factor(const Stock& center, double energy_slope, double mass_slope, double factor) const
    {
        const double mass = center.mass;
        if (!std::isfinite(mass) || !std::isfinite(mass_slope) || !std::isfinite(energy_slope))
            return factor;
        // Keep both the trace and its reflection nonnegative in mass.
        if (std::abs(mass_slope) > mass)
            factor = std::min(factor, mass / std::abs(mass_slope));
        const auto clip = [&](const Stock& bound, double sign)
        {
            auto origin = center;
            auto edge = bound;
            const int energy_shift =
                std::ilogb(std::max({std::abs(origin.energy), std::abs(edge.energy), std::abs(energy_slope)}));
            const int mass_shift = std::ilogb(std::max({origin.mass, edge.mass, std::abs(mass_slope)}));
            origin.scale(energy_shift, mass_shift);
            edge.scale(energy_shift, mass_shift);
            const double room = sign * difference(origin, edge);
            const Stock slope{std::scalbn(energy_slope, -energy_shift), std::scalbn(mass_slope, -mass_shift), 0.};
            const double debit = std::abs(difference(slope, edge));
            if (debit > 0.)
                factor = std::min(factor, std::max(0., room) / debit);
        };
        clip(*minimum, 1.);
        clip(*maximum, -1.);
        return factor;
    }

    struct Slope
    {
        Accumulator energy, mass;
    };

    double directional_slope_factor(const Stock& center, const Slope& slope, double fraction, double factor) const
    {
        const auto [du, du_correction] = slope.energy.components();
        const auto [dm, dm_correction] = slope.mass.components();
        if (!std::isfinite(slope.energy.value()) || !std::isfinite(slope.mass.value()))
            return factor; // Leave an out-of-range unlimited slope to the rounded certificate.
        const auto constrain = [&](double room, double debit)
        {
            if (debit > 0. && room < debit)
            {
                const double bound = std::max(0., room) / debit;
                if (bound < factor)
                    factor = std::nextafter(bound, 0.);
            }
        };
        const auto mass_shift = std::ilogb(std::max(center.mass, std::abs(dm)));
        const double center_mass = std::scalbn(center.mass, -mass_shift);
        const double mass_change = std::scalbn(dm, -mass_shift) + std::scalbn(dm_correction, -mass_shift);
        constrain(fraction * (center_mass + std::scalbn(center.mass_correction, -mass_shift)), -mass_change);

        const auto constrain_energy = [&](Stock edge, double sign)
        {
            const auto energy_scale = std::max({std::abs(center.energy), std::abs(edge.energy), std::abs(du)});
            if (energy_scale == 0.)
                return;
            const auto e_shift = std::ilogb(energy_scale);
            const auto m_shift = std::max(mass_shift, std::ilogb(edge.mass));
            auto origin = center;
            origin.scale(e_shift, m_shift);
            edge.scale(e_shift, m_shift);
            const auto margin = [&](double u, double u_correction, double m, double m_correction)
            {
                using detail::binary64::append_product;
                Accumulator gap;
                append_product(gap, u, edge.mass);
                append_product(gap, u, edge.mass_correction);
                append_product(gap, u_correction, edge.mass);
                append_product(gap, u_correction, edge.mass_correction);
                append_product(gap, -m, edge.energy);
                append_product(gap, -m_correction, edge.energy);
                return gap.value();
            };
            const double room = margin(origin.energy, 0., origin.mass, origin.mass_correction);
            const double change = margin(std::scalbn(du, -e_shift), std::scalbn(du_correction, -e_shift),
                std::scalbn(dm, -m_shift), std::scalbn(dm_correction, -m_shift));
            constrain(sign * fraction * room, -sign * change);
        };
        constrain_energy(*minimum, 1.);
        constrain_energy(*maximum, -1.);
        return factor;
    }

    void check(const QbmmPopulationSchema& family, const Block& block) const
    {
        if (block[H0] == 0)
            return;
        const auto stock = Stock::from(family, block);
        require(stock.mass > 0. && minimum && maximum && at_most(*minimum, stock) && at_most(stock, *maximum),
            "QBMM linear specific energy exceeds the occupied stencil bounds.");
    }
};

void tvd_factors(const QbmmPopulationSchema& family, const CellStencil& stencil, const Block& center,
    std::span<const Block> neighbors, std::span<const Block> increments, std::span<const Block> slopes,
    std::vector<Block>& jumps, std::vector<EnergyBounds::Stock>& energy, std::vector<Vec3>& occupied_displacements,
    std::vector<double>& energy_jumps, std::vector<double>& energy_weights, std::vector<double>& factors,
    FaceOffsetFit& energy_fit, const FaceRates& flux, size_t family_index, TraceLimiter limiter)
{
    std::ranges::fill(factors, 1.);
    if (center[H0] == 0)
        return;

    energy.clear();
    occupied_displacements.clear();
    energy_jumps.clear();
    auto center_energy = EnergyBounds::Stock::from(family, center);
    double max_energy = std::abs(center_energy.energy), max_mass = center_energy.mass;
    for (const auto& neighbor : neighbors)
    {
        energy.push_back(EnergyBounds::Stock::from(family, neighbor));
        max_energy = std::max(max_energy, std::abs(energy.back().energy));
        max_mass = std::max(max_mass, energy.back().mass);
    }
    const int energy_shift = max_energy == 0. ? 0 : std::ilogb(max_energy);
    const int mass_shift = std::ilogb(max_mass);
    center_energy.scale(energy_shift, mass_shift);
    const auto moment_mass = [mass_shift](const Block& stock) { return std::scalbn(stock[H1], -mass_shift); };
    for (size_t k = 0; k < neighbors.size(); ++k)
    {
        const auto& neighbor = neighbors[k];
        energy[k].scale(energy_shift, mass_shift);
        for (size_t q = 0; q < center.size(); ++q)
            if (limits_density(q))
                jumps[k][q] = density_jump(stencil, k, center[q], neighbor[q], increments[k][q]);

        if (neighbor[H0] == 0)
            continue;
        // Store the specific-energy difference times a common mass scale.
        // The common scale cancels in the MC ratio. A vacuum has no sample.
        const auto& sample = energy[k];
        energy_jumps.push_back(EnergyBounds::indistinguishable(center_energy, sample)
                                   ? 0.
                                   : EnergyBounds::difference(sample, center_energy) / moment_mass(neighbor));
        occupied_displacements.push_back(stencil.neighbors[k].displacement);
    }
    energy_fit.assign(occupied_displacements);
    const auto project_energy = [&]
    {
        Accumulator projection;
        for (size_t k = 0; k < energy_weights.size(); ++k)
        {
            const auto term = energy_jumps[k] * energy_weights[k];
            projection += term;
            projection += fused(energy_jumps[k], energy_weights[k], -term);
        }
        return projection.value();
    };
    for (size_t f = 0; f < stencil.traces.size(); ++f)
    {
        const auto& face = stencil.traces[f];
        if (limiter == TraceLimiter::Outgoing && flux.outward(face, family_index) < 0.)
            continue;
        const auto adjacent = face.neighbor;
        auto& factor = factors[f];
        if (face.center_weights.empty())
            continue;
        for (size_t q = 0; q < center.size() && factor > 0; ++q)
        {
            const auto jump = jumps[adjacent][q];
            if (jump == 0.)
                continue; // H1, U, W, and flat or excluded species cannot constrain the component pass.
            if (center[q] == 0)
            {
                factor = 0.;
                break;
            }
            const auto projected = project_column(jumps, face.center_weights, q);
            factor = std::min(factor, mc_factor(jump, projected));
            if (slopes[f][q] != 0.)
                factor = std::min(factor, unit_ratio(jump, slopes[f][q]));
            if (factor > 0 && slopes[f][q] > 0.)
                factor = std::min(factor, unit_ratio(center[q], slopes[f][q]));
        }
        const auto& downstream = energy[adjacent];
        if (factor == 0 || downstream.mass == 0. || EnergyBounds::indistinguishable(center_energy, downstream))
            continue;

        const auto jump = EnergyBounds::difference(downstream, center_energy);
        const auto local_jump = jump / moment_mass(neighbors[adjacent]);
        const auto projected = energy_fit.weights(stencil.neighbors[adjacent].displacement, energy_weights)
                                   ? project_energy()
                                   : local_jump;
        const double energy_mc = mc_factor(local_jump, projected);
        factor = std::min(factor, energy_mc);
        if (factor == 0.)
            continue;

        double face_projection;
        if (energy_fit.weights(face.offset, energy_weights))
            face_projection = project_energy();
        else
        {
            // Only the donor-to-neighbor direction is determined by the
            // occupied stocks. Project the face offset on that direction.
            const auto& displacement = stencil.neighbors[adjacent].displacement;
            const double length = std::hypot(displacement.x, displacement.y, displacement.z);
            face_projection = projected * (face.offset / length).dot(displacement / length);
        }
        const double interpolation = unit_ratio(face_projection * energy_mc, local_jump);

        // The trace transports energy and species mass, so its specific
        // energy is a quotient. Bound the quotient at the MC face value
        // (1-t)*e_center + t*e_downstream using the cross-products with both
        // stocks. Their positive masses supply the common denominator.
        const auto cross_slope = [&](const EnergyBounds::Stock& reference)
        {
            const auto base = EnergyBounds::difference(center_energy, reference);
            Accumulator slope;
            for (size_t k = 0; k < face.weights.size(); ++k)
            {
                const auto diff = EnergyBounds::difference(energy[k], reference);
                const auto other_volume = stencil.neighbors[k].volume;
                const auto relative_volume = stencil.volume / other_volume;
                slope += face.weights[k] * fused(diff, relative_volume, -base);
            }
            return slope.value();
        };
        const auto center_slope = cross_slope(center_energy);
        if (center_slope != 0. && std::signbit(center_slope) != std::signbit(jump))
        {
            factor = 0.;
            continue;
        }
        const auto against_center = center_slope * moment_mass(neighbors[adjacent]);
        const auto against_downstream = cross_slope(downstream) * moment_mass(center);
        const auto bound = jump * moment_mass(center);
        const auto slope = (1. - interpolation) * against_center + interpolation * against_downstream;
        if (slope != 0. && std::signbit(slope) == std::signbit(jump))
            factor = std::min(factor, unit_ratio(bound * interpolation, slope));
    }
}

// Run the admission predicate on the original factors. In particular the
// exact half of denorm_min is nonzero even though its binary64 value is zero.
bool loses_receipt_precision(std::initializer_list<double> factors, double dt, double divisor = 1.)
{
    try
    {
        (void) qbmm_detail::product(factors, divisor, eps);
        (void) qbmm_detail::product(factors, divisor, eps, dt);
        return false;
    }
    catch (const std::invalid_argument&)
    {
        return true;
    }
}

bool loses_packet_channel(double rounded, double reference_volume, double dt)
{
    try
    {
        (void) qbmm_detail::product({rounded}, reference_volume, eps);
    }
    catch (const std::invalid_argument&)
    {
        return true;
    }
    return loses_receipt_precision({rounded, .5}, dt);
}

bool return_material_packet(
    const Block& trace, double h, double outward, double volume, double reference_volume, double dt)
{
    constexpr double count_floor = 1e-200, total_moles_floor = 1e-200, species_floor = 1e-220;
    const auto below_floor = [](Accumulator amount, double floor)
    {
        if (amount.value() <= 0.)
            return false;
        amount += -floor;
        return amount.value() < 0.;
    };
    Accumulator total_moles;
    for (size_t q = 0; q < trace.size(); ++q)
    {
        if (q == W || trace[q] == 0.)
            continue;
        Accumulator amount;
        try
        {
            amount = qbmm_detail::product_terms({h, outward, trace[q]}, volume, eps);
        }
        catch (const std::invalid_argument&)
        {
            return true;
        }
        if (loses_packet_channel(amount.value(), reference_volume, dt) ||
            (q == H0 && below_floor(amount, count_floor)) || (q >= FirstSpecies && below_floor(amount, species_floor)))
            return true;
        if (q >= FirstSpecies)
            total_moles.append(amount);
    }
    return below_floor(total_moles, total_moles_floor);
}

bool return_physical_packet(double mass, double half_stage_theta, double density, double caloric_specific,
    const Vector& velocity, const Vector& drift, double reference_volume, double dt, double capillary_volume = 0.)
{
    double volume = capillary_volume;
    if (density > 0.)
    {
        try
        {
            volume = qbmm_detail::product({mass}, density, eps);
        }
        catch (const std::invalid_argument&)
        {
            return true;
        }
    }
    if (loses_packet_channel(volume, reference_volume, dt) || loses_receipt_precision({mass, .5}, dt) ||
        loses_receipt_precision({half_stage_theta}, dt))
        return true;
    if (density > 0. ? loses_receipt_precision({mass, caloric_specific, .5}, dt)
                     : loses_receipt_precision({caloric_specific, .5}, dt))
        return true;
    for (size_t axis = 0; axis < dimensions; ++axis)
        if (loses_receipt_precision({mass, velocity.component(axis), .5}, dt) ||
            loses_receipt_precision({mass, drift.component(axis), .5}, dt))
            return true;
    return false;
}

StageThermal trace_thermal(PhaseThermalState& thermal, std::vector<double>& composition, const PhaseThermalState& guess,
    const Block& trace, double pressure)
{
    thermal.thermodynamics = guess.thermodynamics;
    thermal.moles.assign(moles(trace).begin(), moles(trace).end());
    thermal.temperature = guess.temperature;
    thermal.internal_energy = trace[U];
    thermal.absolute_pressure = pressure;
    const auto point = thermal_trace(thermal, true, composition);
    require(
        (point.material_mass != 0) == (trace[H0] != 0), "QBMM linear trace count and EOS material presence differ.");
    return point;
}

CapillaryPacket recover_capillary_packet(Flow::CellState& cell, const Flow::Options& options, size_t phase,
    const Block& trace, double h, double outward, double donor_volume)
{
    CapillaryPacket packet;
    if (trace[H0] == 0.)
        return packet;

    store_block(cell, phase, trace);
    const auto& seed = cell.phases[phase];
    const auto root = qbmm_capillary_detail::recover_donor_sample(
        cell, phase, seed.temperature, seed.absolute_pressure, options, false);
    const auto& sample = root.phases.front();
    const auto amount = [&](double stock, double rate)
    {
        const double value = stock * (h * rate / donor_volume);
        require(std::isfinite(value), "QBMM linear capillary trace receipt is not finite.");
        // The double product cannot certify relative precision below the normal range.
        packet.loses_precision |= stock != 0. && !std::isnormal(value);
        return value;
    };
    if (outward >= 0.)
        packet.theta = amount(sample.volume, outward == 0. ? .25 : .5);
    if (outward > 0.)
    {
        const double caloric = root.temperature * sample.energy_T;
        require(std::isfinite(caloric) && caloric >= 0., "Invalid QBMM linear capillary caloric characteristic.");
        packet.volume = amount(sample.volume, outward);
        packet.caloric = amount(caloric, outward);
    }
    return packet;
}

bool preserves_singleton(const Block& center, const Block& slope)
{
    // A positive measure left in a singleton donor and every positive
    // withdrawal must have its original support. The only slopes tangent
    // to its moment ray are changes in the common weight. Checking this
    // before limiting avoids passing a small unsupported support change
    // through the numerical rank-one tolerance.
    for (size_t q = H2; q < center.size(); ++q)
    {
        if (q == U || q == W)
            continue;
        double gross;
        const auto difference = cross_difference(slope[q], center[H0], slope[H0], center[q], &gross);
        if (relative_difference(difference, gross) > 16 * eps)
            return false;
    }
    return true;
}

/** One family in one stencil. Each limiting attempt reuses the same trace buffers. */
struct DonorTraceLimiter
{
    const Flow::Options& options;
    size_t phase, family_index;
    const CellStencil& stencil;
    const FaceRates& flux;
    const PhaseThermalState& thermal_guess;
    const Vector& velocity;
    const Vector& drift;
    double pressure, h, dt;
    TraceLimiter limiter;
    bool tvd_mc;
    TraceScratch& scratch;

    const QbmmPopulationSchema& family = *options.qbmm_families[phase];
    const bool capillary = qbmm_detail::active_capillary_family(options, phase);
    const Block& center = scratch.center;
    std::span<LimitedTrace> traces = std::span(scratch.traces).first(stencil.traces.size());
    std::span<Block> slopes = std::span(scratch.slopes).first(stencil.traces.size());
    EnergyBounds energy{};
    Accumulator retained_volume{};

    void apply()
    {
        if (capillary)
        {
            auto& thermal = scratch.capillary_cell.phases[phase];
            thermal.thermodynamics = thermal_guess.thermodynamics;
            thermal.temperature = thermal_guess.temperature;
            thermal.absolute_pressure = pressure;
        }
        const bool singleton =
            center[H0] != 0. && invert_qbmm_moments({center[H0], center[H1], center[H2], center[H3]}).active_atoms == 1;

        prepare_slopes();
        compute_retained_volume();
        const double factor = limit([&](double value) { certify_donor(value); }, initial_factor(singleton));
        if (limiter == TraceLimiter::Outgoing)
            for (size_t f = 0; f < traces.size(); ++f)
                if (flux.outward(stencil.traces[f], family_index) == 0)
                {
                    // The unforced policy permits its two tied pressure traces to
                    // reduce their own slopes independently of the donor's outgoing traces.
                    limit(
                        [&](double tie_factor)
                        {
                            reconstruct(f, tie_factor);
                            if (capillary)
                                recover_capillary(traces[f], 0.);
                        },
                        factor);
                }
    }

private:
    void prepare_slopes()
    {
        const auto neighbors = std::span(scratch.neighbors).first(stencil.neighbors.size());
        energy.include(family, center);
        for (const auto& neighbor : neighbors)
            energy.include(family, neighbor);
        if (tvd_mc)
            scratch.bounds.assign(stencil, center, neighbors);

        for (auto& slope : slopes)
            std::ranges::fill(slope, 0.);
        if (center[H0] != 0.)
        {
            // Use fused product residuals for the small stock differences used
            // by the singleton tangent test.
            for (size_t k = 0; k < neighbors.size(); ++k)
                for (size_t q = 0; q < center.size(); ++q)
                    if (q != H1 && q != W)
                        scratch.increments[k][q] = stock_difference(stencil, k, center[q], neighbors[k][q]);

            // Accumulate weighted increments in donor-volume units.
            for (size_t f = 0; f < traces.size(); ++f)
                if (limiter == TraceLimiter::AllIncident || flux.outward(stencil.traces[f], family_index) >= 0.)
                    for (size_t q = 0; q < center.size(); ++q)
                        if (q != H1 && q != W)
                            slopes[f][q] = project_column(scratch.increments, stencil.traces[f].weights, q);
        }
        if (tvd_mc)
            tvd_factors(family, stencil, center, neighbors, scratch.increments, slopes, scratch.jumps, scratch.energy,
                scratch.occupied_displacements, scratch.energy_jumps, scratch.energy_weights, scratch.mc,
                scratch.energy_fit, flux, family_index, limiter);
    }

    void compute_retained_volume()
    {
        const auto& outgoing_rate = stencil.outgoing_rates[flux.rate_index(family_index)];
        const auto rate = outgoing_rate.value();
        retained_volume += fused(-h, rate, stencil.volume);
        auto rate_remainder = outgoing_rate;
        rate_remainder += -rate;
        retained_volume += -h * rate_remainder.value();
        require(retained_volume.value() > 0., "QBMM linear all-face donor retention must be positive.");
    }

    void reconstruct(size_t face, double factor)
    {
        auto& trace = traces[face].block;
        if (tvd_mc)
            factor *= scratch.mc[face];
        for (size_t q = 0; q < trace.size(); ++q)
        {
            if (q == H1 || q == W)
                continue;
            trace[q] = reconstruct_channel(center[q], slopes[face][q], factor);
        }
        check_realizable(family, trace, "face trace");
        energy.check(family, trace);
        if (tvd_mc)
            scratch.bounds.check(trace, stencil.volume);
    }

    void recover_capillary(LimitedTrace& trace, double outward)
    {
        trace.capillary =
            recover_capillary_packet(scratch.capillary_cell, options, phase, trace.block, h, outward, stencil.volume);
        if (outward == 0.)
            require(!trace.capillary.loses_precision, "QBMM linear capillary tie loses receipt precision.");
    }

    void prepare_transfer(LimitedTrace& trace, const FaceStencil& face, double outward)
    {
        auto& transfer = scratch.transfer;
        // The precision test uses the same reference on either side of a face,
        // including when the two stage volumes come from different MPI owners.
        const double reference_volume = std::min(stencil.volume, stencil.neighbors[face.neighbor].volume);
        trace.returned = tvd_mc && trace.block[H0] != 0 &&
                         return_material_packet(trace.block, h, outward, stencil.volume, reference_volume, dt);
        if (!trace.returned)
        {
            withdrawal(family, trace.block, h, outward, stencil.volume, transfer);
            // H1 is rebuilt from the rounded species packets and can
            // differ from the trace-scaled H1 checked above.
            trace.returned = tvd_mc && loses_packet_channel(transfer[H1], reference_volume, dt);
        }
        if (!trace.returned)
        {
            const auto normal_slip = flux.slip(face.face, family_index);
            if (capillary)
            {
                recover_capillary(trace, outward);
                const auto& packet = trace.capillary;
                if (tvd_mc)
                    trace.returned = packet.loses_precision ||
                                     loses_receipt_precision({packet.theta, normal_slip}, dt) ||
                                     return_physical_packet(material_mass(family, moles(transfer)), packet.theta, 0.,
                                         packet.caloric, velocity, drift, reference_volume, dt, packet.volume);
                require(trace.returned || !packet.loses_precision,
                    "QBMM linear capillary transfer loses receipt precision.");
            }
            else if (tvd_mc && trace.block[H0] != 0)
            {
                trace.thermal =
                    trace_thermal(scratch.thermal, scratch.composition, thermal_guess, trace.block, pressure);
                const auto density = trace.thermal->density;
                const auto trace_mass = material_mass(family, moles(trace.block));
                try
                {
                    const auto half_stage_theta =
                        qbmm_detail::product({trace_mass, h, .5}, stencil.volume, eps, density);
                    if (normal_slip != 0.)
                    {
                        const auto slip =
                            qbmm_detail::product_terms({trace_mass, h, .5, normal_slip}, stencil.volume, eps, density);
                        (void) represented(slip, dt);
                    }
                    const auto mass = material_mass(family, moles(transfer));
                    trace.returned = return_physical_packet(mass, half_stage_theta, density,
                        trace.thermal->caloric_specific, velocity, drift, reference_volume, dt);
                }
                catch (const std::invalid_argument&)
                {
                    trace.returned = true;
                }
            }
        }
    }

    void certify_donor(double factor)
    {
        auto applied_retained_volume = retained_volume;
        auto& retained = scratch.retained;
        auto& transfer = scratch.transfer;
        std::ranges::fill(retained, Accumulator{});
        for (size_t q = 0; q < center.size(); ++q)
            retained[q] += center[q];
        for (size_t f = 0; f < traces.size(); ++f)
        {
            const auto& face = stencil.traces[f];
            const auto outward = flux.outward(face, family_index);
            // The forced corrector certifies every potential donor trace with the same factor.
            // A vanishing rate can change direction without changing the set of trace constraints.
            if (outward > 0. || limiter == TraceLimiter::AllIncident)
                reconstruct(f, factor);
            auto& trace = traces[f];
            trace.thermal.reset();
            trace.returned = false;
            if (outward <= 0.)
            {
                if (capillary && limiter == TraceLimiter::AllIncident)
                    recover_capillary(trace, outward);
                continue;
            }
            prepare_transfer(trace, face, outward);
            if (trace.returned)
            {
                const double swept = h * outward;
                applied_retained_volume += swept;
                applied_retained_volume += fused(h, outward, -swept);
                continue;
            }
            for (size_t q = 0; q < center.size(); ++q)
                retained[q] += -transfer[q];
        }

        // Certify the retained stock after the packets that actually leave
        // the donor. Its extensive units avoid independently rounding
        // density channels at rank changes.
        auto& remainder = scratch.remainder;
        for (size_t q = 0; q < center.size(); ++q)
            if (q != H1 && q != W)
                remainder[q] = represented(retained[q]);
        check_realizable(family, remainder, "retained donor stock");
        energy.check(family, remainder);
        if (tvd_mc)
            scratch.bounds.check(remainder, applied_retained_volume.value());
    }

    template<class Certify> static double limit(Certify&& certify, double initial)
    {
        constexpr int halvings = std::numeric_limits<double>::digits;
        double factor = initial;
        for (int attempt = 0; factor > 0 && attempt <= halvings; ++attempt, factor *= .5)
        {
            try
            {
                certify(factor);
                return factor;
            }
            catch (const std::invalid_argument&)
            {
                // A common factor must pass every trace and the combined
                // retained block. No component or individual face is repaired.
            }
            catch (const qbmm_capillary_detail::RecoveryRangeError&)
            {
                // The reconstructed stocks must admit a capillary root at the frozen carrier pressure.
            }
        }
        certify(0.);
        return 0.;
    }

    double initial_factor(bool singleton)
    {
        double initial = center[H0] != 0 ? 1. : 0.;
        if (singleton)
            for (size_t f = 0; f < traces.size(); ++f)
                if ((flux.outward(stencil.traces[f], family_index) > 0 || limiter == TraceLimiter::AllIncident) &&
                    (!tvd_mc || scratch.mc[f] > 0) && !preserves_singleton(center, slopes[f]))
                    initial = 0.;
        if (initial > 0. && tvd_mc && limiter == TraceLimiter::AllIncident &&
            !EnergyBounds::indistinguishable(*energy.minimum, *energy.maximum))
        {
            auto center_energy = EnergyBounds::Stock::from(family, center);
            const auto& species = family.catalog().species();
            for (size_t f = 0; f < traces.size(); ++f)
            {
                auto& factor = scratch.mc[f];
                if (factor == 0.)
                    continue;
                detail::CompensatedSum<double> mass_slope;
                for (size_t s = 0; s < species.size(); ++s)
                    mass_slope += slopes[f][FirstSpecies + s] * species[s].molarMass;
                // At most half the donor volume can leave. The retained stock is then
                // a nonnegative combination of the center and the reflected face stocks
                // for any subset of exporting faces. Certify the actual rounded packets below.
                factor = energy.reflected_slope_factor(center_energy, slopes[f][U], mass_slope.value(), factor);
            }
        }
        if (initial > 0. && !tvd_mc && !EnergyBounds::indistinguishable(*energy.minimum, *energy.maximum))
        {
            const auto stock = EnergyBounds::Stock::from(family, center);
            EnergyBounds::Slope retained_slope;
            bool complete = true;
            for (size_t f = 0; f < traces.size() && initial > 0.; ++f)
            {
                const double outward = flux.outward(stencil.traces[f], family_index);
                if (outward <= 0. && limiter != TraceLimiter::AllIncident)
                    continue;
                EnergyBounds::Slope slope;
                slope.energy += slopes[f][U];
                try
                {
                    slope.mass = material_mass_terms(family, moles(slopes[f]));
                }
                catch (const std::invalid_argument&)
                {
                    // The unlimited mass slope need not fit even when a limited trace does.
                    complete = false;
                    break;
                }
                if (!std::isfinite(slope.energy.value()) || !std::isfinite(slope.mass.value()))
                {
                    complete = false;
                    break;
                }
                initial = energy.directional_slope_factor(stock, slope, 1., initial);
                if (outward > 0.)
                {
                    // Retention is (1 - sum w_f) times the center minus the
                    // weighted slopes. Keep the weights in range for tiny rates.
                    int shift;
                    const auto weight = detail::binary64::normalized_ratio({-h, outward}, {stencil.volume}, shift);
                    for (const double part : weight.components())
                    {
                        detail::binary64::append_scaled_product(retained_slope.energy, slopes[f][U], part, shift);
                        for (const double mass : slope.mass.components())
                            detail::binary64::append_scaled_product(retained_slope.mass, mass, part, shift);
                    }
                }
            }
            if (complete && initial > 0.)
            {
                // With W = sum w_f and C the configured CFL cap, the retained
                // stock is (C-W) times the center plus the signed affine stock
                // bounded below. Keep the unused CFL share of the center for
                // the next Euler stage instead of saturating its energy margin.
                const double fraction =
                    std::min(1. - options.qbmm_model.linear_cfl, rounded_rate(retained_volume, stencil.volume));
                initial = energy.directional_slope_factor(stock, retained_slope, fraction, initial);
            }
        }
        return initial;
    }
};

void limit_traces(const Flow::Options& options, size_t phase, size_t family_index, const CellStencil& stencil,
    const FaceRates& flux, const PhaseThermalState& thermal_guess, const Vector& velocity, const Vector& drift,
    double pressure, double h, double dt, TraceLimiter limiter, bool tvd_mc, TraceScratch& scratch)
{
    DonorTraceLimiter{options, phase, family_index, stencil, flux, thermal_guess, velocity, drift, pressure, h, dt,
        limiter, tvd_mc, scratch}
        .apply();
}
} // namespace

void stage_traces(const Flow::Options& options, const Flow::State& accepted, const Flow::State& guess,
    const std::vector<size_t>& phases, const std::vector<CellStencil>& stencils, const FaceRates& flux,
    const TraceColumns& columns, const StockView& stocks, const DonorTraceView& traces, double h, double dt,
    TraceLimiter limiter, bool tvd_mc, TraceScratch& scratch)
{
    for (size_t c = 0; c < stencils.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        const auto& stencil = stencils[c];
        const auto& donor = guess.cells[c];
        const double pressure = guess.thermodynamic_pressure + donor.mechanical_pressure;
        for (size_t a = 0; a < phases.size(); ++a)
        {
            const auto phase = phases[a];
            const bool capillary = qbmm_detail::active_capillary_family(options, phase);
            const Vector drift = columns.supplied_slip ? accepted.cells[c].drift_velocity[phase] : Vector{};
            read_block(stocks, cell, a * columns.block, scratch.center);
            for (size_t k = 0; k < stencil.neighbors.size(); ++k)
                read_block(stocks, stencil.neighbors[k].cell, a * columns.block, scratch.neighbors[k]);
            limit_traces(options, phase, a, stencil, flux, donor.phases[phase], donor.velocity, drift, pressure, h, dt,
                limiter, tvd_mc, scratch);
            for (size_t f = 0; f < stencil.traces.size(); ++f)
            {
                const auto& face = stencil.traces[f];
                if (flux.outward(face, a) < 0.)
                    continue;
                const auto first = (a * sides + face.side) * columns.width();
                const auto& limited = scratch.traces[f];
                const auto& trace = limited.block;
                if (limited.returned)
                {
                    traces(face.face, first + columns.marker()) = packet_marker_value(LinearPacketMarker::Returned);
                    continue;
                }
                for (size_t q = 0; q < columns.block; ++q)
                    traces(face.face, first + q) = trace[q];
                if (capillary)
                {
                    traces(face.face, first + W) = limited.capillary.volume;
                    traces(face.face, first + columns.capillary_theta()) = limited.capillary.theta;
                    traces(face.face, first + columns.caloric()) = limited.capillary.caloric;
                }
                else
                {
                    const auto point = limited.thermal ? *limited.thermal
                                                       : trace_thermal(scratch.thermal, scratch.composition,
                                                             donor.phases[phase], trace, pressure);
                    traces(face.face, first + columns.density()) = point.density;
                    traces(face.face, first + columns.caloric()) = point.caloric_specific;
                }
                traces(face.face, first + columns.marker()) = packet_marker_value(LinearPacketMarker::Sent);
                traces(face.face, first + columns.volume()) = stencil.volume;
                for (size_t axis = 0; axis < dimensions; ++axis)
                    traces(face.face, first + columns.carrier() + axis) = donor.velocity.component(axis);
                if (columns.supplied_slip)
                    for (size_t axis = 0; axis < dimensions; ++axis)
                        traces(face.face, first + columns.drift() + axis) = drift.component(axis);
            }
        }
    }
}
} // namespace SimpleFluid::Reacting::qbmm_linear_detail::implementation
