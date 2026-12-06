#include "solvers/details/LowMachQbmmLinearTransport.hh"

#include "FVM/ALEControlVolumeState.hh"
#include "equations/CollectiveValidation.hh"
#include "MoM/quadratures/details/QbmmArithmetic.hh"
#include "geometry/GeometryExecutionGuard.hh"
#include "solvers/details/LowMachQbmmCapillaryRecovery.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting::qbmm_linear_detail
{
namespace
{
using namespace qbmm_explicit_detail;
using Block = std::vector<double>;
using Vec3 = Mesh::Vec3;

struct FaceStencil
{
    LO face;
    size_t side;
    std::vector<double> weights;
    size_t neighbor;
    std::vector<double> center_weights;
    Vec3 offset;
};

struct CellStencil
{
    double volume = 0.;
    std::vector<Accumulator> outgoing_rates;
    struct Neighbor
    {
        LO cell;
        double volume;
        Vec3 displacement;
    };
    std::vector<Neighbor> neighbors;
    std::vector<FaceStencil> traces;
};

struct FaceRates
{
    using View = decltype(std::declval<const Overlap&>().read());

    const Flow::Traits::scalar_face_type& absolute;
    std::optional<View> relative, supplied;

    double carrier(LO face) const { return relative ? (*relative)(face, 0) : absolute.local_value(face); }
    size_t rate_count() const { return supplied ? supplied->extent(1) / 2 : 1; }
    size_t rate_index(size_t family) const { return supplied ? family : 0; }
    double rate(LO face, size_t family) const { return supplied ? (*supplied)(face, 2 * family) : carrier(face); }
    double slip(LO face, size_t family) const { return supplied ? (*supplied)(face, 2 * family + 1) : 0.; }
    double outward(const FaceStencil& face, size_t family) const
    {
        const double phi = rate(face.face, family);
        return face.side == 0 ? phi : -phi;
    }
};

Vec3 planar_face_offset(const Mesh& mesh, LO face, LO cell)
{
    if (std::holds_alternative<Mesh::CartesianPtr>(mesh.variant()))
    {
        // Cartesian faces share the cell's transverse center. A half width
        // preserves the offset even at a large coordinate origin.
        const double sign = mesh.owner_cell(face) == cell ? 1. : -1.;
        return mesh.face_normal(face) * (sign * mesh.cell_to_face_distance(face, cell));
    }
    return mesh.face_center_vector(face, cell);
}

class StageGeometry
{
    // Planar motion changes volumes and offsets affinely. Use the same
    // stage geometry for both trace policies, including non-donor traces.
    const Mesh& mesh;
    const PlanarTransportGeometry* planar;
    bool from_old;
    double fraction;

    double interpolate(double old_value, double new_value) const
    {
        return from_old ? std::lerp(old_value, new_value, fraction) : std::lerp(new_value, old_value, fraction);
    }

    Vec3 interpolate(const Vec3& old_offset, const Vec3& new_offset) const
    {
        return {interpolate(old_offset.x, new_offset.x), interpolate(old_offset.y, new_offset.y),
            interpolate(old_offset.z, new_offset.z)};
    }

public:
    StageGeometry(const Mesh& mesh_, const PlanarTransportGeometry* planar_, double dt, double remaining)
        : mesh(mesh_), planar(planar_), from_old(remaining >= dt * .5),
          fraction((from_old ? dt - remaining : remaining) / dt)
    {
    }

    double volume(LO cell) const
    {
        return planar ? interpolate(planar->ale.old_cell_volumes()[cell], planar->ale.new_cell_volumes()[cell])
                      : mesh.cell_volume(cell);
    }

    Vec3 face_area_vector(LO face) const
    {
        const auto current = mesh.face_area_vector(face);
        return planar ? interpolate(planar->old_faces[face].area_vector, current) : current;
    }

    Vec3 cell_displacement(LO face, LO cell, LO neighbor, const Vec3& center, bool tvd_mc) const
    {
        if (planar)
        {
            const auto old = planar->old_faces[face].owner_to_neighbor;
            return interpolate(mesh.owner_cell(face) == cell ? old : old * -1., mesh.cell_center_vector(face, cell));
        }
        return tvd_mc ? mesh.cell_center_vector(face, cell) : mesh.cell_centroid(neighbor) - center;
    }

    Vec3 face_offset(LO face, LO cell, const Vec3& center, bool tvd_mc) const
    {
        if (planar)
        {
            const auto& old = planar->old_faces[face];
            return interpolate(mesh.owner_cell(face) == cell ? old.owner_to_face : old.neighbor_to_face,
                planar_face_offset(mesh, face, cell));
        }
        return tvd_mc ? mesh.face_center_vector(face, cell) : mesh.face_centroid(face) - center;
    }
};

void cell_stencils(const Mesh& mesh, const FaceRates& flux, const StageGeometry& geometry, TraceLimiter limiter,
    bool tvd_mc, std::vector<CellStencil>& stencils, std::vector<Vec3>& displacements, FaceOffsetFit& fit)
{
    stencils.resize(mesh.num_owned_cells());
    for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        const double phi = flux.carrier(face);
        require(std::isfinite(phi) && (!mesh.is_geometry_exterior_face(face) || phi == 0),
            "QBMM linear carrier flux differs from a closed mesh.");
    }
    for (size_t c = 0; c < stencils.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        auto& stencil = stencils[c];
        const auto center = mesh.cell_centroid(cell);
        stencil.volume = geometry.volume(cell);
        require(std::isfinite(stencil.volume) && stencil.volume > 0, "Invalid QBMM linear bulk volume.");

        stencil.outgoing_rates.assign(flux.rate_count(), Accumulator{});
        stencil.neighbors.clear();
        displacements.clear();
        for (const auto face : mesh.faces(cell))
        {
            if (mesh.is_geometry_exterior_face(face))
                continue;
            const auto neighbor = mesh.opposite_or_periodic_neighbor_cell(face, cell);
            require(neighbor >= 0 && static_cast<size_t>(neighbor) < mesh.num_local_cells() && neighbor != cell,
                "QBMM linear reconstruction requires the adjacent cell in its one-ring halo.");
            const double neighbor_volume = geometry.volume(neighbor);
            require(std::isfinite(neighbor_volume) && neighbor_volume > 0, "Invalid QBMM linear neighbor volume.");
            const auto displacement = geometry.cell_displacement(face, cell, neighbor, center, tvd_mc);
            displacements.push_back(displacement);
            stencil.neighbors.push_back({neighbor, neighbor_volume, displacement});
        }
        fit.assign(displacements);
        size_t next_neighbor = 0, next_trace = 0;
        for (const auto face : mesh.faces(cell))
        {
            if (mesh.is_geometry_exterior_face(face))
                continue;
            const size_t neighbor = next_neighbor++;
            const size_t side = mesh.owner_cell(face) == cell ? 0 : 1;
            bool has_outflow = false, has_tie = false;
            for (size_t a = 0; a < flux.rate_count(); ++a)
            {
                const double phi = flux.rate(face, a);
                const double outward = side == 0 ? phi : -phi;
                require(std::isfinite(outward), "Nonfinite QBMM linear overlap family rate.");
                if (outward > 0.)
                {
                    stencil.outgoing_rates[a] += outward;
                    has_outflow = true;
                }
                has_tie |= (outward == 0.);
            }
            if (!has_outflow && !has_tie && limiter == TraceLimiter::Outgoing)
                continue;
            if (next_trace == stencil.traces.size())
                stencil.traces.emplace_back();
            auto& wanted = stencil.traces[next_trace++];
            wanted.face = face;
            wanted.side = side;
            wanted.neighbor = neighbor;
            wanted.offset = geometry.face_offset(face, cell, center, tvd_mc);
            const bool resolved = fit.weights(wanted.offset, wanted.weights);
            require(
                resolved || !has_outflow, "QBMM linear one-ring geometry cannot reproduce this outgoing face offset.");
            if (!resolved)
            {
                // A non-transporting side may use its cell-center trace.
                wanted.weights.clear();
                wanted.center_weights.clear();
            }
            else if (tvd_mc && !fit.weights(displacements[neighbor], wanted.center_weights))
            {
                // The center difference itself is a one-sided projection
                // when the fit loses this direction to numerical rank.
                wanted.center_weights.assign(displacements.size(), 0.);
                wanted.center_weights[neighbor] = 1.;
            }
        }
        stencil.traces.resize(next_trace);
    }
}

double fused(double a, double b, double c)
{
#if defined(__GNUC__) && defined(__FMA__)
    return __builtin_fma(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

bool product_has_range(double product, double a, double b)
{
    // The residual of two 53-bit significands can be much smaller than the
    // rounded product. Leave enough binary64 range for that residual too.
    constexpr double minimum = 0x1p-968;
    return (std::abs(product) >= minimum && std::isfinite(product)) || a == 0. || b == 0.;
}

// The fused residual distinguishes products that round to the same value.
double product_difference(double a, double b, double c, double d, double left, double right)
{
    const double difference = left - right;
    if (a == c && b == d)
        return 0.;
    if (std::abs(difference) > std::max(std::abs(left), std::abs(right)) * (8 * eps))
        return difference;
    return fused(a, b, -right) + fused(-c, d, right);
}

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

double product_quotient(double a, double b, double divisor)
{
    const double product = a * b;
    if (std::isnormal(product) || a == 0. || b == 0.)
        return product / divisor;
    int a_shift, b_shift, divisor_shift;
    const auto leading = std::frexp(a, &a_shift) * std::frexp(b, &b_shift);
    const auto denominator = std::frexp(divisor, &divisor_shift);
    return std::scalbn(leading / denominator, a_shift + b_shift - divisor_shift);
}

double local_substep_limit(const std::vector<CellStencil>& stencils, double cap, const PlanarTransportGeometry* planar)
{
    double limit = std::numeric_limits<double>::infinity();
    for (size_t c = 0; c < stencils.size(); ++c)
    {
        const auto& stencil = stencils[c];
        double rate = 0.;
        for (const auto& outgoing : stencil.outgoing_rates)
            rate = std::max(rate, outgoing.value());
        if (rate == 0.)
            continue;
        double denominator = rate;
        if (planar && planar->ale.old_cell_volumes()[c] > planar->ale.new_cell_volumes()[c])
        {
            // On contraction the minimum volume is at the end of this substep.
            // Rearrange h*rate <= cap*(V_start - h*(V_old - V_new)/dt).
            const auto contraction = planar->ale.old_cell_volumes()[c] - planar->ale.new_cell_volumes()[c];
            denominator += product_quotient(cap, contraction, planar->ale.time_step());
        }
        limit = std::min(limit, product_quotient(cap, stencil.volume, denominator));
    }
    return limit;
}

double donor_cfl(const Accumulator& outgoing_rate, double volume, double h, double cap)
{
    const auto rate = outgoing_rate.value();
    double fraction = product_quotient(rate, h, volume);
    if (fraction >= std::nextafter(cap, 0.) && fraction <= cap && rate > 0.)
    {
        // The rounded aggregate can hide positive outflow on another face.
        auto remainder = outgoing_rate;
        remainder += -rate;
        const double swept = rate * h, allowed = cap * volume;
        double difference;
        double correction;
        if (product_has_range(swept, rate, h) && product_has_range(allowed, cap, volume))
        {
            difference = product_difference(rate, h, cap, volume, swept, allowed);
            correction = h * remainder.value();
        }
        else
        {
            const int rate_shift = std::ilogb(std::max(rate, cap));
            const int volume_shift = std::ilogb(std::max(h, volume));
            const double a = std::scalbn(rate, -rate_shift), c = std::scalbn(cap, -rate_shift);
            const double b = std::scalbn(h, -volume_shift), d = std::scalbn(volume, -volume_shift);
            difference = product_difference(a, b, c, d, a * b, c * d);
            correction = b * std::scalbn(remainder.value(), -rate_shift);
        }
        Accumulator excess;
        excess += difference;
        excess += correction;
        if (excess.value() > 0.)
            fraction = std::nextafter(cap, std::numeric_limits<double>::infinity());
    }
    return fraction;
}

double local_cfl(const std::vector<CellStencil>& stencils, double h, double cap, const StageGeometry* end_geometry)
{
    double maximum = 0;
    for (size_t c = 0; c < stencils.size(); ++c)
    {
        const auto& stencil = stencils[c];
        const double volume =
            end_geometry ? std::min(stencil.volume, end_geometry->volume(static_cast<LO>(c))) : stencil.volume;
        require(std::isfinite(volume) && volume > 0, "Invalid QBMM linear interval volume.");
        for (const auto& outgoing_rate : stencil.outgoing_rates)
            maximum = std::max(maximum, donor_cfl(outgoing_rate, volume, h, cap));
    }
    return maximum;
}

void cell_block(const QbmmPopulationSchema& family, const Flow::CellState& stock, size_t phase, Block& block)
{
    const auto& thermal = stock.phases[phase];
    const auto moments = qbmm_cell_moments(family, qbmm_native_law_detail::kinetic_cell_view(family, stock, phase));
    std::copy(moments.begin(), moments.end(), block.begin());
    block[U] = thermal.internal_energy;
    std::ranges::copy(thermal.moles, block.begin() + FirstSpecies);
    block[W] = 0.;
}

Accumulator material_mass_terms(const QbmmPopulationSchema& family, std::span<const double> moles)
{
    return qbmm_explicit_detail::material_mass_terms(moles, family.catalog());
}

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

struct DensityBounds
{
    struct Stock
    {
        double amount, volume;

        bool operator<(const Stock& other) const
        {
            return cross_difference(amount, other.volume, other.amount, volume) < 0.;
        }
    };
    struct Channel
    {
        size_t column;
        Stock minimum, maximum;
    };
    std::vector<Channel> channels;

    void assign(const CellStencil& stencil, const Block& center, std::span<const Block> neighbors)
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

    void check(const Block& stock, double volume) const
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
};

struct EnergyBounds
{
    struct Stock
    {
        double energy;
        double mass;
        double mass_correction;

        static Stock from(const QbmmPopulationSchema& family, const Block& block)
        {
            const auto [high, correction] = material_mass_terms(family, moles(block)).components();
            return {block[U], high, correction};
        }

        void scale(int energy_shift, int mass_shift)
        {
            energy = std::scalbn(energy, -energy_shift);
            mass = std::scalbn(mass, -mass_shift);
            mass_correction = std::scalbn(mass_correction, -mass_shift);
        }
    };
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

template<class View> void read_block(const View& view, LO row, size_t first, Block& block)
{
    for (size_t q = 0; q < block.size(); ++q)
        block[q] = view(row, first + q);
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

double material_volume(double mass, double density)
{
    return qbmm_detail::product({mass}, density);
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

struct CapillaryPacket
{
    double volume = 0., theta = 0., caloric = 0.;
    bool loses_precision = false;
};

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

struct LimitedTrace
{
    Block block;
    std::optional<StageThermal> thermal;
    CapillaryPacket capillary;
    bool returned = false;
};

struct TraceScratch
{
    Block center, transfer, remainder;
    std::vector<Block> neighbors;
    std::vector<LimitedTrace> traces;
    std::vector<Block> increments, slopes, jumps;
    std::vector<Accumulator> retained;
    DensityBounds bounds;
    std::vector<EnergyBounds::Stock> energy;
    std::vector<Vec3> occupied_displacements;
    std::vector<double> energy_jumps;
    std::vector<double> energy_weights, mc;
    PhaseThermalState thermal;
    Flow::CellState capillary_cell;
    std::vector<double> composition;
    FaceOffsetFit energy_fit;

    void resize(size_t width, const std::vector<CellStencil>& stencils, bool tvd_mc)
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
};

void limit_traces(const Flow::Options& options, size_t phase, size_t family_index, const CellStencil& stencil,
    const FaceRates& flux, const PhaseThermalState& thermal_guess, const Vector& velocity, const Vector& drift,
    double pressure, double h, double dt, TraceLimiter limiter, bool tvd_mc, TraceScratch& scratch)
{
    const auto& family = *options.qbmm_families[phase];
    const bool capillary = qbmm_detail::active_capillary_family(options, phase);
    if (capillary)
    {
        auto& thermal = scratch.capillary_cell.phases[phase];
        thermal.thermodynamics = thermal_guess.thermodynamics;
        thermal.temperature = thermal_guess.temperature;
        thermal.absolute_pressure = pressure;
    }
    const auto& center = scratch.center;
    const auto neighbors = std::span(scratch.neighbors).first(stencil.neighbors.size());
    auto traces = std::span(scratch.traces).first(stencil.traces.size());
    auto slopes = std::span(scratch.slopes).first(stencil.traces.size());
    const bool singleton =
        center[H0] != 0. && invert_qbmm_moments({center[H0], center[H1], center[H2], center[H3]}).active_atoms == 1;
    EnergyBounds energy;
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
    const auto& outgoing_rate = stencil.outgoing_rates[flux.rate_index(family_index)];
    const auto rate = outgoing_rate.value();
    Accumulator retained_volume;
    retained_volume += fused(-h, rate, stencil.volume);
    auto rate_remainder = outgoing_rate;
    rate_remainder += -rate;
    retained_volume += -h * rate_remainder.value();
    require(retained_volume.value() > 0., "QBMM linear all-face donor retention must be positive.");

    const auto reconstruct = [&](size_t face, double factor)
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
    };
    const auto recover_capillary = [&](LimitedTrace& trace, double outward)
    {
        trace.capillary =
            recover_capillary_packet(scratch.capillary_cell, options, phase, trace.block, h, outward, stencil.volume);
        if (outward == 0.)
            require(!trace.capillary.loses_precision, "QBMM linear capillary tie loses receipt precision.");
    };
    const auto certify_donor = [&](double factor)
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
                                         return_physical_packet(material_mass(family, moles(transfer)), packet.theta,
                                             0., packet.caloric, velocity, drift, reference_volume, dt, packet.volume);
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
                            const auto slip = qbmm_detail::product_terms(
                                {trace_mass, h, .5, normal_slip}, stencil.volume, eps, density);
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
    };

    const auto limit = [&](auto&& certify, double initial)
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
    };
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
    const double factor = limit(certify_donor, initial);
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

template<class View>
void stage_stocks(const Flow::Options& options, const Flow::State& stage, const std::vector<size_t>& phases,
    size_t width, const View& values, Block& block)
{
    for (size_t c = 0; c < stage.cells.size(); ++c)
        for (size_t a = 0; a < phases.size(); ++a)
        {
            const auto cell = static_cast<LO>(c);
            const auto& family = *options.qbmm_families[phases[a]];
            cell_block(family, stage.cells[c], phases[a], block);
            check_realizable(family, block, "stage cell stock");
            for (size_t q = 0; q < width; ++q)
                values(cell, a * width + q) = block[q];
        }
}

struct TraceColumns
{
    static constexpr double returned_marker = -1.;
    size_t block;
    bool supplied_slip;
    size_t density() const { return block; }
    // Active families send their solved stage derivative instead of a uniform EOS density.
    size_t capillary_theta() const { return density(); }
    size_t caloric() const { return block + 1; }
    size_t marker() const { return block + 2; }
    size_t volume() const { return block + 3; }
    size_t carrier() const { return block + 4; }
    size_t drift() const { return carrier() + dimensions; }
    size_t width() const { return supplied_slip ? drift() + dimensions : drift(); }
};

template<class Stocks, class Traces>
void stage_traces(const Flow::Options& options, const Flow::State& accepted, const Flow::State& guess,
    const std::vector<size_t>& phases, const std::vector<CellStencil>& stencils, const FaceRates& flux,
    const TraceColumns& columns, const Stocks& stocks, const Traces& traces, double h, double dt, TraceLimiter limiter,
    bool tvd_mc, TraceScratch& scratch)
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
                    traces(face.face, first + columns.marker()) = TraceColumns::returned_marker;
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
                traces(face.face, first + columns.marker()) = 1.;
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

template<class Traces, class Packets>
void stage_packets(const Mesh& mesh, const Flow::Options& options, const FaceRates& flux,
    const std::vector<size_t>& phases, const TraceColumns& columns, const Traces& traces, const Packets& packets,
    std::vector<FaceInterval>& intervals, Accumulator& caloric, Accumulator& energy, double h, bool tvd_mc,
    unsigned long long& returned_packets, Block& trace, Block& transfer)
{
    for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        const bool wall = mesh.is_geometry_exterior_face(face);
        for (size_t a = 0; a < phases.size(); ++a)
        {
            const double phi = flux.rate(face, a);
            const double normal_slip = flux.slip(face, a);
            const auto phase = phases[a];
            const auto& family = *options.qbmm_families[phase];
            const bool capillary = qbmm_detail::active_capillary_family(options, phase);
            auto& interval = intervals[f * phases.size() + a];
            for (size_t side = 0; side < sides; ++side)
            {
                const double sign = side == 0 ? 1. : -1.;
                const double outward = sign * phi;
                const bool selected = !wall && outward >= 0;
                const size_t first = (a * sides + side) * columns.width();
                const double marker = traces(face, first + columns.marker());
                const bool returned = tvd_mc && selected && outward > 0 && marker == TraceColumns::returned_marker;
                require(returned || marker == (selected ? 1. : 0.),
                    "QBMM linear face has no unique certified donor trace.");
                // The canonical owner publishes zeros for both cells and counts
                // one return, independent of which rank owns the donor.
                returned_packets += returned;
                std::ranges::fill(transfer, 0.);
                if (selected && !returned)
                {
                    read_block(traces, face, first, trace);
                    check_realizable(family, trace, "face trace");
                    if (trace[H0] != 0)
                    {
                        const auto donor_volume = traces(face, first + columns.volume());
                        // Tied relative rates supply two half-branch derivatives
                        // to the anchor without withdrawing any stock.
                        double density = 0.;
                        if (capillary)
                        {
                            const auto theta = traces(face, first + columns.capillary_theta());
                            require(
                                std::isfinite(theta) && theta > 0., "Invalid QBMM linear capillary face derivative.");
                            interval.theta += theta;
                            if (normal_slip != 0.)
                                interval.slip.append(qbmm_detail::product_terms({theta, normal_slip}));
                        }
                        else
                        {
                            density = traces(face, first + columns.density());
                            require(std::isfinite(density) && density > 0, "Invalid QBMM linear face EOS density.");
                            const auto trace_mass = material_mass(family, moles(trace));
                            const double stage_weight = outward == 0. ? .25 : .5;
                            interval.theta.append(qbmm_detail::product_terms(
                                {trace_mass, h, stage_weight}, donor_volume, qbmm_reconstruction_tolerance, density));
                            if (normal_slip != 0.)
                                interval.slip.append(
                                    qbmm_detail::product_terms({trace_mass, h, stage_weight, normal_slip}, donor_volume,
                                        qbmm_reconstruction_tolerance, density));
                        }
                        if (outward > 0.)
                        {
                            withdrawal(family, trace, h, outward, donor_volume, transfer);
                            const auto mass = material_mass(family, moles(transfer));
                            if (capillary)
                            {
                                // Use the same physical packet certified by the donor limiter.
                                transfer[W] = trace[W];
                                require(std::isfinite(transfer[W]) && transfer[W] > 0.,
                                    "Invalid QBMM linear capillary face withdrawal.");
                                caloric.append(
                                    qbmm_detail::product_terms({traces(face, first + columns.caloric()), .5}));
                            }
                            else
                            {
                                transfer[W] = represented(material_volume(mass, density));
                                caloric.append(
                                    qbmm_detail::product_terms({mass, traces(face, first + columns.caloric()), .5}));
                            }
                            interval.momentum[side][Mass].append(qbmm_detail::product_terms({mass, sign * .5}));
                            for (size_t axis = 0; axis < dimensions; ++axis)
                                interval.momentum[side][CarrierMomentum + axis].append(qbmm_detail::product_terms(
                                    {mass, traces(face, first + columns.carrier() + axis), sign * .5}));
                            if (columns.supplied_slip)
                                for (size_t axis = 0; axis < dimensions; ++axis)
                                    interval.momentum[side][DriftMomentum + axis].append(qbmm_detail::product_terms(
                                        {mass, traces(face, first + columns.drift() + axis), sign * .5}));
                            energy += .5 * std::abs(transfer[U]);
                        }
                    }
                }
                for (size_t q = 0; q < columns.block; ++q)
                {
                    packets(face, (a * sides + side) * columns.block + q) = transfer[q];
                    interval.direction[side][q].append(qbmm_detail::product_terms({sign * .5, transfer[q]}));
                }
            }
        }
    }
}

double balance(double before, double after, Accumulator defect, const Accumulator& gross, double tolerance)
{
    defect += before;
    defect += -after;
    const auto gross_value = gross.value();
    double scale = gross_value + std::abs(before) + std::abs(after);
    auto change = defect.value();
    if (std::isinf(scale) && std::isfinite(gross_value))
    {
        scale = std::scalbn(gross_value, -2) + std::scalbn(std::abs(before), -2) + std::scalbn(std::abs(after), -2);
        change = std::scalbn(change, -2);
    }
    const double normalized = relative_difference(change, scale) / tolerance;
    require(normalized <= 1., "QBMM linear transport fails its represented cell/face balance.");
    return normalized;
}

void record_residual(TransportResult& result, size_t channel, double residual)
{
    if (channel == H0)
        result.maximum_population_residual = std::max(result.maximum_population_residual, residual);
    else if (channel == H2 || channel == H3)
        result.maximum_shape_residual = std::max(result.maximum_shape_residual, residual);
    else if (channel == U)
        result.maximum_energy_residual = std::max(result.maximum_energy_residual, residual);
    else if (channel == H1 || channel >= FirstSpecies)
        result.maximum_species_residual = std::max(result.maximum_species_residual, residual);
}

struct StepTransfer
{
    Accumulator net, gross;

    void add(double amount, double sign)
    {
        net += amount * sign;
        gross += std::abs(amount) * std::abs(sign);
    }
};

template<class Packets>
void apply_stage(const Mesh& mesh, const Flow::Options& options, Flow::State& stage, const std::vector<size_t>& phases,
    size_t width, const Packets& packets, std::vector<StepTransfer>& step, TransportResult& result, Block& before,
    Block& after, std::vector<StepTransfer>& stage_transfer)
{
    const double tolerance = options.conservation_relative_tolerance;
    for (size_t c = 0; c < stage.cells.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        for (size_t a = 0; a < phases.size(); ++a)
        {
            const auto phase = phases[a];
            const auto& family = *options.qbmm_families[phase];
            cell_block(family, stage.cells[c], phase, before);
            std::ranges::fill(stage_transfer, StepTransfer{});
            for (const auto face : mesh.faces(cell))
            {
                const size_t side = mesh.owner_cell(face) == cell ? 0 : 1;
                const size_t out = (a * sides + side) * width, in = (a * sides + 1 - side) * width;
                for (size_t q = 0; q < width; ++q)
                {
                    const double incoming = packets(face, in + q), outgoing = packets(face, out + q);
                    stage_transfer[q].add(incoming, 1.);
                    stage_transfer[q].add(outgoing, -1.);
                    auto& average = step[(c * phases.size() + a) * width + q];
                    average.add(incoming, .5);
                    average.add(outgoing, -.5);
                }
            }
            if (stage_transfer[H0].gross.value() == 0.)
                continue;
            // The donor owner certified the part retained after these same
            // represented outgoing packets. Incoming packets are nonnegative
            // measures. Apply their sum in canonical extensive stock units.
            for (size_t q = 0; q < width; ++q)
            {
                if (q == H1 || q == W)
                    continue;
                auto endpoint = stage_transfer[q].net;
                endpoint += before[q];
                after[q] = represented(endpoint);
            }
            check_realizable(family, after, "forward-Euler endpoint");
            for (size_t q = 0; q < width; ++q)
                if (q != W)
                {
                    const double residual =
                        balance(before[q], after[q], stage_transfer[q].net, stage_transfer[q].gross, tolerance);
                    result.maximum_stage_residual = std::max(result.maximum_stage_residual, residual);
                    record_residual(result, q, residual);
                }
            store_block(stage.cells[c], phase, after);
        }
    }
}

void complete_substep(const Flow::Options& options, const Flow::State& start, Flow::State& stage,
    const std::vector<size_t>& phases, size_t width, const std::vector<StepTransfer>& step,
    std::vector<CellInterval>& volumes, TransportResult& result, Block& before, Block& second_euler, Block& after)
{
    const double tolerance = options.conservation_relative_tolerance;
    for (size_t c = 0; c < stage.cells.size(); ++c)
        for (size_t a = 0; a < phases.size(); ++a)
        {
            const auto phase = phases[a];
            const auto& family = *options.qbmm_families[phase];
            cell_block(family, start.cells[c], phase, before);
            cell_block(family, stage.cells[c], phase, second_euler);
            const auto base = (c * phases.size() + a) * width;
            // Evaluate the conservative form of SSPRK2 directly, rounding
            // the accepted stock once after both actual face increments.
            // The convex stage average is checked independently below.
            for (size_t q = 0; q < width; ++q)
                if (q != H1 && q != W)
                {
                    auto update = step[base + q].net;
                    update += before[q];
                    after[q] = represented(update);
                }
            check_realizable(family, after, "SSPRK2 endpoint");
            for (size_t q = 0; q < width; ++q)
                if (q != W)
                {
                    const auto& transfer = step[base + q];
                    Accumulator half_change;
                    const double first = before[q], second = second_euler[q];
                    if (std::signbit(first) == std::signbit(second))
                        half_change += .5 * (second - first);
                    else
                    {
                        half_change += -.5 * first;
                        half_change += .5 * second;
                    }
                    const double residual =
                        std::max(balance(before[q], after[q], transfer.net, transfer.gross, tolerance),
                            balance(before[q], after[q], half_change, transfer.gross, tolerance));
                    result.maximum_step_residual = std::max(result.maximum_step_residual, residual);
                    record_residual(result, q, residual);
                }
            auto& volume = volumes[c * phases.size() + a];
            volume.work_volume.append(step[base + W].net);
            if (qbmm_detail::active_capillary_family(options, phase) && after[H0] > 0)
                require(volume.work_volume.value() >= 0,
                    "QBMM linear capillary work volume is inconsistent with the transported stock.");
            volume.gross_volume.append(step[base + W].gross);
            store_block(stage.cells[c], phase, after);
        }
}
} // namespace

std::vector<PlanarFaceGeometry> capture_planar_face_geometry(const Mesh& mesh)
{
    const auto execution = acquire_mesh_execution(mesh);
    std::vector<PlanarFaceGeometry> faces(mesh.num_faces());
    for (size_t f = 0; f < faces.size(); ++f)
    {
        const auto face = static_cast<LO>(f);
        if (mesh.is_geometry_exterior_face(face))
            continue;
        const auto owner = mesh.owner_cell(face), neighbor = mesh.neighbor_cell(face);
        if (owner < 0 || neighbor < 0)
            continue; // Fringe faces have no owned row in the reconstruction.
        faces[f] = {mesh.cell_center_vector(face, owner), planar_face_offset(mesh, face, owner),
            planar_face_offset(mesh, face, neighbor), mesh.face_area_vector(face)};
    }
    return faces;
}

TransportResult transport(const SP<const Flow::Mesh>& grid, const Flow::Options& options, const Flow::State& accepted,
    const Flow::State& thermodynamic_guess, Flow::State& candidate, const Flow::Traits::scalar_face_type& carrier_flux,
    const std::vector<std::vector<double>>& accepted_material_volumes, double dt, size_t corrector,
    TraceLimiter limiter, const PlanarTransportGeometry* planar)
{
    const auto& mesh = *grid;
    const auto owned_cells = mesh.owned_cell_map(), overlap_cells = mesh.overlap_cell_map();
    const auto owned_faces = mesh.owned_face_map(), overlap_faces = mesh.overlap_face_map();
    const auto& comm = *owned_cells->getComm();
    const size_t nc = mesh.num_owned_cells(), nf = mesh.num_owned_faces(), np = options.qbmm_families.size();
    const double cap = options.qbmm_model.linear_cfl;
    const int max_substeps = options.qbmm_model.maximum_linear_substeps;
    const auto slope_limiter = options.qbmm_model.linear_slope_limiter;
    const bool tvd_mc = slope_limiter == QbmmModelOptions::LinearSlopeLimiter::TvdMc;
    const auto velocity = options.qbmm_model.velocity;
    const bool supplied_slip = velocity == QbmmModelOptions::Velocity::SuppliedPhaseSlip;
    const auto validate = [&](const char* context, auto&& operation)
    { collective_detail::collective_local_validation(mesh, context, operation); };

    collective_detail::require_uniform_value(mesh, int(planar != nullptr), "QBMM linear planar transport selection");
    collective_detail::require_uniform_value(mesh, int(velocity), "QBMM linear velocity selection");
    if (planar)
        planar->ale.validate(mesh, dt);
    FaceRates transport_flux{carrier_flux, std::nullopt, std::nullopt};

    TransportResult result;
    std::vector<size_t> phases;
    std::vector<CellStencil> stencils, end_stencils;
    std::vector<Vec3> displacements;
    FaceOffsetFit stencil_fit;
    TraceColumns columns{.block = 0, .supplied_slip = supplied_slip};
    std::vector<FaceInterval> faces;
    std::vector<CellInterval> volumes;
    Accumulator caloric, energy;
    TraceScratch trace_scratch;
    Block before, after, second_euler;
    std::vector<StepTransfer> stage_transfer, step;
    unsigned long long returned_packets = 0;
    validate("QBMM linear transport setup",
        [&]
        {
            require(accepted.cells.size() == nc && candidate.cells.size() == nc &&
                        thermodynamic_guess.cells.size() == nc && accepted_material_volumes.size() == nc,
                "QBMM linear owned-cell layout differs.");
            require(std::isfinite(dt) && dt > 0 && cap > 0 && cap <= .5 && max_substeps > 0,
                "Invalid QBMM linear interval or CFL policy.");
            require(tvd_mc || slope_limiter == QbmmModelOptions::LinearSlopeLimiter::RealizabilityOnly,
                "Invalid QBMM linear slope limiter.");
            require(supplied_slip || velocity == QbmmModelOptions::Velocity::SharedCarrier,
                "QBMM linear transport requires shared carrier or supplied phase slip.");
            for (size_t p = 0; p < np; ++p)
                if (options.qbmm_families[p])
                {
                    const size_t width = FirstSpecies + options.qbmm_families[p]->catalog().species().size();
                    require(phases.empty() || columns.block == width, "QBMM linear family catalog sizes differ.");
                    columns.block = width;
                    phases.push_back(p);
                }
            require(!phases.empty(), "QBMM linear mode has no bound phase.");
            if (qbmm_detail::active_capillarity(options))
            {
                auto& capillary_cell = trace_scratch.capillary_cell;
                capillary_cell.phases.resize(np);
                capillary_cell.phase_numbers.resize(np);
                capillary_cell.qbmm_shape.resize(np);
                for (const auto phase : phases)
                    if (qbmm_detail::active_capillary_family(options, phase))
                    {
                        capillary_cell.phases[phase].moles.resize(columns.block - FirstSpecies);
                        capillary_cell.phase_numbers[phase].emplace();
                        capillary_cell.qbmm_shape[phase].emplace();
                    }
            }
            result.owned_flux.resize(np);
            result.integrated_faces.resize(nf);
            result.advected_material_volumes = accepted_material_volumes;
            faces.resize(nf * phases.size());
            volumes.resize(nc * phases.size());
            before.resize(columns.block);
            after.resize(columns.block);
            second_euler.resize(columns.block);
            stage_transfer.resize(columns.block);
            step.resize(nc * phases.size() * columns.block);
            for (const auto p : phases)
                result.owned_flux[p].resize(nf);
            for (auto& face : faces)
                for (auto& direction : face.direction)
                    direction.resize(columns.block);
            for (size_t c = 0; c < nc; ++c)
            {
                require(accepted_material_volumes[c].size() == np, "QBMM linear material-volume layout differs.");
                for (size_t a = 0; a < phases.size(); ++a)
                {
                    const double volume = accepted_material_volumes[c][phases[a]];
                    require(std::isfinite(volume) && volume >= 0, "Invalid QBMM linear accepted material volume.");
                    auto& cell = volumes[c * phases.size() + a];
                    cell.work_volume += volume;
                    cell.gross_volume += volume;
                }
            }
        });

    // These maps and exchange buffers are private to one corrector and its
    // fixed family/catalog order. Each stage overwrites them before use.
    collective_detail::require_uniform_value(mesh, corrector, "QBMM linear corrector index");
    collective_detail::require_uniform_value(mesh, static_cast<int>(limiter), "QBMM linear trace limiter");
    collective_detail::require_uniform_value(mesh, static_cast<int>(slope_limiter), "QBMM linear slope limiter");
    collective_detail::require_uniform_value(mesh, dt, "QBMM linear requested interval");
    collective_detail::require_uniform_value(mesh, cap, "QBMM linear CFL cap");
    collective_detail::require_uniform_value(mesh, max_substeps, "QBMM linear substep cap");
    collective_detail::require_uniform_value(mesh, phases.size(), "QBMM linear family count");
    for (const auto phase : phases)
    {
        const auto& family = *options.qbmm_families[phase];
        collective_detail::require_uniform_value(mesh, phase, "QBMM linear phase index");
        collective_detail::require_uniform_value(mesh, family.fingerprint(), "QBMM linear family fingerprint");
        collective_detail::require_uniform_value(
            mesh, family.catalog().fingerprint(), "QBMM linear catalog fingerprint");
    }
    const Import cell_import(owned_cells, overlap_cells), face_import(owned_faces, overlap_faces);
    std::optional<Overlap> stocks, packets, relative_carrier, drifts;
    std::array<std::optional<Overlap>, 2> supplied_rates;
    std::optional<MultiVector> donor_traces, canonical_traces;
    validate("QBMM linear owner/ghost buffers",
        [&]
        {
            stocks.emplace(cell_import, owned_cells, overlap_cells, phases.size() * columns.block);
            packets.emplace(face_import, owned_faces, overlap_faces, phases.size() * sides * columns.block);
            donor_traces.emplace(overlap_faces, phases.size() * sides * columns.width());
            canonical_traces.emplace(owned_faces, phases.size() * sides * columns.width());
            if (supplied_slip)
            {
                drifts.emplace(cell_import, owned_cells, overlap_cells, phases.size() * dimensions);
                supplied_rates[0].emplace(face_import, owned_faces, overlap_faces, phases.size() * 2);
                if (planar)
                    supplied_rates[1].emplace(face_import, owned_faces, overlap_faces, phases.size() * 2);
            }
        });
    if (planar)
    {
        validate("QBMM linear planar carrier and geometry",
            [&]
            {
                require(
                    planar->old_faces.size() == mesh.num_faces(), "QBMM linear planar face geometry layout differs.");
                const auto finite = [](const Vec3& value)
                { return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z); };
                require(std::ranges::all_of(planar->old_faces,
                            [&](const PlanarFaceGeometry& face)
                            {
                                return finite(face.owner_to_neighbor) && finite(face.owner_to_face) &&
                                       finite(face.neighbor_to_face) && finite(face.area_vector);
                            }),
                    "QBMM linear planar face geometry is nonfinite.");
                relative_carrier.emplace(face_import, owned_faces, overlap_faces, 1);
                const auto values = relative_carrier->write();
                for (size_t f = 0; f < nf; ++f)
                {
                    const auto face = static_cast<LO>(f);
                    const double relative = carrier_flux.local_value(face) - planar->ale.face_mesh_fluxes()[f];
                    require(std::isfinite(relative), "QBMM linear relative carrier flux is nonfinite.");
                    require(!mesh.is_geometry_exterior_face(face) || (mesh.is_boundary_face(face) && relative == 0.),
                        "QBMM linear planar transport requires impermeable physical walls.");
                    values(face, 0) = relative == 0. ? 0. : relative;
                }
            });
        relative_carrier->synchronize();
        transport_flux.relative = relative_carrier->read();
    }
    if (supplied_slip)
    {
        validate("QBMM linear prescribed phase drift",
            [&]
            {
                const auto values = drifts->write();
                for (size_t c = 0; c < nc; ++c)
                {
                    require(
                        accepted.cells[c].drift_velocity.size() == np, "QBMM linear prescribed drift layout differs.");
                    for (size_t a = 0; a < phases.size(); ++a)
                        for (size_t axis = 0; axis < dimensions; ++axis)
                            values(c, a * dimensions + axis) =
                                finite_rate(accepted.cells[c].drift_velocity[phases[a]].component(axis),
                                    "QBMM linear prescribed drift is nonfinite.");
                }
            });
        drifts->synchronize();
    }
    const auto set_supplied_rates = [&](const StageGeometry& geometry, Overlap& rates, FaceRates& flux)
    {
        flux.supplied.reset();
        validate("QBMM linear canonical supplied-slip rates",
            [&]
            {
                const auto execution = acquire_mesh_execution(mesh);
                const auto values = rates.write();
                const auto drift = drifts->read();
                for (size_t f = 0; f < nf; ++f)
                {
                    const auto face = static_cast<LO>(f);
                    if (mesh.is_geometry_exterior_face(face))
                    {
                        for (size_t a = 0; a < phases.size(); ++a)
                        {
                            values(face, 2 * a) = 0.;
                            values(face, 2 * a + 1) = 0.;
                        }
                        continue;
                    }
                    const auto owner = mesh.owner_cell(face);
                    const auto neighbor = mesh.opposite_or_periodic_neighbor_cell(face, owner);
                    require(owner >= 0 && neighbor >= 0 && static_cast<size_t>(owner) < mesh.num_local_cells() &&
                                static_cast<size_t>(neighbor) < mesh.num_local_cells(),
                        "QBMM linear prescribed slip requires both adjacent cells.");
                    const auto area = geometry.face_area_vector(face);
                    const double carrier = carrier_flux.local_value(face);
                    const double mesh_sweep = planar ? planar->ale.face_mesh_fluxes()[f] : 0.;
                    for (size_t a = 0; a < phases.size(); ++a)
                    {
                        Vector owner_drift, neighbor_drift;
                        for (size_t axis = 0; axis < dimensions; ++axis)
                        {
                            const auto column = a * dimensions + axis;
                            owner_drift.component(axis) = drift(owner, column);
                            neighbor_drift.component(axis) = drift(neighbor, column);
                        }
                        values(face, 2 * a) = projected_rate(carrier, area, owner_drift, &neighbor_drift, mesh_sweep);
                        values(face, 2 * a + 1) = projected_rate(0., area, owner_drift, &neighbor_drift);
                    }
                }
            });
        rates.synchronize();
        flux.supplied = rates.read();
    };

    const auto maximum = [&](double value)
    {
        double global = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &value, &global);
        return global;
    };
    double local_limit = 0, limit = 0;
    const auto update_substep_limit = [&]
    {
        validate("QBMM linear all-face CFL limit", [&] { local_limit = local_substep_limit(stencils, cap, planar); });
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &local_limit, &limit);
    };
    const auto rebuild_stencils = [&](const StageGeometry& geometry, const FaceRates& flux, auto& cells)
    {
        validate(planar ? "QBMM linear planar stage geometry" : "QBMM linear transport setup",
            [&]
            {
                const auto execution = acquire_mesh_execution(mesh);
                cell_stencils(mesh, flux, geometry, limiter, tvd_mc, cells, displacements, stencil_fit);
            });
    };
    size_t active_rates = 0;
    const bool moving_slip = planar && supplied_slip;
    const StageGeometry first_geometry(mesh, planar, dt, dt);
    if (supplied_slip)
        set_supplied_rates(first_geometry, *supplied_rates[active_rates], transport_flux);
    rebuild_stencils(first_geometry, transport_flux, stencils);
    validate("QBMM linear trace workspace", [&] { trace_scratch.resize(columns.block, stencils, tvd_mc); });
    if (!planar)
        update_substep_limit();

    Flow::State start;
    double remaining = dt;
    while (remaining > 0)
    {
        if (result.substeps >= max_substeps)
            throw std::runtime_error("QBMM linear transport exhausted its subcycle cap.");
        if (planar)
            update_substep_limit();
        double h = std::min(remaining, limit);
        FaceRates end_flux = transport_flux;
        for (;;)
        {
            h = exact_interval_substep(remaining, h);
            require(h > 0 && (h == remaining || remaining - h < remaining),
                "QBMM linear subcycle has no representable time progress.");
            const StageGeometry end_geometry(mesh, planar, dt, remaining - h);
            if (moving_slip)
            {
                set_supplied_rates(end_geometry, *supplied_rates[1 - active_rates], end_flux);
                rebuild_stencils(end_geometry, end_flux, end_stencils);
            }
            double local_used = 0;
            validate("QBMM linear fractions actually used",
                [&]
                {
                    local_used = local_cfl(stencils, h, cap, planar && !moving_slip ? &end_geometry : nullptr);
                    if (moving_slip)
                        local_used = std::max(local_used, local_cfl(end_stencils, h, cap, nullptr));
                });
            const double used = maximum(local_used);
            if (used <= cap)
            {
                result.maximum_cfl = std::max(result.maximum_cfl, used);
                break;
            }
            const double smaller = std::nextafter(h, 0.);
            if (moving_slip)
            {
                const double rescaled = h * (cap / used);
                h = std::min(smaller, rescaled > 0. ? rescaled : h * .5);
            }
            else
                h = smaller;
        }

        validate("QBMM linear SSPRK2 substep setup",
            [&]
            {
                start = candidate;
                std::ranges::fill(step, StepTransfer{});
                result.substep_durations.push_back(h);
            });
        for (int rk_stage = 0; rk_stage < 2; ++rk_stage)
        {
            // The first Euler stock belongs to the end geometry. That stencil is also
            // the start geometry for the next substep after the extensive RK average.
            if (planar && rk_stage == 1)
            {
                if (moving_slip)
                {
                    stencils.swap(end_stencils);
                    active_rates = 1 - active_rates;
                    transport_flux.supplied = end_flux.supplied;
                }
                else
                    rebuild_stencils(StageGeometry(mesh, planar, dt, remaining - h), transport_flux, stencils);
                validate("QBMM linear trace workspace", [&] { trace_scratch.resize(columns.block, stencils, tvd_mc); });
            }
            validate("QBMM linear owned stage stocks",
                [&] { stage_stocks(options, candidate, phases, columns.block, stocks->write(), before); });
            stocks->synchronize();
            const char* trace_context =
                rk_stage == 0 ? "QBMM SSPRK2 stage 1 donor traces" : "QBMM SSPRK2 stage 2 donor traces";
            validate(trace_context,
                [&]
                {
                    donor_traces->putScalar(0.);
                    canonical_traces->putScalar(0.);
                    try
                    {
                        stage_traces(options, accepted, thermodynamic_guess, phases, stencils, transport_flux, columns,
                            stocks->read(), donor_traces->getLocalViewHost(Tpetra::Access::ReadWrite), h, dt, limiter,
                            tvd_mc, trace_scratch);
                    }
                    catch (const std::exception& error)
                    {
                        throw std::invalid_argument(std::string(trace_context) + ": " + error.what());
                    }
                });
            // ADD combines the two disjoint direction slots. Each nonzero
            // slot has exactly one cell-owner writer, verified by its marker.
            canonical_traces->doExport(*donor_traces, face_import, Tpetra::ADD);
            validate("QBMM linear canonical face packets",
                [&]
                {
                    stage_packets(mesh, options, transport_flux, phases, columns,
                        canonical_traces->getLocalViewHost(Tpetra::Access::ReadOnly), packets->write(), faces, caloric,
                        energy, h, tvd_mc, returned_packets, trace_scratch.center, trace_scratch.transfer);
                });
            packets->synchronize();
            validate("QBMM linear represented forward-Euler endpoint",
                [&]
                {
                    apply_stage(mesh, options, candidate, phases, columns.block, packets->read(), step, result, before,
                        after, stage_transfer);
                });
        }
        validate("QBMM linear represented SSPRK2 endpoint",
            [&]
            {
                complete_substep(options, start, candidate, phases, columns.block, step, volumes, result, before,
                    second_euler, after);
            });
        ++result.substeps;
        remaining -= h;
    }

    validate("QBMM linear interval receipts and work volumes",
        [&]
        {
            Accumulator interval;
            interval += dt;
            for (const auto h : result.substep_durations)
                interval += -h;
            require(interval.value() == 0., "QBMM linear substeps do not cover the requested interval exactly.");
            for (size_t c = 0; c < nc; ++c)
                for (size_t a = 0; a < phases.size(); ++a)
                {
                    const auto phase = phases[a];
                    const auto& cell = volumes[c * phases.size() + a];
                    const auto& state = candidate.cells[c];
                    if (*state.phase_numbers[phase] == 0)
                    {
                        const bool valid_volume = relative_difference(cell.work_volume.value(),
                                                      cell.gross_volume.value()) <= 2 * qbmm_reconstruction_tolerance;
                        require(state.phases[phase].internal_energy == 0 && valid_volume,
                            "An empty QBMM linear endpoint has inconsistent energy or work volume.");
                        result.advected_material_volumes[c][phase] = 0.;
                    }
                    else
                    {
                        require(cell.work_volume.value() > 0., "QBMM linear material work volume is nonpositive.");
                        result.advected_material_volumes[c][phase] = represented(cell.work_volume);
                    }
                }
            for (size_t f = 0; f < nf; ++f)
            {
                Accumulator forward, backward, net_mass, theta, slip, material_volume;
                std::array<Accumulator, dimensions> drift;
                for (size_t a = 0; a < phases.size(); ++a)
                {
                    const auto& interval = faces[f * phases.size() + a];
                    forward.append(interval.momentum[0][Mass]);
                    const auto [negative_mass, correction] = interval.momentum[1][Mass].components();
                    backward += -negative_mass;
                    backward += -correction;
                    net_mass.append(interval.momentum[0][Mass]);
                    net_mass.append(interval.momentum[1][Mass]);
                    theta.append(interval.theta);
                    slip.append(interval.slip);
                    material_volume.append(interval.direction[0][W]);
                    material_volume.append(interval.direction[1][W]);
                    if (supplied_slip)
                        for (size_t axis = 0; axis < dimensions; ++axis)
                        {
                            drift[axis].append(interval.momentum[0][DriftMomentum + axis]);
                            drift[axis].append(interval.momentum[1][DriftMomentum + axis]);
                        }
                    result.owned_flux[phases[a]][f] =
                        face_receipt(interval, dt, transport_flux.carrier(static_cast<LO>(f)));
                }
                auto& physical = result.integrated_faces[f];
                physical.forward_mass = rounded_rate(forward);
                physical.backward_mass = rounded_rate(backward);
                physical.net_mass = rounded_rate(net_mass);
                physical.theta = rounded_rate(theta);
                physical.slip = rounded_rate(slip);
                physical.material_volume = rounded_rate(material_volume);
                for (size_t axis = 0; axis < dimensions; ++axis)
                    physical.drift[axis] = rounded_rate(drift[axis]);
            }
            result.local_caloric_transport_magnitude = represented(caloric);
            result.local_energy_transport_magnitude = represented(energy);
        });
    validate_closed_balances(
        mesh, options, accepted, candidate, phases, columns.block, accepted_material_volumes, result);
    result.maximum_stage_residual = maximum(result.maximum_stage_residual);
    result.maximum_step_residual = maximum(result.maximum_step_residual);
    result.maximum_species_residual = maximum(result.maximum_species_residual);
    result.maximum_population_residual = maximum(result.maximum_population_residual);
    result.maximum_shape_residual = maximum(result.maximum_shape_residual);
    result.maximum_energy_residual = maximum(result.maximum_energy_residual);
    if (tvd_mc)
    {
        unsigned long long global_returned = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &returned_packets, &global_returned);
        result.upstream_returned_packets = global_returned;
    }
    return result;
}
} // namespace SimpleFluid::Reacting::qbmm_linear_detail
