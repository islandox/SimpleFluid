#include "solvers/details/LowMachEqmomTransport.hh"

#include "FVM/ALEControlVolumeState.hh"
#include "FVM/details/OperatorDetails.hh"
#include "equations/CollectiveValidation.hh"
#include "geometry/GeometryExecutionGuard.hh"
#include "solvers/details/LowMachLinearPacketMarker.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace SimpleFluid::Reacting::eqmom_transport_detail
{
namespace linear_detail
{
using Block = std::vector<double>;
using Sum = SimpleFluid::detail::CompensatedSum<double>;
using Vec3 = Mesh::Vec3;

constexpr double roundoff = 4096 * std::numeric_limits<double>::epsilon();
constexpr size_t dimensions = 3;
constexpr size_t extras = 2 + 2 * dimensions;

struct SIMPLEFLUID_SOLVERS_LOCAL Neighbor
{
    LO cell;
    double volume;
    Vec3 displacement;
    Block center_weights;
};

struct SIMPLEFLUID_SOLVERS_LOCAL Outgoing
{
    LO face;
    double rate;
    size_t side;
    std::optional<EqmomEscapePolicy> outlet; ///< An absorbing exterior face takes the centered trace.
    Block face_weights;

    [[nodiscard]] bool center_trace() const noexcept { return outlet.has_value(); }
};

struct SIMPLEFLUID_SOLVERS_LOCAL Stencil
{
    double volume;
    double rate;
    std::vector<Neighbor> neighbors;
    std::vector<Outgoing> outgoing;
};

struct SIMPLEFLUID_SOLVERS_LOCAL StageTransport
{
    std::vector<double> family_rates;
    std::vector<Stencil> stencils;
};

struct SIMPLEFLUID_SOLVERS_LOCAL Packet
{
    Block values;
    bool returned = false;
    double passive_volume = 0.; ///< Carried work scalar used to certify the MC reconstruction.
};

struct SIMPLEFLUID_SOLVERS_LOCAL Diagnostics
{
    unsigned long long limited = 0;
    unsigned long long retained_limited = 0;
    unsigned long long returned = 0;
};

using StageGeometry = EqmomStageGeometry;

// Rows belong to the represented compact stock. Reuse them only at the
// rounding mode used for the callback-free unpack and inversion.
struct SIMPLEFLUID_SOLVERS_LOCAL LinearStockRows
{
    EqmomBudgetSnapshot stocks;
    int rounding = -1;

    [[nodiscard]] bool usable_at(int mode) const noexcept { return mode >= 0 && mode == rounding; }

    void capture(const EqmomTransportFieldState& fields, std::span<const double> work_origin = {})
    {
        stocks.capture(fields, work_origin);
        rounding = std::fegetround();
    }

    void refresh(const EqmomTransportFieldState& fields, std::span<const double> work_origin = {})
    {
        if (!usable_at(std::fegetround()))
            capture(fields, work_origin);
    }
};

SIMPLEFLUID_SOLVERS_LOCAL void require_linear(bool condition, const char* message)
{
    if (!condition)
        throw std::invalid_argument(message);
}

SIMPLEFLUID_SOLVERS_LOCAL void import_family_rates(const Mesh& mesh, const Face& carrier, const StageGeometry& geometry,
    const EqmomPlanarContext* planar, const MultiVector& overlap_drift, MultiVector& owned_rates,
    MultiVector& overlap_rates, const Import& face_import)
{
    collective_detail::collective_local_validation(mesh, "EQMOM linear canonical family rates",
        [&]
        {
            const auto execution = acquire_mesh_execution(mesh);
            const auto drift = overlap_drift.getLocalViewHost(Tpetra::Access::ReadOnly);
            const auto rates = owned_rates.getLocalViewHost(Tpetra::Access::OverwriteAll);
            const auto velocity = [&](LO cell) { return Vector{drift(cell, 0), drift(cell, 1), drift(cell, 2)}; };
            for (const auto face : carrier.owned_face_ids())
            {
                const auto row = carrier.owned_row(face);
                const auto owner = mesh.owner_cell(face);
                const auto area = geometry.area(face);
                if (mesh.is_geometry_exterior_face(face))
                {
                    const double normal = geometry.moving() ? eqmom_normal_drift(area, velocity(owner)) : 0.;
                    const bool escape = geometry.escape(face);
                    require_linear(escape || normal == 0., "EQMOM linear walls require zero normal family drift.");
                    rates(row, 0) = escape ? std::max(0., normal) : 0.;
                    continue;
                }
                const auto neighbor = mesh.neighbor_cell(face);
                rates(row, 0) = eqmom_family_face_rate(carrier, face, planar, area, velocity(owner), velocity(neighbor),
                    geometry.face_distance(face, owner), geometry.face_distance(face, neighbor));
            }
        });
    overlap_rates.doImport(owned_rates, face_import, Tpetra::REPLACE);
}

SIMPLEFLUID_SOLVERS_LOCAL double norm(const Vec3& v)
{
    return std::hypot(v.x, v.y, v.z);
}

SIMPLEFLUID_SOLVERS_LOCAL Block fit_weights(const Stencil& stencil, std::span<const Vec3> basis, const Vec3& offset)
{
    const double length = norm(offset);
    require_linear(std::isfinite(length), "Invalid EQMOM linear face offset.");
    Block weights;
    weights.reserve(basis.size());
    for (size_t i = 0; i < basis.size(); ++i)
    {
        const double weight = basis[i].dot(offset / norm(stencil.neighbors[i].displacement));
        require_linear(std::isfinite(weight), "EQMOM linear fit weight is unrepresentable.");
        weights.push_back(weight);
    }
    for (size_t axis = 0; axis < dimensions; ++axis)
    {
        Sum difference;
        difference += -offset.component(axis);
        for (size_t i = 0; i < weights.size(); ++i)
            difference += weights[i] * stencil.neighbors[i].displacement.component(axis);
        require_linear(std::abs(difference.value()) <= roundoff * length,
            "EQMOM linear one-ring does not resolve an outgoing face offset.");
    }
    return weights;
}

SIMPLEFLUID_SOLVERS_LOCAL std::vector<Stencil> build_stencils(
    const Mesh& mesh, std::span<const double> rates, const StageGeometry& geometry, bool mc)
{
    std::vector<Stencil> stencils(mesh.num_owned_cells());
    for (size_t c = 0; c < stencils.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        auto& stencil = stencils[c];
        stencil.volume = geometry.volume(cell);
        require_linear(std::isfinite(stencil.volume) && stencil.volume > 0., "Invalid EQMOM linear cell volume.");
        std::array<std::array<Sum, dimensions>, dimensions> normal_sums{};
        Sum rate;
        for (const auto face : mesh.faces(cell))
        {
            if (mesh.is_geometry_exterior_face(face))
            {
                if (geometry.escape(face) && rates[face] > 0.)
                {
                    require_linear(mesh.owner_cell(face) == cell, "EQMOM escape face has an invalid donor.");
                    rate += rates[face];
                    // Absorption debits the donor's centered trace without adding a reconstruction neighbor.
                    stencil.outgoing.push_back({face, rates[face], 0, geometry.escape_policy(), {}});
                }
                continue;
            }
            const auto neighbor = mesh.opposite_or_periodic_neighbor_cell(face, cell);
            require_linear(neighbor >= 0 && static_cast<size_t>(neighbor) < mesh.num_local_cells() && neighbor != cell,
                "EQMOM linear reconstruction requires a distinct one-ring neighbor.");
            const double volume = geometry.volume(neighbor);
            const auto displacement = geometry.displacement(face, cell);
            const double length = norm(displacement);
            require_linear(std::isfinite(volume) && volume > 0. && std::isfinite(length) && length > 0.,
                "Invalid EQMOM linear neighbor geometry.");
            const auto unit = displacement / length;
            for (size_t i = 0; i < dimensions; ++i)
                for (size_t j = 0; j < dimensions; ++j)
                    normal_sums[i][j] += unit.component(i) * unit.component(j);

            const size_t side = mesh.owner_cell(face) == cell ? 0 : 1;
            const double outward = (side == 0 ? 1. : -1.) * rates[face];
            require_linear(std::isfinite(outward), "Nonfinite EQMOM linear overlap family flux.");
            if (outward > 0.)
            {
                rate += outward;
                stencil.outgoing.push_back({face, outward, side, std::nullopt, {}});
            }
            stencil.neighbors.push_back({neighbor, volume, displacement, {}});
        }
        stencil.rate = rate.value();
        require_linear(std::isfinite(stencil.rate), "EQMOM linear outgoing family rate is unrepresentable.");
        if (std::ranges::all_of(stencil.outgoing, &Outgoing::center_trace))
            continue;

        std::array<std::array<double, dimensions>, dimensions> normal{};
        for (size_t i = 0; i < dimensions; ++i)
            for (size_t j = 0; j < dimensions; ++j)
                normal[i][j] = normal_sums[i][j].value();
        std::vector<Vec3> basis;
        basis.reserve(stencil.neighbors.size());
        for (const auto& neighbor : stencil.neighbors)
        {
            auto matrix = normal;
            auto direction = neighbor.displacement / norm(neighbor.displacement);
            basis.push_back(FVM::detail::solve_3x3(matrix, direction));
        }
        for (auto& outgoing : stencil.outgoing)
            if (!outgoing.center_trace())
                outgoing.face_weights = fit_weights(stencil, basis, geometry.face_offset(outgoing.face, cell));
        if (mc)
            for (auto& neighbor : stencil.neighbors)
                neighbor.center_weights = fit_weights(stencil, basis, neighbor.displacement);
    }
    return stencils;
}

/** Check each stage using its own geometry and keep all outgoing-face terms at the CFL cap. */
SIMPLEFLUID_SOLVERS_LOCAL std::array<double, 2> stage_cfl(std::span<const Stencil> stencils, double h, double cap)
{
    using detail::binary64::append_scaled_product;
    std::array<double, 2> result{};
    for (const auto& stencil : stencils)
    {
        if (stencil.outgoing.empty())
            continue;
        const double volume = stencil.volume;
        Sum fractions;
        for (const auto& face : stencil.outgoing)
            fractions += h * (face.rate / volume);
        const double used = fractions.value();
        if (!std::isfinite(used) || used > cap)
        {
            result[1] = 1.;
            continue;
        }
        result[0] = std::max(result[0], used);

        // Normalize both sides with one binary scale before forming products.
        // Raw cap*volume can round to zero or lose its residual at tiny volumes.
        const int shift = -std::ilogb(cap) - std::ilogb(volume);
        Sum balance;
        append_scaled_product(balance, -cap, volume, shift);
        for (const auto& face : stencil.outgoing)
            append_scaled_product(balance, h, face.rate, shift);
        if (balance.value() > 0.)
            result[1] = 1.;
    }
    return result;
}

SIMPLEFLUID_SOLVERS_LOCAL double linear_mass(const EqmomTransportFieldState& fields, std::span<const double> stock)
{
    Sum sum;
    const auto species = fields.schema->catalog().species();
    for (size_t s = 0; s < species.size(); ++s)
        sum += stock[s] * species[s].molarMass;
    const double mass = sum.value();
    require_linear(std::isfinite(mass) && mass >= 0., "EQMOM linear material mass is unrepresentable.");
    return mass;
}

struct SIMPLEFLUID_SOLVERS_LOCAL Bounds
{
    Block minimum;
    Block maximum;
    double minimum_energy = std::numeric_limits<double>::infinity();
    double maximum_energy = -std::numeric_limits<double>::infinity();

    void include(const EqmomTransportFieldState& fields, const Block& stock, size_t energy)
    {
        for (size_t q = 0; q < stock.size(); ++q)
        {
            minimum[q] = std::min(minimum[q], stock[q]);
            maximum[q] = std::max(maximum[q], stock[q]);
        }
        const double mass = linear_mass(fields, stock);
        if (mass > 0.)
        {
            const double specific = stock[energy] / mass;
            require_linear(std::isfinite(specific), "EQMOM linear specific internal energy is unrepresentable.");
            minimum_energy = std::min(minimum_energy, specific);
            maximum_energy = std::max(maximum_energy, specific);
        }
    }

    static bool contains(double value, double low, double high)
    {
        const double tolerance = roundoff * std::max(std::abs(low), std::abs(high));
        return std::isfinite(value) && value >= low - tolerance && value <= high + tolerance;
    }

    void check(const EqmomTransportFieldState& fields, const Block& stock, size_t energy, double volume_fraction,
        bool mc) const
    {
        const double mass = linear_mass(fields, stock);
        if (mass > 0.)
            require_linear(contains(stock[energy] / mass, minimum_energy, maximum_energy),
                "EQMOM linear donor specific internal energy exceeds the one-ring bounds.");
        if (mc)
            for (size_t q = 0; q < stock.size(); ++q)
                if (q != energy)
                    require_linear(contains(stock[q] / volume_fraction, minimum[q], maximum[q]),
                        "EQMOM linear donor channel exceeds the MC density bounds.");
    }
};

SIMPLEFLUID_SOLVERS_LOCAL double project(std::span<const Block> jumps, std::span<const double> weights, size_t q)
{
    Sum sum;
    for (size_t k = 0; k < weights.size(); ++k)
        sum += weights[k] * jumps[k][q];
    return sum.value();
}

SIMPLEFLUID_SOLVERS_LOCAL double mc_ratio(double jump, double projection)
{
    if (projection == 0.)
        return 1.;
    if (jump == 0. || std::signbit(jump) != std::signbit(projection))
        return 0.;
    return std::min(1., 2. * std::abs(jump / projection));
}

SIMPLEFLUID_SOLVERS_LOCAL bool underresolved(double stock, double fraction, double amount)
{
    if (stock == 0. || fraction == 0.)
        return false;
    if (amount == 0.)
        return true;
    const double half = .5 * amount;
    if (half == 0.)
        return true;
    if (std::fpclassify(half) != FP_SUBNORMAL)
        return false;

    // Lift subnormal operands before examining residuals at a fraction of one subnormal ULP.
    constexpr int shift = std::numeric_limits<double>::digits;
    const double scaled_amount = std::scalbn(amount, shift);
    const double scaled_half = std::scalbn(half, shift);
    return std::abs(std::fma(std::scalbn(stock, shift), fraction, -scaled_amount)) / std::abs(scaled_amount) >
               roundoff ||
           std::abs(std::fma(.5, scaled_amount, -scaled_half)) / std::abs(scaled_half) > roundoff;
}

SIMPLEFLUID_SOLVERS_LOCAL double swept_fraction(const Stencil& stencil, const Outgoing& face, double h)
{
    const double fraction = h * (face.rate / stencil.volume);
    require_linear(std::isfinite(fraction) && fraction >= 0., "Invalid EQMOM linear swept fraction.");
    return fraction;
}

SIMPLEFLUID_SOLVERS_LOCAL double neighbor_ratio(const Stencil& stencil, const Neighbor& neighbor)
{
    const double ratio = stencil.volume / neighbor.volume;
    require_linear(std::isfinite(ratio) && ratio > 0., "Invalid EQMOM linear neighbor volume ratio.");
    return ratio;
}

SIMPLEFLUID_SOLVERS_LOCAL Packet make_packet(const EqmomTransportFieldState& fields,
    const EqmomFamilyCellState& reference, const EqmomExpandedLayout& layout, const Stencil& stencil,
    const Outgoing& face, const Block& trace, double h, bool mc, bool with_drift)
{
    Packet packet{Block(layout.total_channels + extras)};
    const double fraction = swept_fraction(stencil, face, h);
    const bool intact = face.outlet == EqmomEscapePolicy::IntactBubbles;
    // Supplied drift samples the same fraction of every bubble. After mixing, the gas volume
    // at the stage temperature and carrier pressure can differ from the carried work origin.
    double volume = trace.back();
    const auto certified = commit_eqmom_cell(fields, reference, std::span(trace).first(layout.total_channels),
        trace.back(), nullptr, {}, intact ? &volume : nullptr);
    const double mass = certify_eqmom_channels(*fields.schema, layout, trace).moment_kg;
    const auto drift = with_drift ? *certified.drift_velocity : Vector{};

    bool return_packet = fraction == 0. && std::ranges::any_of(trace, [](double amount) { return amount != 0.; });
    const auto store = [&](size_t q, double stock, double weight)
    {
        const double amount = stock * weight;
        require_linear(std::isfinite(amount), "Unrepresentable EQMOM linear packet channel.");
        packet.values[q] = amount;
        return_packet |= underresolved(stock, weight, amount);
    };
    for (size_t q = 0; q < layout.total_channels; ++q)
        store(q, trace[q], fraction);
    store(layout.total_channels, volume, fraction);
    packet.passive_volume = intact ? trace.back() * fraction : packet.values[layout.total_channels];
    store(trace.size(), mass, fraction);
    const double moved_mass = packet.values[trace.size()];
    for (size_t axis = 0; axis < dimensions && moved_mass > 0.; ++axis)
    {
        const double drift_speed = drift.component(axis);
        const double carrier_speed = certified.velocity.component(axis);
        const double speed = carrier_speed + drift_speed;
        if (std::isfinite(speed))
            store(trace.size() + 1 + axis, speed, moved_mass);
        else
            store(trace.size() + 1 + axis, std::midpoint(carrier_speed, drift_speed), 2. * moved_mass);
        store(trace.size() + 1 + dimensions + axis, drift_speed, moved_mass);
    }
    require_linear(!return_packet || mc, "EQMOM linear packet loses relative precision.");
    if (!return_packet)
        (void) certify_eqmom_channels(*fields.schema, layout, packet.values, moved_mass);
    if (return_packet)
    {
        // The unscaled trace has passed shape and kg admission above. A
        // return here is solely a representability decision for its sweep.
        packet.returned = true;
        std::ranges::fill(packet.values, 0.);
        (void) certify_eqmom_channels(*fields.schema, layout, packet.values, 0.);
    }
    return packet;
}

template<class Operation> SIMPLEFLUID_SOLVERS_LOCAL bool certify_linear(double factor, Operation&& operation)
{
    if (factor == 0.)
    {
        operation();
        return true;
    }
    try
    {
        operation();
        return true;
    }
    catch (const std::invalid_argument&)
    {
        return false;
    }
    catch (const std::domain_error&)
    {
        return false;
    }
}

template<class Stocks>
SIMPLEFLUID_SOLVERS_LOCAL std::vector<Packet> limit_donor(const EqmomTransportFieldState& fields,
    const EqmomExpandedLayout& layout, const Stencil& stencil, LO cell, const Stocks& stocks, double h, bool mc,
    bool with_drift, Diagnostics& diagnostics)
{
    const size_t width = layout.total_channels + 1;
    const auto& reference = fields.cells[cell];
    Block center(width);
    for (size_t q = 0; q < width; ++q)
        center[q] = stocks(cell, q);
    Bounds bounds{center, center};
    bounds.include(fields, center, layout.internal_energy);
    std::vector<Block> jumps(stencil.neighbors.size(), Block(width));
    for (size_t n = 0; n < stencil.neighbors.size(); ++n)
    {
        Block adjacent(width);
        const auto& neighbor = stencil.neighbors[n];
        const double ratio = neighbor_ratio(stencil, neighbor);
        for (size_t q = 0; q < width; ++q)
        {
            adjacent[q] = ratio * stocks(neighbor.cell, q);
            jumps[n][q] = std::fma(ratio, stocks(neighbor.cell, q), -center[q]);
            require_linear(std::isfinite(adjacent[q]) && std::isfinite(jumps[n][q]),
                "EQMOM linear stock difference is unrepresentable.");
        }
        bounds.include(fields, adjacent, layout.internal_energy);
    }

    std::vector<Block> slopes(stencil.outgoing.size(), Block(width));
    double factor = reference.number > 0. ? 1. : 0.;
    if (mc)
        for (size_t n = 0; n < stencil.neighbors.size() && factor > 0.; ++n)
            for (size_t q = 0; q < width; ++q)
            {
                if (q == layout.internal_energy)
                    continue; // Certify signed energy by its specific-energy envelope.
                const double projection = project(jumps, stencil.neighbors[n].center_weights, q);
                require_linear(std::isfinite(projection), "EQMOM MC projected stock difference is unrepresentable.");
                const double scale = std::max(std::abs(bounds.minimum[q]), std::abs(bounds.maximum[q]));
                if (std::abs(projection) > roundoff * scale)
                    factor = std::min(factor, mc_ratio(jumps[n][q], projection));
            }
    for (size_t f = 0; f < slopes.size() && factor > 0.; ++f)
    {
        const auto& face = stencil.outgoing[f];
        for (size_t q = 0; q < width; ++q)
        {
            const double slope = project(jumps, face.face_weights, q);
            require_linear(std::isfinite(slope), "EQMOM linear projected stock difference is unrepresentable.");
            slopes[f][q] = slope;
            if (!mc || q == layout.internal_energy)
                continue;
            const double scale = std::max(std::abs(bounds.minimum[q]), std::abs(bounds.maximum[q]));
            if (std::abs(slope) > roundoff * scale)
            {
                const double allowance = slope > 0. ? bounds.maximum[q] - center[q] : center[q] - bounds.minimum[q];
                factor = std::min(factor, allowance / std::abs(slope));
            }
        }
    }

    std::vector<Packet> packets(stencil.outgoing.size());
    std::vector<Sum> retained(width);
    bool retained_limited = false;
    for (int attempt = 0;; ++attempt)
    {
        const bool traces_valid = certify_linear(factor,
            [&]
            {
                for (size_t f = 0; f < packets.size(); ++f)
                {
                    Block trace(width);
                    for (size_t q = 0; q < width; ++q)
                        trace[q] = std::fma(factor, slopes[f][q], center[q]);
                    bounds.check(fields, trace, layout.internal_energy, 1., mc);
                    packets[f] =
                        make_packet(fields, reference, layout, stencil, stencil.outgoing[f], trace, h, mc, with_drift);
                }
            });
        if (traces_valid)
        {
            const bool remainder_valid = certify_linear(factor,
                [&]
                {
                    Sum retained_fraction, retained_mass, passive_volume;
                    bool intact_debit = false;
                    retained_fraction += 1.;
                    passive_volume += center.back();
                    retained_mass += certify_eqmom_channels(*fields.schema, layout, center).moment_kg;
                    for (size_t q = 0; q < width; ++q)
                    {
                        retained[q] = {};
                        retained[q] += center[q];
                    }
                    for (size_t f = 0; f < packets.size(); ++f)
                    {
                        if (packets[f].returned)
                            continue;
                        retained_fraction += -h * (stencil.outgoing[f].rate / stencil.volume);
                        retained_mass += -packets[f].values[width];
                        passive_volume += -packets[f].passive_volume;
                        intact_debit |= stencil.outgoing[f].outlet == EqmomEscapePolicy::IntactBubbles;
                        for (size_t q = 0; q < width; ++q)
                            retained[q] += -packets[f].values[q];
                    }
                    require_linear(retained_fraction.value() > 0., "EQMOM linear donor has no retained bulk volume.");
                    Block remainder(width);
                    for (size_t q = 0; q < width; ++q)
                        remainder[q] = retained[q].value();
                    // Nearly cancelling the stock C with the actual sent packets D
                    // can switch moment inversion branches between pressure iterates.
                    // For R = C - D use the compact count conditioning budget
                    // 4 (C + D) / R <= 256, or R / C >= 2/65. No absolute floor.
                    if (!mc && factor > 0.)
                        for (size_t q = layout.species_count; q < layout.internal_energy; ++q)
                            if (center[q] > 0.)
                                require_linear(remainder[q] > 0. && remainder[q] / center[q] >= 2. / 65.,
                                    "EQMOM linear retained moment is ill-conditioned after outgoing transport.");
                    // Bound the passive reconstruction separately from the physical outlet debit.
                    // Incoming packets cannot finance an outgoing donor at this Euler stage.
                    const double work = remainder.back();
                    if (intact_debit)
                    {
                        require_linear(work >= 0., "Intact EQMOM outlet overdraws the donor work volume.");
                        remainder.back() = passive_volume.value();
                    }
                    bounds.check(fields, remainder, layout.internal_energy, retained_fraction.value(), mc);
                    (void) certify_eqmom_channels(*fields.schema, layout, remainder, retained_mass.value());
                    static_cast<void>(
                        commit_eqmom_cell(fields, reference, std::span(remainder).first(layout.total_channels), work));
                });
            if (remainder_valid)
                break;
            retained_limited = true;
        }
        factor = attempt < std::numeric_limits<double>::digits ? factor * .5 : 0.;
    }
    diagnostics.limited += reference.number > 0. && factor < 1.;
    diagnostics.retained_limited += retained_limited;
    return packets;
}

template<class Stocks>
SIMPLEFLUID_SOLVERS_LOCAL bool empty_donor_stencil(
    size_t stocks_width, const Stencil& stencil, size_t cell, const Stocks& stocks)
{
    const auto empty_row = [&](size_t row)
    {
        for (size_t q = 0; q < stocks_width; ++q)
            if (stocks(row, q) != 0.)
                return false;
        return true;
    };
    return empty_row(cell) &&
           std::ranges::all_of(stencil.neighbors, [&](const Neighbor& neighbor) { return empty_row(neighbor.cell); });
}

SIMPLEFLUID_SOLVERS_LOCAL std::vector<Block> linear_stage(const Mesh& mesh, const Face& carrier,
    const EqmomTransportFieldState& stage, LinearStockRows& stage_rows, std::span<const double> work_origin,
    EqmomTransportFieldState& endpoint, LinearStockRows& endpoint_rows, const EqmomExpandedLayout& layout,
    std::span<const Stencil> stencils, std::span<const double> rates, std::span<const unsigned char> escape_faces,
    double h, bool mc, bool with_drift, const Import& cell_import, const Import& face_import, MultiVector& owned_stocks,
    MultiVector& overlap_stocks, MultiVector& owned_packets, MultiVector& overlap_packets,
    std::vector<std::vector<Sum>>& integrated, Diagnostics& diagnostics, const StageGeometry& geometry,
    std::span<std::array<Sum, 2>> pressure, const EqmomBetaReductionPolicy* beta_reduction, std::span<Sum> reduction)
{
    const size_t stock_width = layout.total_channels + 1;
    const size_t packet_width = layout.total_channels + extras;
    const size_t slot_width = packet_width + 1;
    std::vector<Block> escaped;
    collective_detail::collective_local_validation(mesh, "EQMOM linear owned stage stocks",
        [&]
        {
            stage_rows.refresh(stage, work_origin);
            auto stocks = owned_stocks.getLocalViewHost(Tpetra::Access::OverwriteAll);
            for (size_t c = 0; c < stage.cells.size(); ++c)
            {
                const auto stock = stage_rows.stocks.cell(c);
                for (size_t q = 0; q < stock_width; ++q)
                    stocks(c, q) = stock[q];
            }
        });
    overlap_stocks.doImport(owned_stocks, cell_import, Tpetra::REPLACE);
    collective_detail::collective_local_validation(mesh, "EQMOM linear phase donor certificates",
        [&]
        {
            owned_packets.putScalar(0.);
            overlap_packets.putScalar(0.);
            auto destination = overlap_packets.getLocalViewHost(Tpetra::Access::ReadWrite);
            const auto stocks = overlap_stocks.getLocalViewHost(Tpetra::Access::ReadOnly);
            bool certified_empty_stock = false;
            for (size_t c = 0; c < stencils.size(); ++c)
            {
                const auto& stencil = stencils[c];
                if (stencil.outgoing.empty())
                    continue;
                if (stage.cells[c].number == 0. && empty_donor_stencil(stock_width, stencil, c, stocks))
                {
                    // Imported stocks include the carried work volume. With a zero one-ring, all bounds,
                    // traces, and retained channels are zero once the geometric ratios are certified.
                    for (const auto& neighbor : stencil.neighbors)
                        (void) neighbor_ratio(stencil, neighbor);
                    Sum retained_fraction;
                    retained_fraction += 1.;
                    for (const auto& face : stencil.outgoing)
                    {
                        retained_fraction += -swept_fraction(stencil, face, h);
                        // A selected zero packet still has a unique canonical donor on the overlap row.
                        destination(face.face, face.side * slot_width + packet_width) =
                            packet_marker_value(LinearPacketMarker::Sent);
                    }
                    require_linear(retained_fraction.value() > 0., "EQMOM linear donor has no retained bulk volume.");
                    if (!certified_empty_stock)
                    {
                        // Stage stock expansion already validated each cell's native metadata.
                        // The zero packing and mass certificate depend only on the common schema.
                        (void) commit_eqmom_cell(stage, stage.cells[c], Block(layout.total_channels), 0.);
                        certified_empty_stock = true;
                    }
                    continue;
                }
                const auto packets =
                    limit_donor(stage, layout, stencil, static_cast<LO>(c), stocks, h, mc, with_drift, diagnostics);
                for (size_t f = 0; f < packets.size(); ++f)
                {
                    const auto& face = stencil.outgoing[f];
                    const size_t offset = face.side * slot_width;
                    const auto& packet = packets[f];
                    for (size_t q = 0; q < packet_width; ++q)
                        destination(face.face, offset + q) = packet.values[q];
                    destination(face.face, offset + packet_width) =
                        packet_marker_value(packet.returned ? LinearPacketMarker::Returned : LinearPacketMarker::Sent);
                }
            }
        });
    // Each canonical direction has a unique cell-owner writer, including a partition face's ghost row.
    owned_packets.doExport(overlap_packets, face_import, Tpetra::ADD);
    collective_detail::collective_local_validation(mesh, "EQMOM linear canonical face receipts",
        [&]
        {
            const auto packets = owned_packets.getLocalViewHost(Tpetra::Access::ReadOnly);
            for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
            {
                const auto row = carrier.owned_row(static_cast<LO>(f));
                const double rate = rates[f];
                for (size_t side = 0; side < 2; ++side)
                {
                    const size_t offset = side * slot_width;
                    const bool selected = side == 0 ? rate > 0. : rate < 0.;
                    const double marker = packets(row, offset + packet_width);
                    const bool returned = selected && mc && marker == packet_marker_value(LinearPacketMarker::Returned);
                    require_linear(returned || marker == packet_marker_value(selected ? LinearPacketMarker::Sent
                                                                                      : LinearPacketMarker::Empty),
                        "EQMOM linear face lacks a unique canonical donor certificate.");
                    diagnostics.returned += returned;
                    for (size_t q = 0; q < packet_width; ++q)
                        integrated[f][side * packet_width + q] += .5 * packets(row, offset + q);
                }
                if (!pressure.empty() && !mesh.is_geometry_exterior_face(static_cast<LO>(f)))
                {
                    const auto face = static_cast<LO>(f);
                    double theta;
                    if (rate != 0.)
                    {
                        const auto offset = rate > 0. ? 0 : slot_width;
                        theta = .5 * (packets(row, offset + layout.total_channels) / std::abs(rate));
                    }
                    else
                    {
                        const auto stocks = overlap_stocks.getLocalViewHost(Tpetra::Access::ReadOnly);
                        const LO left = mesh.owner_cell(face),
                                 right = mesh.opposite_or_periodic_neighbor_cell(face, left);
                        theta = .5 * h *
                                std::midpoint(stocks(left, stock_width - 1) / geometry.volume(left),
                                    stocks(right, stock_width - 1) / geometry.volume(right));
                    }
                    pressure[f][0] += theta;
                    pressure[f][1] += theta * (rate - carrier.owned_value(face));
                }
                if (!escape_faces.empty() && escape_faces[f] && rate > 0.)
                {
                    // The Euler budget uses the canonical debit before the SSP half weight.
                    auto& stock = escaped.emplace_back(stock_width);
                    for (size_t q = 0; q < stock_width; ++q)
                        stock[q] = packets(row, q);
                }
            }
        });
    overlap_packets.doImport(owned_packets, face_import, Tpetra::REPLACE);
    collective_detail::collective_local_validation(mesh, "EQMOM linear certified Euler endpoint",
        [&]
        {
            const auto stocks = owned_stocks.getLocalViewHost(Tpetra::Access::ReadOnly);
            const auto packets = overlap_packets.getLocalViewHost(Tpetra::Access::ReadOnly);
            Block next(stock_width);
            for (size_t c = 0; c < stage.cells.size(); ++c)
            {
                const auto cell = static_cast<LO>(c);
                for (size_t q = 0; q < stock_width; ++q)
                {
                    Sum amount;
                    amount += stocks(c, q);
                    for (const auto face : mesh.faces(cell))
                    {
                        const bool owner = mesh.owner_cell(face) == cell;
                        amount += packets(face, (owner ? slot_width : 0) + q);
                        amount += -packets(face, (owner ? 0 : slot_width) + q);
                    }
                    next[q] = amount.value();
                }
                endpoint.cells[c] = commit_eqmom_cell(stage, stage.cells[c],
                    std::span(next).first(layout.total_channels), next.back(), beta_reduction, reduction);
            }
            // Donor and endpoint recovery can call an EOS or surface tension
            // law. Certify both budget operands at the current rounding mode.
            stage_rows.refresh(stage, work_origin);
            endpoint_rows.capture(endpoint);
        });
    return escaped;
}

SIMPLEFLUID_SOLVERS_LOCAL void read_receipt(
    EqmomDirectionalPacket& packet, std::span<const Sum> values, size_t channels)
{
    packet.channels.resize(channels);
    for (size_t q = 0; q < channels; ++q)
        packet.channels[q] = values[q].value();
    packet.material_volume_m3 = values[channels].value();
    packet.mass_kg = values[channels + 1].value();
    for (size_t axis = 0; axis < dimensions; ++axis)
    {
        packet.momentum[axis] = values[channels + 2 + axis].value();
        packet.drift_momentum[axis] = values[channels + 2 + dimensions + axis].value();
    }
    for (const auto& sum : values)
        require_linear(std::isfinite(sum.value()), "EQMOM linear integrated receipt is unrepresentable.");
}
} // namespace linear_detail

EqmomTransportResult transport_eqmom_linear(const Mesh& mesh, const Face& carrier,
    const EqmomTransportFieldState& fields, double duration_s, const EqmomLinearOptions& options,
    const EqmomPlanarContext* planar)
{
    using namespace linear_detail;
    LinearStockRows initial_rows;
    initial_rows.rounding = std::fegetround();
    validate_eqmom_transport(
        mesh, carrier, fields, duration_s, planar, options.use_supplied_drift, &initial_rows.stocks);
    if (!initial_rows.usable_at(std::fegetround()))
        initial_rows.rounding = -1;
    const bool mc = options.limiter == EqmomLinearLimiter::TvdMc;
    collective_detail::collective_local_validation(mesh, "EQMOM linear transport options",
        [&]
        {
            require_linear(options.cfl > 0. && options.cfl <= .5 && options.max_substeps > 0,
                "Invalid EQMOM linear CFL or substep cap.");
            require_linear(
                mc || options.limiter == EqmomLinearLimiter::RealizabilityOnly, "Invalid EQMOM linear limiter.");
        });
    collective_detail::require_uniform_value(mesh, options.cfl, "EQMOM linear CFL cap");
    collective_detail::require_uniform_value(mesh, options.max_substeps, "EQMOM linear substep cap");
    collective_detail::require_uniform_value(mesh, static_cast<int>(options.limiter), "EQMOM linear limiter");
    collective_detail::require_uniform_value(
        mesh, static_cast<int>(options.use_supplied_drift), "EQMOM linear drift option");

    const auto owned_cell_map = mesh.owned_cell_map();
    const auto overlap_cell_map = mesh.overlap_cell_map();
    const auto owned_face_map = carrier.owned_map();
    const auto overlap_face_map = carrier.overlap_map();
    const auto& comm = *owned_cell_map->getComm();
    std::optional<EqmomExpandedLayout> checked_layout;
    EqmomTransportResult result;
    std::array<EqmomTransportFieldState, 2> euler_endpoints;
    std::array<LinearStockRows, 2> euler_rows;
    LinearStockRows midpoint_rows;
    Block midpoint;
    std::vector<double> carrier_rates;
    std::vector<std::vector<Sum>> integrated;
    std::vector<std::array<Sum, 2>> pressure;
    std::vector<Sum> stage_reduction;
    const auto accepted_volume = planar ? planar->accepted_material_volumes : std::span<const double>{};
    const auto escape_faces =
        planar ? planar->escape_faces.value_or(std::span<const unsigned char>{}) : std::span<const unsigned char>{};
    collective_detail::collective_local_validation(mesh, "EQMOM linear transport setup",
        [&]
        {
            checked_layout.emplace(*fields.schema);
            auto& layout = *checked_layout;
            integrated.assign(mesh.num_owned_faces(), std::vector<Sum>(2 * (layout.total_channels + extras)));
            if (fields.native_pressure_receipts)
                pressure.resize(mesh.num_owned_faces());
            if (options.beta_reduction)
            {
                stage_reduction.resize(layout.total_channels);
                result.local_reduction_changes.resize(layout.total_channels);
            }
            const EqmomTransportFieldState binding{fields.schema, fields.gas, {}, fields.surface_tension, fields.domain,
                fields.branch, fields.native_pressure_receipts};
            result.state = binding;
            result.state.cells.resize(fields.cells.size());
            for (auto& endpoint : euler_endpoints)
            {
                endpoint = binding;
                endpoint.cells.resize(fields.cells.size());
            }
            midpoint.resize(layout.total_channels);
            result.owned_faces.resize(mesh.num_owned_faces());
        });
    const auto& layout = *checked_layout;
    const size_t packet_width = layout.total_channels + extras;
    const Import cell_import(owned_cell_map, overlap_cell_map);
    const Import face_import(owned_face_map, overlap_face_map);
    std::optional<MultiVector> owned_stocks, overlap_stocks, owned_packets, overlap_packets;
    std::optional<MultiVector> owned_drift, overlap_drift, owned_rates, overlap_rates;
    collective_detail::collective_local_validation(mesh, "EQMOM linear owner/ghost buffers",
        [&]
        {
            owned_stocks.emplace(owned_cell_map, layout.total_channels + 1);
            overlap_stocks.emplace(overlap_cell_map, layout.total_channels + 1);
            owned_packets.emplace(owned_face_map, 2 * (packet_width + 1));
            overlap_packets.emplace(overlap_face_map, 2 * (packet_width + 1));
            if (!options.use_supplied_drift)
            {
                carrier_rates.resize(mesh.num_faces());
                const auto flux = carrier.local_read_view();
                for (size_t f = 0; f < carrier_rates.size(); ++f)
                    carrier_rates[f] = flux(f, 0);
                return;
            }

            owned_drift.emplace(owned_cell_map, dimensions);
            overlap_drift.emplace(overlap_cell_map, dimensions);
            owned_rates.emplace(owned_face_map, 1);
            overlap_rates.emplace(overlap_face_map, 1);
            const auto drift = owned_drift->getLocalViewHost(Tpetra::Access::OverwriteAll);
            for (size_t c = 0; c < fields.cells.size(); ++c)
            {
                const auto& cell = fields.cells[c];
                require_linear(
                    cell.drift_velocity.has_value(), "EQMOM supplied family drift is missing on an owned cell.");
                for (size_t axis = 0; axis < dimensions; ++axis)
                    drift(c, axis) = cell.drift_velocity->component(axis);
            }
        });
    if (options.use_supplied_drift)
        overlap_drift->doImport(*owned_drift, cell_import, Tpetra::REPLACE);

    const auto rates_of = [&](const StageTransport& stage) -> const std::vector<double>&
    { return options.use_supplied_drift ? stage.family_rates : carrier_rates; };
    const auto build_stage = [&](double remaining)
    {
        StageTransport stage;
        const StageGeometry geometry(mesh, planar, duration_s, remaining);
        if (options.use_supplied_drift)
            import_family_rates(
                mesh, carrier, geometry, planar, *overlap_drift, *owned_rates, *overlap_rates, face_import);
        collective_detail::collective_local_validation(mesh, "EQMOM linear stage geometry",
            [&]
            {
                const auto execution = acquire_mesh_execution(mesh);
                if (options.use_supplied_drift)
                {
                    stage.family_rates.resize(mesh.num_faces());
                    const auto rates = overlap_rates->getLocalViewHost(Tpetra::Access::ReadOnly);
                    for (size_t f = 0; f < stage.family_rates.size(); ++f)
                        stage.family_rates[f] = rates(f, 0);
                }
                stage.stencils = build_stencils(mesh, rates_of(stage), geometry, mc);
            });
        return stage;
    };
    const auto stage_maximum_rate = [&](const StageTransport& stage)
    {
        double local = 0., maximum = 0.;
        collective_detail::collective_local_validation(mesh, "EQMOM linear scaled stage rates",
            [&]
            {
                for (const auto& stencil : stage.stencils)
                {
                    const double scaled_rate = stencil.rate / stencil.volume;
                    require_linear(std::isfinite(scaled_rate) && (!(stencil.rate > 0.) || scaled_rate > 0.),
                        "EQMOM linear scaled outgoing family rate is unrepresentable.");
                    local = std::max(local, scaled_rate);
                }
            });
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &local, &maximum);
        return maximum;
    };
    auto stage = build_stage(duration_s);
    double maximum_rate = stage_maximum_rate(stage);
    Diagnostics diagnostics;
    // The first predecessor uses the accepted EOS work origin on a moving
    // mesh. Later substeps use the work carried by the committed midpoint.
    const auto* start = &fields;
    auto* start_rows = &initial_rows;
    auto start_work_origin = accepted_volume;
    for (double remaining = duration_s; remaining > 0.;)
    {
        require_linear(result.substep_durations_s.size() < options.max_substeps,
            "EQMOM linear transport exhausted its substep cap.");
        const double limit = maximum_rate > 0. ? options.cfl / maximum_rate : remaining;
        double h = select_eqmom_substep(remaining, std::min(remaining, limit));
        double cfl = 0.;
        StageTransport end;
        for (;;)
        {
            if (planar)
                end = build_stage(remaining - h);
            auto local = stage_cfl(stage.stencils, h, options.cfl);
            if (planar)
            {
                const auto second = stage_cfl(end.stencils, h, options.cfl);
                local = {std::max(local[0], second[0]), std::max(local[1], second[1])};
            }
            std::array<double, 2> global{};
            Teuchos::reduceAll(
                comm, Teuchos::REDUCE_MAX, checked_eqmom_count(local.size()), local.data(), global.data());
            if (!(global[1] > 0.))
            {
                cfl = global[0];
                break;
            }
            h = select_eqmom_substep(remaining, h * .5);
        }

        collective_detail::collective_local_validation(
            mesh, "EQMOM linear SSPRK2 initial stock", [&] { result.substep_durations_s.push_back(h); });
        const auto* predecessor = start;
        auto* predecessor_rows = start_rows;
        auto work_origin = start_work_origin;
        for (size_t rk = 0; rk < euler_endpoints.size(); ++rk)
        {
            // The first Euler update advances extensive amounts to the end of
            // this subinterval. Their concentrations use that stage volume.
            const auto& evaluation = planar && rk == 1 ? end : stage;
            const StageGeometry geometry(mesh, planar, duration_s, planar && rk == 1 ? remaining - h : remaining);
            auto& endpoint = euler_endpoints[rk];
            auto& endpoint_rows = euler_rows[rk];
            std::ranges::fill(stage_reduction, Sum{});
            const auto escaped = linear_stage(mesh, carrier, *predecessor, *predecessor_rows, work_origin, endpoint,
                endpoint_rows, layout, evaluation.stencils, rates_of(evaluation), escape_faces, h, mc,
                options.use_supplied_drift, cell_import, face_import, *owned_stocks, *overlap_stocks, *owned_packets,
                *overlap_packets, integrated, diagnostics, geometry, pressure, options.beta_reduction, stage_reduction);
            check_eqmom_budget(mesh, predecessor_rows->stocks, endpoint_rows.stocks, escaped, stage_reduction);
            predecessor = &endpoint;
            predecessor_rows = &endpoint_rows;
            work_origin = {};
            for (size_t k = 0; k < stage_reduction.size(); ++k)
                for (const double part : stage_reduction[k].components())
                    result.local_reduction_changes[k] += .5 * part;
            ++result.euler_stages;
        }
        collective_detail::collective_local_validation(mesh, "EQMOM linear certified SSPRK2 endpoint",
            [&]
            {
                const auto& second = euler_endpoints.back();
                const auto& second_rows = euler_rows.back();
                for (size_t c = 0; c < start->cells.size(); ++c)
                {
                    // A previous midpoint commit can call a law and change the rounding mode.
                    // Expand this pair again if its cached rows were certified at a different mode.
                    const int rounding = std::fegetround();
                    const bool reuse = start_rows->usable_at(rounding) && second_rows.usable_at(rounding);
                    const auto fresh_start = reuse ? Block{} : expand_eqmom_cell(*start, start->cells[c]);
                    const auto fresh_second = reuse ? Block{} : expand_eqmom_cell(second, second.cells[c]);
                    const auto original = reuse ? start_rows->stocks.cell(c) : std::span<const double>(fresh_start);
                    const auto twice = reuse ? second_rows.stocks.cell(c) : std::span<const double>(fresh_second);
                    for (size_t q = 0; q < midpoint.size(); ++q)
                        midpoint[q] = std::midpoint(original[q], twice[q]);
                    const auto& last = second.cells[c];
                    const double start_volume =
                        start_work_origin.empty() ? start->cells[c].advected_material_volume_m3 : start_work_origin[c];
                    const double volume = std::midpoint(start_volume, last.advected_material_volume_m3);
                    result.state.cells[c] = commit_eqmom_cell(
                        result.state, last, midpoint, volume, options.beta_reduction, result.local_reduction_changes);
                }
            });
        start = &result.state;
        start_rows = &midpoint_rows;
        start_work_origin = {};
        midpoint_rows.rounding = -1;
        result.maximum_cfl = std::max(result.maximum_cfl, cfl);
        remaining -= h;
        if (planar && remaining > 0.)
        {
            stage = std::move(end);
            maximum_rate = stage_maximum_rate(stage);
        }
    }
    // The integrated receipts need only the accepted origin and the last midpoint.
    euler_endpoints = {};
    euler_rows = {};
    std::vector<Block> escaped;
    collective_detail::collective_local_validation(mesh, "EQMOM linear integrated receipts",
        [&]
        {
            for (size_t f = 0; f < integrated.size(); ++f)
            {
                auto& receipt = result.owned_faces[f];
                const auto values = std::span(integrated[f]);
                read_receipt(receipt.forward, values.first(packet_width), layout.total_channels);
                read_receipt(receipt.backward, values.last(packet_width), layout.total_channels);
                if (!pressure.empty())
                {
                    receipt.integrated_theta = pressure[f][0].value();
                    receipt.integrated_slip_volume_m3 = pressure[f][1].value();
                }
                (void) certify_eqmom_channels(
                    *fields.schema, layout, receipt.forward.channels, receipt.forward.mass_kg);
                (void) certify_eqmom_channels(
                    *fields.schema, layout, receipt.backward.channels, receipt.backward.mass_kg);
                if (!escape_faces.empty() && escape_faces[f])
                {
                    auto& stock = escaped.emplace_back(receipt.forward.channels);
                    stock.push_back(receipt.forward.material_volume_m3);
                }
            }
            initial_rows.refresh(fields, accepted_volume);
            midpoint_rows.refresh(result.state);
        });
    const std::array local_counts{diagnostics.limited, diagnostics.retained_limited, diagnostics.returned};
    std::array<unsigned long long, 3> global_counts{};
    Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 3, local_counts.data(), global_counts.data());
    result.limited_donors = global_counts[0];
    result.retained_limited_donors = global_counts[1];
    result.returned_packets = global_counts[2];
    check_eqmom_budget(mesh, initial_rows.stocks, midpoint_rows.stocks, escaped, result.local_reduction_changes);
    return result;
}
} // namespace SimpleFluid::Reacting::eqmom_transport_detail
