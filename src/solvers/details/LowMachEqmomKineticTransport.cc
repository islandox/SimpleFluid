#include "solvers/details/LowMachEqmomTransport.hh"

#include "FVM/ALEControlVolumeState.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"
#include "equations/CollectiveValidation.hh"
#include "geometry/GeometryExecutionGuard.hh"
#include "solvers/details/LowMachQbmmArithmetic.hh"
#include "utils/CompensatedSum.hh"
#include "utils/Require.hh"

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting::eqmom_transport_detail
{
namespace kinetic
{
using Sum = SimpleFluid::detail::CompensatedSum<double>;
constexpr size_t dimensions = 3;
constexpr size_t directions = 2;

enum SIMPLEFLUID_SOLVERS_LOCAL TraceColumn : size_t
{
    active,
    bulk_volume,
    velocity,
    first_sample = velocity + dimensions
};

enum SIMPLEFLUID_SOLVERS_LOCAL SampleColumn : size_t
{
    segment,
    weight,
    coordinate,
    bubble_mass,
    bubble_volume,
    bubble_energy,
    slip,
    sample_width = slip + dimensions
};

struct SIMPLEFLUID_SOLVERS_LOCAL LocalTrace
{
    double bulk_volume = 0.;
    std::vector<EqmomTransportSample> samples;
    std::vector<Vector> slips;
    std::vector<double> certified_rates;
};

// Keep pending compact endpoints alongside the stage reservation scratch.
// A late EOS callback can invalidate even the first cell's budget row.
struct SIMPLEFLUID_SOLVERS_LOCAL CellUpdate
{
    std::vector<double> remainders;
    std::optional<EqmomFamilyCellState> endpoint;
};

class SIMPLEFLUID_SOLVERS_LOCAL Exchange
{
    const Import& importer;
    MultiVector owned, overlap;

public:
    Exchange(const Import& plan, size_t columns)
        : importer(plan), owned(plan.getSourceMap(), columns), overlap(plan.getTargetMap(), columns)
    {
    }

    auto write() { return owned.getLocalViewHost(Tpetra::Access::OverwriteAll); }
    auto read() const { return overlap.getLocalViewHost(Tpetra::Access::ReadOnly); }
    void synchronize() { overlap.doImport(owned, importer, Tpetra::REPLACE); }
};

SIMPLEFLUID_SOLVERS_LOCAL void add_product(Sum& sum, double left, double right)
{
    const double product = left * right;
    require(std::isfinite(product) && (product != 0 || left == 0 || right == 0),
        "EQMOM kinetic packet product is not representable.");
    sum += product;
    sum += std::fma(left, right, -product);
}

SIMPLEFLUID_SOLVERS_LOCAL double multiply_divide(double left, double right, double divisor)
{
    if (left == 0 || right == 0)
        return 0;
    int a, b, c;
    const double l = std::frexp(left, &a), r = std::frexp(right, &b), d = std::frexp(divisor, &c);
    return std::ldexp((l * r) / d, a + b - c);
}

SIMPLEFLUID_SOLVERS_LOCAL double outgoing_fraction(double duration, double rate, double volume)
{
    const double fraction = multiply_divide(duration, rate, volume);
    require(
        std::isfinite(fraction) && (fraction > 0 || rate == 0), "EQMOM kinetic face fraction is not representable.");
    return fraction;
}

struct SIMPLEFLUID_SOLVERS_LOCAL Reservation
{
    Sum represented, physical, moved_count;

    void add(double duration, double rate, double volume, double weight = 0)
    {
        const double fraction = outgoing_fraction(duration, rate, volume);
        represented += fraction;
        physical += fraction;
        moved_count += weight * fraction;
        // Resolve the sign of the aggregate CFL when a represented fraction rounds to the cap.
        const double swept = duration * rate;
        const double rounded = fraction * volume;
        if (std::isnormal(swept) && std::isnormal(rounded))
        {
            const double error = std::fma(duration, rate, -rounded) - std::fma(fraction, volume, -rounded);
            physical += error / volume;
        }
    }

    [[nodiscard]] double remaining_count(double weight) const { return balance(weight, moved_count); }
    [[nodiscard]] double used() const { return std::max(represented.value(), physical.value()); }
    [[nodiscard]] bool exceeds(double cap) const { return balance(cap, represented) < 0 || balance(cap, physical) < 0; }

private:
    static double balance(double cap, const Sum& fractions)
    {
        Sum margin;
        margin += cap;
        const auto components = fractions.components();
        margin += -components[0];
        margin += -components[1];
        return margin.value();
    }
};

SIMPLEFLUID_SOLVERS_LOCAL size_t sample_offset(size_t i)
{
    return first_sample + i * sample_width;
}

template<class View>
SIMPLEFLUID_SOLVERS_LOCAL void stage_traces(
    const EqmomTransportFieldState& state, const std::vector<LocalTrace>& local, size_t capacity, const View& trace)
{
    for (size_t c = 0; c < local.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        const auto& donor = local[c];
        trace(cell, active) = static_cast<double>(donor.samples.size());
        trace(cell, bulk_volume) = donor.bulk_volume;
        for (size_t axis = 0; axis < dimensions; ++axis)
            trace(cell, velocity + axis) = state.cells[c].velocity.component(axis);
        for (size_t i = 0; i < capacity; ++i)
        {
            const auto base = sample_offset(i);
            if (i >= donor.samples.size())
            {
                for (size_t q = 0; q < sample_width; ++q)
                    trace(cell, base + q) = 0;
                continue;
            }
            const auto& sample = donor.samples[i];
            trace(cell, base + segment) = static_cast<double>(sample.point.segment_index);
            trace(cell, base + weight) = sample.point.weight;
            trace(cell, base + coordinate) = sample.point.local_coordinate;
            trace(cell, base + bubble_mass) = sample.point.physical_mass_kg;
            trace(cell, base + bubble_volume) = sample.volume_m3;
            trace(cell, base + bubble_energy) = sample.internal_energy_J;
            for (size_t axis = 0; axis < dimensions; ++axis)
                trace(cell, base + slip + axis) = donor.slips[i].component(axis);
        }
    }
}

double projected_sample(double phi, const Vector& area, const Vector& drift, double sweep, bool planar)
{
    if (planar)
        return qbmm_explicit_detail::projected_rate(phi, area, drift, nullptr, sweep);
    Sum projected;
    projected += phi;
    for (size_t axis = 0; axis < dimensions; ++axis)
        add_product(projected, drift.component(axis), area.component(axis));
    return projected.value();
}

template<class Trace, class Speeds>
SIMPLEFLUID_SOLVERS_LOCAL void stage_speeds(const Mesh& mesh, const Face& carrier, const EqmomPlanarContext* planar,
    const EqmomStageGeometry& geometry, const Trace& trace, const Speeds& speeds, size_t capacity)
{
    for (const auto face : carrier.owned_face_ids())
    {
        const bool wall = mesh.is_geometry_exterior_face(face);
        const size_t active_directions = wall ? size_t(geometry.escape(face)) : directions;
        const auto left = mesh.owner_cell(face);
        const auto right = wall ? LO{-1} : mesh.opposite_or_periodic_neighbor_cell(face, left);
        const auto area = geometry.area(face);
        // Project against the original operands so a small slip can resolve carrier and sweep cancellation.
        const double phi = planar ? planar->absolute_carrier->owned_value(face) : carrier.local_value(face);
        const double sweep = planar ? planar->ale.face_mesh_fluxes()[face] : 0.;
        for (size_t side = 0; side < directions; ++side)
        {
            const auto donor = side == 0 ? left : right;
            const auto count = side < active_directions ? static_cast<size_t>(trace(donor, active)) : 0;
            require(count <= capacity, "EQMOM kinetic donor mask exceeds the runtime halo width.");
            for (size_t i = 0; i < capacity; ++i)
            {
                double outward = 0;
                if (i < count)
                {
                    const auto base = sample_offset(i) + slip;
                    const Vector drift{trace(donor, base), trace(donor, base + 1), trace(donor, base + 2)};
                    const double normal = projected_sample(phi, area, drift, sweep, planar != nullptr);
                    require(std::isfinite(normal), "EQMOM kinetic projected sample speed is not finite.");
                    outward = std::max(0., side == 0 ? normal : -normal);
                }
                speeds(face, side * capacity + i) = outward;
            }
        }
    }
}

template<class Trace, class Speeds>
void integrate_pressure(const Mesh& mesh, const Face& carrier, const EqmomPlanarContext* planar,
    const EqmomStageGeometry& geometry, const Trace& trace, const Speeds& speeds, size_t capacity, double duration,
    std::span<std::array<Sum, 2>> pressure)
{
    for (const LO face : carrier.owned_face_ids())
    {
        if (mesh.is_geometry_exterior_face(face))
            continue;
        const auto left = mesh.owner_cell(face);
        const auto right = mesh.opposite_or_periodic_neighbor_cell(face, left);
        const auto area = geometry.area(face);
        const double phi = planar ? planar->absolute_carrier->owned_value(face) : carrier.owned_value(face);
        const double sweep = planar ? planar->ale.face_mesh_fluxes()[face] : 0.;
        auto& sums = pressure[carrier.owned_row(face)];
        for (size_t side = 0; side < directions; ++side)
        {
            const LO donor = side == 0 ? left : right;
            for (size_t i = 0; i < static_cast<size_t>(trace(donor, active)); ++i)
            {
                const auto base = sample_offset(i);
                const Vector drift{
                    trace(donor, base + slip), trace(donor, base + slip + 1), trace(donor, base + slip + 2)};
                const bool selected = speeds(face, side * capacity + i) > 0.;
                if (!selected && projected_sample(phi, area, drift, sweep, planar != nullptr) != 0.)
                    continue;
                const double dt = selected ? duration : .5 * duration;
                const double sample_weight = trace(donor, base + weight);
                const double theta =
                    multiply_divide(dt, sample_weight, trace(donor, bulk_volume)) * trace(donor, base + bubble_volume);
                sums[0] += theta;
                add_product(sums[1], theta, projected_sample(0., area, drift, 0., false));
            }
        }
    }
}

template<class Speeds>
SIMPLEFLUID_SOLVERS_LOCAL double local_step_limit(const Mesh& mesh, const EqmomStageGeometry& geometry,
    const EqmomKineticOptions& options, std::vector<LocalTrace>& local, const Speeds& speeds, size_t capacity)
{
    double limit = std::numeric_limits<double>::infinity();
    for (size_t c = 0; c < local.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        auto& donor = local[c];
        std::vector<Sum> sample_rates(donor.samples.size());
        Sum certified_rate;
        const auto faces = mesh.faces(cell);
        const bool certify = options.continuous_normal_speed_bound && !donor.samples.empty();
        donor.certified_rates.clear();
        if (certify)
            donor.certified_rates.reserve(faces.size());
        for (const auto face : faces)
        {
            const size_t side = mesh.owner_cell(face) == cell ? 0 : 1;
            double bound = 0;
            if (certify && (!mesh.is_geometry_exterior_face(face) || geometry.escape(face)))
            {
                auto area = geometry.area(face);
                if (side != 0)
                    for (size_t axis = 0; axis < dimensions; ++axis)
                        area.component(axis) = -area.component(axis);
                bound = options.continuous_normal_speed_bound(c, area);
                require(std::isfinite(bound) && bound >= 0,
                    "EQMOM kinetic continuous-support outward rate bound is invalid.");
            }
            for (size_t i = 0; i < sample_rates.size(); ++i)
            {
                const double outward = speeds(face, side * capacity + i);
                require(!certify || outward <= bound,
                    "EQMOM kinetic outward sample rate exceeds its continuous-support bound.");
                sample_rates[i] += outward;
            }
            if (certify)
            {
                certified_rate += bound;
                donor.certified_rates.push_back(bound);
            }
        }
        const auto limit_rate = [&](double rate)
        {
            require(std::isfinite(rate) && rate >= 0, "EQMOM kinetic all-face rate is not representable.");
            if (rate > 0)
                limit = std::min(limit, multiply_divide(options.cfl, donor.bulk_volume, rate));
        };
        for (const auto& rate : sample_rates)
            limit_rate(rate.value());
        limit_rate(certified_rate.value());
    }
    return limit;
}

template<class Speeds>
SIMPLEFLUID_SOLVERS_LOCAL double reserve_samples(const Mesh& mesh, const std::vector<LocalTrace>& local,
    const Speeds& speeds, size_t capacity, double duration, double cap, std::vector<CellUpdate>& updates,
    bool& exceeds_cap)
{
    double maximum = 0;
    for (size_t c = 0; c < local.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        const auto& donor = local[c];
        const auto volume = donor.bulk_volume;
        auto& remaining = updates[c].remainders;
        remaining.resize(donor.samples.size());
        std::vector<Reservation> reserve(remaining.size());
        Reservation certificate;
        size_t f = 0;
        for (const auto face : mesh.faces(cell))
        {
            const size_t side = mesh.owner_cell(face) == cell ? 0 : 1;
            for (size_t i = 0; i < remaining.size(); ++i)
                reserve[i].add(duration, speeds(face, side * capacity + i), volume, donor.samples[i].point.weight);
            if (!donor.certified_rates.empty())
                certificate.add(duration, donor.certified_rates[f], volume);
            ++f;
        }
        for (size_t i = 0; i < remaining.size(); ++i)
        {
            remaining[i] = reserve[i].remaining_count(donor.samples[i].point.weight);
            exceeds_cap |= remaining[i] < 0 || reserve[i].exceeds(cap);
            maximum = std::max(maximum, reserve[i].used());
        }
        exceeds_cap |= certificate.exceeds(cap);
        maximum = std::max(maximum, certificate.used());
    }
    return maximum;
}

struct SIMPLEFLUID_SOLVERS_LOCAL PacketLayout
{
    size_t volume, mass, momentum, drift_momentum, carrier_volume, columns;
    bool split_carrier_volume;

    PacketLayout(size_t channels, bool split)
        : volume(channels), mass(volume + 1), momentum(mass + 1), drift_momentum(momentum + dimensions),
          carrier_volume(drift_momentum + dimensions), columns(carrier_volume + static_cast<size_t>(split)),
          split_carrier_volume(split)
    {
    }
};

SIMPLEFLUID_SOLVERS_LOCAL void add_sample_channels(const EqmomPopulationSchema& schema,
    const EqmomExpandedLayout& layout, std::span<Sum> sums, double count, size_t r, double y, double mass,
    double internal_energy)
{
    require(count > 0 && std::isfinite(count), "EQMOM kinetic sample count is not representable.");
    const double scaled_mass = multiply_divide(count, mass, schema.mass_scale_kg());
    require(std::isfinite(scaled_mass) && scaled_mass > 0, "EQMOM kinetic sample mass is not representable.");
    const auto moles = schema.species_moles(scaled_mass);
    for (size_t s = 0; s < layout.species_count; ++s)
        sums[s] += moles[s];
    add_product(sums[layout.internal_energy], count, internal_energy);
    if (schema.segments()[r].cubic_beta1())
    {
        const eqmom_coordinate_detail::EqmomSegmentCoordinate coordinate{schema, r};
        const auto packet = coordinate.native_packet(y, count);
        require(std::isfinite(packet[2]) && (packet[2] > 0 || y == 0),
            "EQMOM kinetic packet curvature is not representable.");
        sums[layout.moment(r, 0)] += packet[0];
        add_product(sums[layout.moment(r, 1)], count, y);
        sums[layout.moment(r, 2)] += packet[2];
        return;
    }
    Sum moment;
    moment += count;
    for (size_t k = 0; k < schema.moment_width(r); ++k)
    {
        sums[layout.moment(r, k)].append(moment);
        if (k + 1 < schema.moment_width(r))
        {
            const auto components = moment.components();
            moment = {};
            add_product(moment, components[0], y);
            // A correction may naturally round to zero at the next moment order.
            moment += components[1] * y;
        }
    }
}

template<class Trace, class Speeds, class Packets>
SIMPLEFLUID_SOLVERS_LOCAL void stage_packets(const Mesh& mesh, const Face& carrier, const EqmomStageGeometry& geometry,
    const EqmomPopulationSchema& schema, const EqmomExpandedLayout& layout, const PacketLayout& packet_layout,
    const Trace& trace, const Speeds& speeds, const Packets& packets, size_t capacity, double duration,
    std::vector<Sum>& receipts, std::span<unsigned char> occupied_receipts, bool skip_zero_packets,
    std::vector<std::vector<double>>& escaped)
{
    std::vector<double> directional_channels(layout.total_channels);
    std::vector<Sum> sums(packet_layout.columns);
    for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        const bool wall = mesh.is_geometry_exterior_face(face);
        const bool escape = geometry.escape(face);
        const size_t active_directions = wall ? size_t(escape) : directions;
        const auto left = mesh.owner_cell(face);
        const auto right = wall ? LO{-1} : mesh.opposite_or_periodic_neighbor_cell(face, left);
        const double carrier_rate = packet_layout.split_carrier_volume && !wall ? carrier.owned_value(face) : 0.;
        for (size_t side = 0; side < directions; ++side)
        {
            const auto donor = side == 0 ? left : right;
            const auto count = side < active_directions ? static_cast<size_t>(trace(donor, active)) : 0;
            const size_t direction = f * directions + side;
            const size_t offset = side * packet_layout.columns;
            size_t i = 0;
            if (skip_zero_packets)
            {
                // Only a direction with no selected sample is a structural zero.
                while (i < count && speeds(face, side * capacity + i) == 0.)
                    ++i;
                if (i == count)
                {
                    for (size_t q = 0; q < packet_layout.columns; ++q)
                        packets(face, offset + q) = 0.;
                    continue;
                }
                occupied_receipts[direction] = 1;
            }
            std::ranges::fill(sums, Sum{});
            for (; i < count; ++i)
            {
                const double rate = speeds(face, side * capacity + i);
                if (rate == 0)
                    continue;
                const auto base = sample_offset(i);
                const auto r = static_cast<size_t>(trace(donor, base + segment));
                const double portion = outgoing_fraction(duration, rate, trace(donor, bulk_volume));
                const double moved = trace(donor, base + weight) * portion;
                const double mass = trace(donor, base + bubble_mass);
                add_sample_channels(schema, layout, sums, moved, r, trace(donor, base + coordinate), mass,
                    trace(donor, base + bubble_energy));
                const double bubble_volume_m3 = trace(donor, base + bubble_volume);
                add_product(sums[packet_layout.volume], moved, bubble_volume_m3);
                if (carrier_rate != 0.)
                {
                    const double oriented_rate = side == 0 ? carrier_rate : -carrier_rate;
                    const double portion_from_carrier =
                        multiply_divide(duration, oriented_rate, trace(donor, bulk_volume));
                    add_product(sums[packet_layout.carrier_volume], trace(donor, base + weight) * portion_from_carrier,
                        bubble_volume_m3);
                }
                add_product(sums[packet_layout.mass], moved, mass);
                const double moved_mass = moved * mass;
                for (size_t axis = 0; axis < dimensions; ++axis)
                {
                    const double drift = trace(donor, base + slip + axis);
                    add_product(sums[packet_layout.momentum + axis], moved_mass, trace(donor, velocity + axis));
                    add_product(sums[packet_layout.momentum + axis], moved_mass, drift);
                    add_product(sums[packet_layout.drift_momentum + axis], moved_mass, drift);
                }
            }
            for (size_t q = 0; q < directional_channels.size(); ++q)
                directional_channels[q] = sums[q].value();
            (void) certify_eqmom_channels(schema, layout, directional_channels, sums[packet_layout.mass].value());
            for (size_t q = 0; q < sums.size(); ++q)
            {
                const double amount = sums[q].value();
                require(std::isfinite(amount), "EQMOM kinetic directional packet is not representable.");
                packets(face, offset + q) = amount;
                receipts[direction * packet_layout.columns + q] += amount;
            }
        }
        if (escape)
        {
            // The canonical forward packet is both the donor debit and the open-budget credit.
            auto& stock = escaped.emplace_back(packet_layout.volume + 1);
            for (size_t q = 0; q < stock.size(); ++q)
                stock[q] = packets(face, q);
        }
    }
}

template<class Packets>
SIMPLEFLUID_SOLVERS_LOCAL void prepare_packet_updates(const Mesh& mesh, const EqmomTransportFieldState& state,
    const EqmomExpandedLayout& layout, const PacketLayout& packet_layout, const std::vector<LocalTrace>& local,
    std::vector<CellUpdate>& updates, const Packets& packets, const EqmomStageGeometry& geometry,
    const EqmomStockRows& predecessor, const EqmomBetaReductionPolicy* beta_reduction, std::span<Sum> reduction_changes)
{
    const auto& schema = *state.schema;
    std::vector<Sum> incoming(layout.total_channels), outgoing(layout.total_channels), net(layout.total_channels);
    std::vector<Sum> retained(layout.total_channels);
    std::vector<unsigned char> retained_segment(schema.segments().size());
    std::vector<double> expanded(layout.total_channels);
    constexpr double tolerance = 8192 * std::numeric_limits<double>::epsilon();
    for (size_t c = 0; c < local.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        const auto& stock = state.cells[c];
        const auto& donor = local[c];
        std::ranges::fill(incoming, Sum{});
        std::ranges::fill(outgoing, Sum{});
        std::ranges::fill(net, Sum{});
        bool changed = false, has_incoming_sample = false, intact_debit = false;
        Sum work_volume, outgoing_work_volume;
        work_volume += stock.advected_material_volume_m3;
        for (const auto face : mesh.faces(cell))
        {
            const size_t side = mesh.owner_cell(face) == cell ? 0 : 1;
            const size_t out = side * packet_layout.columns, in = (1 - side) * packet_layout.columns;
            const bool incoming_sample = packets(face, in + packet_layout.mass) != 0;
            has_incoming_sample |= incoming_sample;
            changed |= packets(face, out + packet_layout.mass) != 0 || incoming_sample;
            work_volume += packets(face, in + packet_layout.volume);
            work_volume += -packets(face, out + packet_layout.volume);
            outgoing_work_volume += packets(face, out + packet_layout.volume);
            if (geometry.escape_policy() == EqmomEscapePolicy::IntactBubbles && geometry.escape(face))
                intact_debit |= packets(face, out + packet_layout.mass) > 0.;
            for (size_t q = 0; q < layout.total_channels; ++q)
            {
                const double credit = packets(face, in + q), debit = packets(face, out + q);
                incoming[q] += credit;
                outgoing[q] += debit;
                net[q] += credit;
                net[q] += -debit;
            }
        }
        if (!changed)
            continue;

        std::ranges::fill(retained, Sum{});
        std::ranges::fill(retained_segment, 0);
        Sum caloric_magnitude, retained_kg;
        bool has_retained_sample = false;
        for (size_t i = 0; i < donor.samples.size(); ++i)
        {
            const auto& sample = donor.samples[i];
            const auto& point = sample.point;
            add_product(caloric_magnitude, point.weight, std::abs(sample.internal_energy_J));
            const double count = updates[c].remainders[i];
            if (count == 0)
                continue;
            has_retained_sample = true;
            retained_segment[point.segment_index] = 1;
            add_product(retained_kg, count, point.physical_mass_kg);
            add_sample_channels(schema, layout, retained, count, point.segment_index, point.local_coordinate,
                point.physical_mass_kg, sample.internal_energy_J);
        }

        for (size_t q = 0; q < retained.size(); ++q)
            expanded[q] = retained[q].value();
        (void) certify_eqmom_channels(schema, layout, expanded, retained_kg.value());

        // Donor callbacks or an earlier cell commit may have changed the rounding mode.
        const bool reuse = predecessor.usable_at(std::fegetround());
        const auto fresh = reuse ? std::vector<double>{} : expand_eqmom_cell(state, stock);
        const auto original = reuse ? predecessor.stocks.cell(c) : std::span<const double>(fresh);
        const auto apply = [&](size_t q, bool exhausted)
        {
            auto conserved = net[q];
            conserved += original[q];
            auto constructive = retained[q];
            constructive.append(incoming[q]);
            auto mismatch = conserved;
            const auto components = constructive.components();
            mismatch += -components[0];
            mismatch += -components[1];
            double scale = std::max({std::abs(original[q]), std::abs(outgoing[q].value()),
                std::abs(incoming[q].value()), std::abs(constructive.value())});
            if (q == layout.internal_energy)
                scale = std::max(scale, caloric_magnitude.value());
            require(std::isfinite(conserved.value()) && std::isfinite(constructive.value()) &&
                        (!(std::abs(mismatch.value()) > 0) ||
                            (scale > 0 && std::abs(mismatch.value()) / scale <= tolerance)),
                "EQMOM kinetic canonical stock disagrees with its constructive sample reserve.");
            // For an exhausted block, the incoming measure is the complete stock.
            // Protect an occupied local moment even when its signed flux difference
            // has lost that small positive stock to cancellation.
            const bool lost = q != layout.internal_energy && constructive.value() > 0 && !(conserved.value() > 0);
            expanded[q] = exhausted ? incoming[q].value() : lost ? constructive.value() : conserved.value();
        };
        for (size_t s = 0; s < layout.species_count; ++s)
            apply(s, !has_retained_sample);
        for (size_t r = 0; r < retained_segment.size(); ++r)
            for (size_t k = 0; k < schema.moment_width(r); ++k)
                apply(layout.moment(r, k), retained_segment[r] == 0);
        apply(layout.internal_energy, !has_retained_sample);

        double volume = work_volume.value();
        if (intact_debit)
        {
            // Reserve the complete physical debit before any concurrent inward transport is credited.
            auto excess = outgoing_work_volume;
            excess += -stock.advected_material_volume_m3;
            const double scale = std::max(stock.advected_material_volume_m3, outgoing_work_volume.value());
            require(std::isfinite(excess.value()) && (excess.value() <= 0. || (!has_retained_sample && scale > 0. &&
                                                                                  excess.value() / scale <= tolerance)),
                "Intact EQMOM outlet overdraws the donor work volume.");
        }
        if (geometry.moving() && !has_retained_sample && !has_incoming_sample)
        {
            // Complete depletion has no caloric owner for pressure work. Certify that its
            // canonical material-volume debit agrees with the carried origin to roundoff.
            const double scale = std::max(stock.advected_material_volume_m3, outgoing_work_volume.value());
            require(std::isfinite(volume) && std::isfinite(scale) &&
                        (volume == 0. || (scale > 0. && std::abs(volume) / scale <= tolerance)),
                "EQMOM kinetic exhausted donor has inconsistent canonical work volume.");
            volume = 0.;
        }
        updates[c].endpoint.emplace(
            commit_eqmom_cell(state, stock, expanded, volume, beta_reduction, reduction_changes));
    }
}

SIMPLEFLUID_SOLVERS_LOCAL void publish_receipts(EqmomTransportResult& result, const EqmomExpandedLayout& layout,
    const PacketLayout& packet_layout, const std::vector<Sum>& receipts,
    std::span<const unsigned char> occupied_receipts, bool skip_zero_packets,
    std::span<const unsigned char> escape_faces, std::vector<std::vector<double>>& escaped)
{
    const auto& schema = *result.state.schema;
    bool certified_zero = false;
    for (size_t f = 0; f < result.owned_faces.size(); ++f)
    {
        for (size_t side = 0; side < directions; ++side)
        {
            auto& packet = side == 0 ? result.owned_faces[f].forward : result.owned_faces[f].backward;
            const size_t direction = f * directions + side;
            packet.channels.resize(layout.total_channels);
            if (receipts.empty() || (skip_zero_packets && !occupied_receipts[direction]))
            {
                // Fresh packet channels are value-initialized. Verify this common zero row once.
                if (!certified_zero)
                {
                    (void) certify_eqmom_channels(schema, layout, packet.channels, 0.);
                    certified_zero = true;
                }
                continue;
            }
            const size_t offset = direction * packet_layout.columns;
            const auto amount = [&](size_t q)
            {
                const double value = receipts[offset + q].value();
                require(std::isfinite(value), "EQMOM kinetic interval receipt is not representable.");
                return value;
            };
            for (size_t q = 0; q < layout.total_channels; ++q)
                packet.channels[q] = amount(q);
            packet.material_volume_m3 = amount(packet_layout.volume);
            if (packet_layout.split_carrier_volume)
                packet.carrier_material_volume_m3 = amount(packet_layout.carrier_volume);
            packet.mass_kg = amount(packet_layout.mass);
            (void) certify_eqmom_channels(schema, layout, packet.channels, packet.mass_kg);
            for (size_t axis = 0; axis < dimensions; ++axis)
            {
                packet.momentum[axis] = amount(packet_layout.momentum + axis);
                packet.drift_momentum[axis] = amount(packet_layout.drift_momentum + axis);
            }
        }
        if (!escape_faces.empty() && escape_faces[f])
        {
            const auto& forward = result.owned_faces[f].forward;
            auto& stock = escaped.emplace_back(forward.channels);
            stock.push_back(forward.material_volume_m3);
        }
    }
}
} // namespace kinetic

EqmomTransportResult transport_eqmom_kinetic(const Mesh& mesh, const Face& carrier,
    const EqmomTransportFieldState& fields, double duration_s, const EqmomKineticOptions& options,
    const EqmomPlanarContext* planar)
{
    using namespace kinetic;
    EqmomStockRows initial_budget;
    initial_budget.rounding = std::fegetround();
    validate_eqmom_transport(mesh, carrier, fields, duration_s, planar, true, &initial_budget.stocks);
    if (!initial_budget.usable_at(std::fegetround()))
        initial_budget.rounding = -1;
    collective_detail::collective_local_validation(mesh, "EQMOM kinetic options",
        [&]
        {
            require(std::isfinite(options.cfl) && options.cfl > 0 && options.cfl <= 1 && options.max_substeps > 0,
                "Invalid EQMOM kinetic CFL or substep cap.");
            if (planar)
            {
                require(planar->accepted_material_volumes.size() == fields.cells.size(),
                    "EQMOM kinetic planar transport requires the accepted physical material-volume origin.");
                require(planar->absolute_carrier && &planar->absolute_carrier->mesh() == &mesh,
                    "EQMOM kinetic planar transport requires the original absolute carrier field.");
                const auto execution = acquire_mesh_execution(mesh);
                for (const auto face : carrier.owned_face_ids())
                {
                    const double phi = planar->absolute_carrier->owned_value(face);
                    require(std::isfinite(phi) &&
                                (!mesh.is_geometry_exterior_face(face) || phi == planar->ale.face_mesh_fluxes()[face]),
                        "EQMOM kinetic planar carrier flux must be finite and mesh-following at physical boundaries.");
                }
            }
        });
    collective_detail::require_uniform_value(mesh, options.cfl, "EQMOM kinetic CFL cap");
    collective_detail::require_uniform_value(mesh, options.max_substeps, "EQMOM kinetic substep cap");
    collective_detail::require_uniform_value(mesh, int(bool(options.slip)), "EQMOM kinetic slip callback");
    collective_detail::require_uniform_value(
        mesh, int(bool(options.continuous_normal_speed_bound)), "EQMOM kinetic support certificate");
    const auto* beta_reduction = options.beta_reduction ? &*options.beta_reduction : nullptr;
    collective_detail::require_uniform_value(mesh, int(beta_reduction != nullptr), "EQMOM kinetic Beta reduction");
    if (beta_reduction)
    {
        collective_detail::require_uniform_value(mesh, beta_reduction->maximum_between_primary_fraction,
            "EQMOM kinetic Beta reduction primary variance fraction");
        collective_detail::require_uniform_value(
            mesh, beta_reduction->maximum_raw_defect, "EQMOM kinetic Beta reduction raw defect");
        collective_detail::require_uniform_value(
            mesh, beta_reduction->maximum_central_defect, "EQMOM kinetic Beta reduction central defect");
    }

    std::optional<Import> cell_import, face_import;
    const auto& comm = *mesh.owned_cell_map()->getComm();
    EqmomTransportResult result;
    EqmomStockRows stage_budget, next_budget;
    auto* predecessor_budget = &initial_budget;
    std::optional<EqmomExpandedLayout> layout;
    std::optional<PacketLayout> packet_layout;
    std::optional<Exchange> trace_exchange, speed_exchange, packet_exchange;
    std::vector<LocalTrace> local;
    std::vector<Sum> receipts;
    std::vector<unsigned char> occupied_receipts;
    bool skip_zero_packets = true;
    std::vector<Sum> stage_reduction, interval_reduction;
    std::vector<CellUpdate> updates;
    const auto accepted_volume = planar ? planar->accepted_material_volumes : std::span<const double>{};
    const auto escape_faces =
        planar ? planar->escape_faces.value_or(std::span<const unsigned char>{}) : std::span<const unsigned char>{};
    collective_detail::collective_local_validation(mesh, "EQMOM kinetic buffers",
        [&]
        {
            result.state = fields;
            // The planar interval starts from the accepted EOS volume for endpoint pressure work.
            for (size_t c = 0; c < accepted_volume.size(); ++c)
                result.state.cells[c].advected_material_volume_m3 = accepted_volume[c];
            result.owned_faces.resize(mesh.num_owned_faces());
            layout.emplace(*fields.schema);
            if (beta_reduction)
            {
                stage_reduction.resize(layout->total_channels);
                interval_reduction.resize(layout->total_channels);
            }
            packet_layout.emplace(layout->total_channels, planar && planar->split_carrier_material_volume);
            local.resize(fields.cells.size());
        });

    std::vector<std::array<Sum, 2>> pressure;
    size_t halo_capacity = 0;
    double remaining = duration_s;
    while (remaining > 0)
    {
        const EqmomStageGeometry geometry(mesh, planar, duration_s, remaining);
        int local_capacity = 0;
        collective_detail::collective_local_validation(mesh, "EQMOM kinetic donor recovery and sample slip",
            [&]
            {
                if (result.euler_stages >= options.max_substeps)
                    throw std::runtime_error("EQMOM kinetic transport exhausted its substep cap.");
                const auto execution = acquire_mesh_execution(mesh);
                for (size_t c = 0; c < local.size(); ++c)
                {
                    const auto& stock = result.state.cells[c];
                    auto& donor = local[c];
                    donor.bulk_volume = geometry.volume(static_cast<LO>(c));
                    auto recovered = recover_eqmom_cell(result.state, stock);
                    const double gas_fraction = eqmom_gas_volume_fraction(recovered.volume_m3, donor.bulk_volume);
                    donor.samples = std::move(recovered.samples);
                    donor.slips.resize(donor.samples.size());
                    require(donor.samples.size() <= layout->max_quadrature_points,
                        "EQMOM kinetic recovery exceeds the schema quadrature width.");
                    local_capacity = std::max(local_capacity, checked_eqmom_count(donor.samples.size()));
                    for (size_t i = 0; i < donor.samples.size(); ++i)
                    {
                        auto& sample = donor.samples[i];
                        sample.gas_volume_fraction = gas_fraction;
                        donor.slips[i] =
                            options.slip ? options.slip(sample, stock) : stock.drift_velocity.value_or(Vector{});
                        for (size_t axis = 0; axis < dimensions; ++axis)
                            require(std::isfinite(donor.slips[i].component(axis)),
                                "EQMOM kinetic slip law returned a nonfinite sample velocity.");
                    }
                }
            });
        int global_capacity = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &local_capacity, &global_capacity);
        // All ranks use the same stride. Retain the largest width seen during
        // this interval so that changes of support never shrink and regrow the buffers.
        const size_t capacity = std::max(halo_capacity, static_cast<size_t>(global_capacity));
        if (global_capacity == 0)
        {
            collective_detail::collective_local_validation(
                mesh, "EQMOM kinetic empty interval", [&] { result.substep_durations_s.push_back(remaining); });
            ++result.euler_stages;
            break;
        }

        // The global sample count controls entry, including on ranks with no donors.
        if (!packet_exchange)
        {
            cell_import.emplace(mesh.owned_cell_map(), mesh.overlap_cell_map());
            face_import.emplace(mesh.owned_face_map(), mesh.overlap_face_map());
        }
        collective_detail::collective_local_validation(mesh, "EQMOM kinetic active donor halo buffers",
            [&]
            {
                if (!packet_exchange)
                {
                    packet_exchange.emplace(*face_import, directions * packet_layout->columns);
                    occupied_receipts.resize(mesh.num_owned_faces() * directions);
                    receipts.resize(occupied_receipts.size() * packet_layout->columns);
                    updates.resize(fields.cells.size());
                    if (fields.native_pressure_receipts)
                        pressure.resize(mesh.num_owned_faces());
                }
                if (capacity != halo_capacity)
                {
                    (void) checked_eqmom_count(sample_offset(capacity));
                    (void) checked_eqmom_count(directions * capacity);
                    trace_exchange.emplace(*cell_import, sample_offset(capacity));
                    speed_exchange.emplace(*face_import, directions * capacity);
                    halo_capacity = capacity;
                }
                stage_traces(result.state, local, capacity, trace_exchange->write());
            });
        trace_exchange->synchronize();
        const auto trace = trace_exchange->read();
        collective_detail::collective_local_validation(mesh, "EQMOM kinetic canonical face speeds",
            [&]
            {
                const auto execution = acquire_mesh_execution(mesh);
                stage_speeds(mesh, carrier, planar, geometry, trace, speed_exchange->write(), capacity);
            });
        speed_exchange->synchronize();
        const auto speeds = speed_exchange->read();

        double local_limit = 0;
        collective_detail::collective_local_validation(mesh, "EQMOM kinetic all-face donor rates",
            [&]
            {
                const auto execution = acquire_mesh_execution(mesh);
                local_limit = local_step_limit(mesh, geometry, options, local, speeds, capacity);
            });
        double limit = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &local_limit, &limit);
        auto interval = select_eqmom_substep(comm, remaining, limit);
        auto& [h, next_remaining] = interval;
        for (;;)
        {
            std::array<double, 2> local_checks{}, checks{};
            collective_detail::collective_local_validation(mesh, "EQMOM kinetic joint sample reservation",
                [&]
                {
                    bool exceeds_cap = false;
                    local_checks[0] =
                        reserve_samples(mesh, local, speeds, capacity, h, options.cfl, updates, exceeds_cap);
                    local_checks[1] = exceeds_cap ? 1. : 0.;
                });
            Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, int(checks.size()), local_checks.data(), checks.data());
            if (checks[1] == 0)
            {
                result.maximum_cfl = std::max(result.maximum_cfl, checks[0]);
                break;
            }
            interval = select_eqmom_substep(comm, remaining, std::nextafter(h, 0.));
        }

        std::vector<std::vector<double>> escaped;
        collective_detail::collective_local_validation(mesh, "EQMOM kinetic directional packets",
            [&]
            {
                // Under directed rounding, adding zero can change the sign of a stored zero.
                skip_zero_packets = skip_zero_packets && std::fegetround() == FE_TONEAREST;
                stage_packets(mesh, carrier, geometry, *fields.schema, *layout, *packet_layout, trace, speeds,
                    packet_exchange->write(), capacity, h, receipts, occupied_receipts, skip_zero_packets, escaped);
                if (fields.native_pressure_receipts)
                    integrate_pressure(mesh, carrier, planar, geometry, trace, speeds, capacity, h, pressure);
            });
        packet_exchange->synchronize();
        collective_detail::collective_local_validation(mesh, "EQMOM kinetic certified cell update",
            [&]
            {
                std::ranges::fill(stage_reduction, Sum{});
                prepare_packet_updates(mesh, result.state, *layout, *packet_layout, local, updates,
                    packet_exchange->read(), geometry, *predecessor_budget, beta_reduction, stage_reduction);
                // Retain the preceding compact stocks through all commits so both budget operands
                // can be certified under the mode left by the last callback.
                predecessor_budget->refresh(result.state);
                for (size_t c = 0; c < local.size(); ++c)
                    if (auto& endpoint = updates[c].endpoint)
                    {
                        result.state.cells[c] = std::move(*endpoint);
                        endpoint.reset();
                    }
                next_budget.capture(result.state);
                result.substep_durations_s.push_back(h);
            });
        check_eqmom_budget(mesh, predecessor_budget->stocks, next_budget.stocks, escaped, stage_reduction);
        std::swap(stage_budget, next_budget);
        predecessor_budget = &stage_budget;
        for (std::size_t k = 0; k < stage_reduction.size(); ++k)
            interval_reduction[k].append(stage_reduction[k]);
        ++result.euler_stages;
        remaining = next_remaining;
    }
    std::vector<std::vector<double>> escaped;
    collective_detail::collective_local_validation(mesh, "EQMOM kinetic interval receipts",
        [&]
        {
            publish_receipts(
                result, *layout, *packet_layout, receipts, occupied_receipts, skip_zero_packets, escape_faces, escaped);
            for (size_t f = 0; f < pressure.size(); ++f)
            {
                result.owned_faces[f].integrated_theta = pressure[f][0].value();
                result.owned_faces[f].integrated_slip_volume_m3 = pressure[f][1].value();
            }
            initial_budget.refresh(fields, accepted_volume);
            // An empty interval leaves stage_budget uncaptured, so refresh checks the returned work volume too.
            stage_budget.refresh(result.state);
        });
    check_eqmom_budget(mesh, initial_budget.stocks, stage_budget.stocks, escaped, interval_reduction);
    if (fields.native_pressure_receipts)
        result.local_reduction_changes = std::move(interval_reduction);
    return result;
}
} // namespace SimpleFluid::Reacting::eqmom_transport_detail
