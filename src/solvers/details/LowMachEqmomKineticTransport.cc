#include "solvers/details/LowMachEqmomTransport.hh"

#include "equations/CollectiveValidation.hh"
#include "utils/CompensatedSum.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>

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
    std::vector<EqmomTransportSample> samples;
    std::vector<Vector> slips;
    std::vector<double> certified_rates;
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

SIMPLEFLUID_SOLVERS_LOCAL void require(bool condition, const char* message)
{
    if (!condition)
        throw std::invalid_argument(message);
}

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
SIMPLEFLUID_SOLVERS_LOCAL void stage_traces(const Mesh& mesh, const EqmomTransportFieldState& state,
    const std::vector<LocalTrace>& local, size_t capacity, const View& trace)
{
    for (size_t c = 0; c < local.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        const auto& donor = local[c];
        trace(cell, active) = static_cast<double>(donor.samples.size());
        trace(cell, bulk_volume) = mesh.cell_volume(cell);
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

template<class Trace, class Speeds>
SIMPLEFLUID_SOLVERS_LOCAL void stage_speeds(
    const Mesh& mesh, const Face& carrier, const Trace& trace, const Speeds& speeds, size_t capacity)
{
    for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        const bool wall = mesh.is_geometry_exterior_face(face);
        const auto left = mesh.owner_cell(face);
        const auto right = wall ? left : mesh.opposite_or_periodic_neighbor_cell(face, left);
        const auto area = mesh.face_area_vector(face);
        const double phi = carrier.local_value(face);
        for (size_t side = 0; side < directions; ++side)
        {
            const auto donor = side == 0 ? left : right;
            const auto count = static_cast<size_t>(trace(donor, active));
            require(count <= capacity, "EQMOM kinetic donor mask exceeds the runtime halo width.");
            for (size_t i = 0; i < capacity; ++i)
            {
                double outward = 0;
                if (!wall && i < count)
                {
                    Sum projected;
                    projected += phi;
                    for (size_t axis = 0; axis < dimensions; ++axis)
                        add_product(projected, trace(donor, sample_offset(i) + slip + axis), area.component(axis));
                    const double normal = projected.value();
                    require(std::isfinite(normal), "EQMOM kinetic projected sample speed is not finite.");
                    outward = std::max(0., side == 0 ? normal : -normal);
                }
                speeds(face, side * capacity + i) = outward;
            }
        }
    }
}

template<class Speeds>
SIMPLEFLUID_SOLVERS_LOCAL double local_step_limit(const Mesh& mesh, const EqmomKineticOptions& options,
    std::vector<LocalTrace>& local, const Speeds& speeds, size_t capacity)
{
    double limit = std::numeric_limits<double>::infinity();
    for (size_t c = 0; c < local.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        auto& donor = local[c];
        std::vector<Sum> sample_rates(donor.samples.size());
        Sum certified_rate;
        const auto faces = mesh.faces(cell);
        donor.certified_rates.clear();
        if (options.continuous_normal_speed_bound && !donor.samples.empty())
            donor.certified_rates.reserve(faces.size());
        for (const auto face : faces)
        {
            const size_t side = mesh.owner_cell(face) == cell ? 0 : 1;
            double bound = 0;
            const bool certify = options.continuous_normal_speed_bound && !donor.samples.empty();
            if (certify && !mesh.is_geometry_exterior_face(face))
            {
                auto area = mesh.face_area_vector(face);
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
                limit = std::min(limit, multiply_divide(options.cfl, mesh.cell_volume(cell), rate));
        };
        for (const auto& rate : sample_rates)
            limit_rate(rate.value());
        limit_rate(certified_rate.value());
    }
    return limit;
}

template<class Speeds>
SIMPLEFLUID_SOLVERS_LOCAL double reserve_samples(const Mesh& mesh, const std::vector<LocalTrace>& local,
    const Speeds& speeds, size_t capacity, double duration, double cap, std::vector<std::vector<double>>& remainders,
    bool& exceeds_cap)
{
    double maximum = 0;
    for (size_t c = 0; c < local.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        const auto volume = mesh.cell_volume(cell);
        const auto& donor = local[c];
        auto& remaining = remainders[c];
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
    size_t volume, mass, momentum, drift_momentum, columns;

    explicit PacketLayout(size_t channels)
        : volume(channels), mass(volume + 1), momentum(mass + 1), drift_momentum(momentum + dimensions),
          columns(drift_momentum + dimensions)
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
SIMPLEFLUID_SOLVERS_LOCAL void stage_packets(const Mesh& mesh, const EqmomPopulationSchema& schema,
    const EqmomExpandedLayout& layout, const PacketLayout& packet_layout, const Trace& trace, const Speeds& speeds,
    const Packets& packets, size_t capacity, double duration, std::vector<Sum>& receipts)
{
    std::vector<Sum> sums(packet_layout.columns);
    for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        const bool wall = mesh.is_geometry_exterior_face(face);
        const auto left = mesh.owner_cell(face);
        const auto right = wall ? left : mesh.opposite_or_periodic_neighbor_cell(face, left);
        for (size_t side = 0; side < directions; ++side)
        {
            std::ranges::fill(sums, Sum{});
            const auto donor = side == 0 ? left : right;
            const auto count = static_cast<size_t>(trace(donor, active));
            for (size_t i = 0; !wall && i < count; ++i)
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
                add_product(sums[packet_layout.volume], moved, trace(donor, base + bubble_volume));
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
            const size_t offset = side * packet_layout.columns;
            for (size_t q = 0; q < sums.size(); ++q)
            {
                const double amount = sums[q].value();
                require(std::isfinite(amount), "EQMOM kinetic directional packet is not representable.");
                packets(face, offset + q) = amount;
                receipts[f * directions * packet_layout.columns + offset + q] += amount;
            }
        }
    }
}

template<class Packets>
SIMPLEFLUID_SOLVERS_LOCAL void apply_packets(const Mesh& mesh, EqmomTransportFieldState& state,
    const EqmomExpandedLayout& layout, const PacketLayout& packet_layout, const std::vector<LocalTrace>& local,
    const std::vector<std::vector<double>>& remainders, const Packets& packets)
{
    const auto& schema = *state.schema;
    std::vector<Sum> incoming(layout.total_channels), outgoing(layout.total_channels), net(layout.total_channels);
    std::vector<Sum> retained(layout.total_channels);
    std::vector<unsigned char> retained_segment(schema.segments().size());
    constexpr double tolerance = 8192 * std::numeric_limits<double>::epsilon();
    for (size_t c = 0; c < local.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        auto& stock = state.cells[c];
        std::ranges::fill(incoming, Sum{});
        std::ranges::fill(outgoing, Sum{});
        std::ranges::fill(net, Sum{});
        bool changed = false;
        Sum work_volume;
        work_volume += stock.advected_material_volume_m3;
        for (const auto face : mesh.faces(cell))
        {
            const size_t side = mesh.owner_cell(face) == cell ? 0 : 1;
            const size_t out = side * packet_layout.columns, in = (1 - side) * packet_layout.columns;
            changed |= packets(face, out + packet_layout.mass) != 0 || packets(face, in + packet_layout.mass) != 0;
            work_volume += packets(face, in + packet_layout.volume);
            work_volume += -packets(face, out + packet_layout.volume);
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
        Sum caloric_magnitude;
        bool has_retained_sample = false;
        for (size_t i = 0; i < local[c].samples.size(); ++i)
        {
            const auto& sample = local[c].samples[i];
            const auto& point = sample.point;
            add_product(caloric_magnitude, point.weight, std::abs(sample.internal_energy_J));
            const double count = remainders[c][i];
            if (count == 0)
                continue;
            has_retained_sample = true;
            retained_segment[point.segment_index] = 1;
            add_sample_channels(schema, layout, retained, count, point.segment_index, point.local_coordinate,
                point.physical_mass_kg, sample.internal_energy_J);
        }

        auto expanded = expand_eqmom_cell(state, stock);
        const auto apply = [&](size_t q, bool exhausted)
        {
            auto conserved = net[q];
            conserved += expanded[q];
            auto constructive = retained[q];
            constructive.append(incoming[q]);
            auto mismatch = conserved;
            const auto components = constructive.components();
            mismatch += -components[0];
            mismatch += -components[1];
            double scale = std::max({std::abs(expanded[q]), std::abs(outgoing[q].value()),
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

        stock = commit_eqmom_cell(state, stock, expanded, work_volume.value());
    }
}

SIMPLEFLUID_SOLVERS_LOCAL void publish_receipts(EqmomTransportResult& result, const EqmomExpandedLayout& layout,
    const PacketLayout& packet_layout, const std::vector<Sum>& receipts)
{
    for (size_t f = 0; f < result.owned_faces.size(); ++f)
        for (size_t side = 0; side < directions; ++side)
        {
            auto& packet = side == 0 ? result.owned_faces[f].forward : result.owned_faces[f].backward;
            const size_t offset = (f * directions + side) * packet_layout.columns;
            const auto amount = [&](size_t q)
            {
                const double value = receipts[offset + q].value();
                require(std::isfinite(value), "EQMOM kinetic interval receipt is not representable.");
                return value;
            };
            packet.channels.resize(layout.total_channels);
            for (size_t q = 0; q < layout.total_channels; ++q)
                packet.channels[q] = amount(q);
            packet.material_volume_m3 = amount(packet_layout.volume);
            packet.mass_kg = amount(packet_layout.mass);
            for (size_t axis = 0; axis < dimensions; ++axis)
            {
                packet.momentum[axis] = amount(packet_layout.momentum + axis);
                packet.drift_momentum[axis] = amount(packet_layout.drift_momentum + axis);
            }
        }
}
} // namespace kinetic

EqmomTransportResult transport_eqmom_kinetic(const Mesh& mesh, const Face& carrier,
    const EqmomTransportFieldState& fields, double duration_s, const EqmomKineticOptions& options,
    const EqmomPlanarContext* planar)
{
    using namespace kinetic;
    collective_detail::require_uniform_value(mesh, int(planar != nullptr), "EQMOM kinetic planar transport selection");
    require(!planar, "KineticEuler EQMOM requires fixed geometry.");
    validate_eqmom_transport(mesh, carrier, fields, duration_s);
    collective_detail::collective_local_validation(mesh, "EQMOM kinetic options",
        [&]
        {
            require(std::isfinite(options.cfl) && options.cfl > 0 && options.cfl <= 1 && options.max_substeps > 0,
                "Invalid EQMOM kinetic CFL or substep cap.");
        });
    collective_detail::require_uniform_value(mesh, options.cfl, "EQMOM kinetic CFL cap");
    collective_detail::require_uniform_value(mesh, options.max_substeps, "EQMOM kinetic substep cap");
    collective_detail::require_uniform_value(mesh, int(bool(options.slip)), "EQMOM kinetic slip callback");
    collective_detail::require_uniform_value(
        mesh, int(bool(options.continuous_normal_speed_bound)), "EQMOM kinetic support certificate");

    const Import cell_import(mesh.owned_cell_map(), mesh.overlap_cell_map());
    const Import face_import(mesh.owned_face_map(), mesh.overlap_face_map());
    const auto& comm = *mesh.owned_cell_map()->getComm();
    EqmomTransportResult result;
    std::optional<EqmomExpandedLayout> layout;
    std::optional<PacketLayout> packet_layout;
    std::optional<Exchange> trace_exchange, speed_exchange, packet_exchange;
    std::vector<LocalTrace> local;
    std::vector<Sum> receipts;
    std::vector<std::vector<double>> remainders;
    collective_detail::collective_local_validation(mesh, "EQMOM kinetic buffers",
        [&]
        {
            result.state = fields;
            result.owned_faces.resize(mesh.num_owned_faces());
            layout.emplace(*fields.schema);
            packet_layout.emplace(layout->total_channels);
            packet_exchange.emplace(face_import, directions * packet_layout->columns);
            receipts.resize(mesh.num_owned_faces() * directions * packet_layout->columns);
            local.resize(fields.cells.size());
            remainders.resize(fields.cells.size());
        });

    size_t halo_capacity = 0;
    double remaining = duration_s;
    while (remaining > 0)
    {
        if (result.euler_stages >= options.max_substeps)
            throw std::runtime_error("EQMOM kinetic transport exhausted its substep cap.");
        int local_capacity = 0;
        collective_detail::collective_local_validation(mesh, "EQMOM kinetic donor recovery and sample slip",
            [&]
            {
                for (size_t c = 0; c < local.size(); ++c)
                {
                    const auto& stock = result.state.cells[c];
                    auto& donor = local[c];
                    donor.samples = recover_eqmom_cell(result.state, stock).samples;
                    donor.slips.resize(donor.samples.size());
                    require(donor.samples.size() <= layout->max_quadrature_points,
                        "EQMOM kinetic recovery exceeds the schema quadrature width.");
                    local_capacity = std::max(local_capacity, checked_eqmom_count(donor.samples.size()));
                    for (size_t i = 0; i < donor.samples.size(); ++i)
                    {
                        const auto& sample = donor.samples[i];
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
        const size_t capacity = layout->max_quadrature_points;
        if (global_capacity == 0)
        {
            collective_detail::collective_local_validation(
                mesh, "EQMOM kinetic empty interval", [&] { result.substep_durations_s.push_back(remaining); });
            ++result.euler_stages;
            break;
        }

        collective_detail::collective_local_validation(mesh, "EQMOM kinetic active donor halo buffers",
            [&]
            {
                if (capacity != halo_capacity)
                {
                    (void) checked_eqmom_count(sample_offset(capacity));
                    (void) checked_eqmom_count(directions * capacity);
                    trace_exchange.emplace(cell_import, sample_offset(capacity));
                    speed_exchange.emplace(face_import, directions * capacity);
                    halo_capacity = capacity;
                }
                stage_traces(mesh, result.state, local, capacity, trace_exchange->write());
            });
        trace_exchange->synchronize();
        const auto trace = trace_exchange->read();
        collective_detail::collective_local_validation(mesh, "EQMOM kinetic canonical face speeds",
            [&] { stage_speeds(mesh, carrier, trace, speed_exchange->write(), capacity); });
        speed_exchange->synchronize();
        const auto speeds = speed_exchange->read();

        double local_limit = 0;
        collective_detail::collective_local_validation(mesh, "EQMOM kinetic all-face donor rates",
            [&] { local_limit = local_step_limit(mesh, options, local, speeds, capacity); });
        double limit = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &local_limit, &limit);
        double h = select_eqmom_substep(remaining, limit);
        for (;;)
        {
            std::array<double, 2> local_checks{}, checks{};
            collective_detail::collective_local_validation(mesh, "EQMOM kinetic joint sample reservation",
                [&]
                {
                    bool exceeds_cap = false;
                    local_checks[0] =
                        reserve_samples(mesh, local, speeds, capacity, h, options.cfl, remainders, exceeds_cap);
                    local_checks[1] = exceeds_cap ? 1. : 0.;
                });
            Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, int(checks.size()), local_checks.data(), checks.data());
            if (checks[1] == 0)
            {
                result.maximum_cfl = std::max(result.maximum_cfl, checks[0]);
                break;
            }
            const double refined = select_eqmom_substep(remaining, .5 * h);
            if (refined >= h)
                throw std::runtime_error("EQMOM kinetic joint reservation has no representable smaller substep.");
            h = refined;
        }

        collective_detail::collective_local_validation(mesh, "EQMOM kinetic directional packets",
            [&]
            {
                stage_packets(mesh, *fields.schema, *layout, *packet_layout, trace, speeds, packet_exchange->write(),
                    capacity, h, receipts);
            });
        packet_exchange->synchronize();
        EqmomTransportFieldState predecessor;
        collective_detail::collective_local_validation(mesh, "EQMOM kinetic certified cell update",
            [&]
            {
                predecessor = result.state;
                apply_packets(mesh, result.state, *layout, *packet_layout, local, remainders, packet_exchange->read());
                result.substep_durations_s.push_back(h);
            });
        check_eqmom_closed_budget(mesh, predecessor, result.state);
        ++result.euler_stages;
        remaining -= h;
    }
    collective_detail::collective_local_validation(
        mesh, "EQMOM kinetic interval receipts", [&] { publish_receipts(result, *layout, *packet_layout, receipts); });
    check_eqmom_closed_budget(mesh, fields, result.state);
    return result;
}
} // namespace SimpleFluid::Reacting::eqmom_transport_detail
