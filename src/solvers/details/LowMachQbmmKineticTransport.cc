#include "solvers/details/LowMachQbmmKineticTransport.hh"

#include "FVM/ALEControlVolumeState.hh"
#include "equations/CollectiveValidation.hh"
#include "MoM/quadratures/details/QbmmArithmetic.hh"
#include "solvers/details/LowMachEqmomCapillaryStock.hh"
#include "solvers/details/LowMachQbmmCapillaryRecovery.hh"
#include "solvers/details/LowMachQbmmLawInputs.hh"
#include "solvers/details/LowMachQbmmLinearTransport.hh"
#include "solvers/details/LowMachQbmmState.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace SimpleFluid::Reacting::qbmm_kinetic_detail
{
namespace
{
using namespace qbmm_explicit_detail;
using Evaluation = QbmmApplicabilityEvaluation;
using Sum = SimpleFluid::detail::CompensatedSum<double>;
using qbmm_detail::product;
using qbmm_detail::product_terms;
using qbmm_linear_detail::PlanarTransportGeometry;

void add_product(Sum& sum, double left, double right)
{
    const double high = left * right;
    sum += high;
    sum += std::fma(left, right, -high);
}

constexpr size_t nodes = 2;

class StageGeometry
{
    const Mesh& mesh;
    const PlanarTransportGeometry* planar;
    bool from_old;
    double fraction;

    double interpolate(double old_value, double new_value) const
    {
        return from_old ? std::lerp(old_value, new_value, fraction) : std::lerp(new_value, old_value, fraction);
    }

    Mesh::Vec3 interpolate(const Mesh::Vec3& old_value, const Mesh::Vec3& new_value) const
    {
        return {interpolate(old_value.x, new_value.x), interpolate(old_value.y, new_value.y),
            interpolate(old_value.z, new_value.z)};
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

    ReactionLocation location(LO cell) const
    {
        auto result = qbmm_native_law_detail::kinetic_location(mesh, cell);
        if (planar)
            for (size_t axis = 0; axis < dimensions; ++axis)
                result.centroid[axis] =
                    interpolate(planar->old_cell_centers[cell].component(axis), result.centroid[axis]);
        return result;
    }

    double sweep(LO face) const { return planar ? planar->ale.face_mesh_fluxes()[face] : 0.; }

    Mesh::Vec3 area_vector(LO face) const
    {
        const auto current = mesh.face_area_vector(face);
        return planar ? interpolate(planar->old_faces[face].area_vector, current) : current;
    }

    Mesh::Vec3 cell_displacement(LO face, LO cell) const
    {
        const auto current = mesh.cell_center_vector(face, cell);
        if (!planar)
            return current;
        const auto old = planar->old_faces[face].owner_to_neighbor;
        return interpolate(mesh.owner_cell(face) == cell ? old : old * -1., current);
    }

    Mesh::Vec3 face_offset(LO face, LO cell, const Mesh::Vec3& center) const
    {
        if (!planar)
            return mesh.face_centroid(face) - center;
        const auto& old = planar->old_faces[face];
        return interpolate(mesh.owner_cell(face) == cell ? old.owner_to_face : old.neighbor_to_face,
            mesh.face_center_vector(face, cell));
    }
};

// Index the columns shared by all kinetic families in each synchronized exchange.
enum TraceColumn : size_t
{
    BulkVolume,
    Rank,
    Density,
    MaterialMass,
    Energy,
    CaloricSpecific,
    Carrier,
    FirstAtom = Carrier + dimensions
};
enum AtomColumn : size_t
{
    Weight,
    Support,
    NodeVolume,
    NodeEnergy,
    NodeCaloric,
    Slip,
    AtomColumns = Slip + dimensions
};
constexpr size_t trace_columns = FirstAtom + nodes * AtomColumns;

Vector make_vector(double x, double y, double z)
{
    Vector result;
    result.component(0) = x;
    result.component(1) = y;
    result.component(2) = z;
    return result;
}

template<class View> Vector trace_vector(const View& trace, LO cell, size_t first)
{
    return make_vector(trace(cell, first), trace(cell, first + 1), trace(cell, first + 2));
}

template<class View> void set_trace_vector(const View& trace, LO cell, size_t first, const Vector& vector)
{
    for (size_t axis = 0; axis < dimensions; ++axis)
        trace(cell, first + axis) = vector.component(axis);
}

struct LawTrace
{
    Flow::QbmmKineticClosure closure;
    std::array<Evaluation, nodes> observations;
};

struct TraceScratch
{
    Flow::CellState donor;
    std::vector<StageThermal> thermal;
    std::vector<double> volumes, composition;
    std::vector<std::optional<QbmmCapillaryFamilyState>> capillary;
};

template<class View>
void stage_traces(const Mesh& mesh, const StageGeometry& geometry, const Flow::Options& options,
    const Flow::State& accepted, const Flow::State& guess, const Flow::State& candidate,
    const std::vector<size_t>& phases, const View& trace, std::vector<LawTrace>& law_traces, TraceScratch& scratch)
{
    auto& [donor, thermal, volumes, composition, capillary] = scratch;
    for (size_t c = 0; c < candidate.cells.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        const double bulk_volume = geometry.volume(cell);
        const auto location = geometry.location(cell);
        donor = guess.cells[c];
        const auto& stock = candidate.cells[c];
        const double pressure = guess.thermodynamic_pressure + donor.mechanical_pressure;
        for (size_t p = 0; p < donor.phases.size(); ++p)
        {
            auto& phase = donor.phases[p];
            bool occupied = std::ranges::any_of(phase.moles, [](double n) { return n != 0; });
            phase.absolute_pressure = pressure;
            if (options.qbmm_families[p])
            {
                occupied = *accepted.cells[c].phase_numbers[p] > 0;
                phase.moles = stock.phases[p].moles;
                phase.internal_energy = stock.phases[p].internal_energy;
                donor.phase_numbers[p] = stock.phase_numbers[p];
                donor.qbmm_shape[p] = stock.qbmm_shape[p];
            }
            if (qbmm_detail::active_capillary_family(options, p))
            {
                // Only the root seed comes from the guess. The transported block owns U and composition.
                auto recovered =
                    qbmm_capillary_detail::recover_donor_sample(donor, p, phase.temperature, pressure, options);
                auto& sample = recovered.phases.front();
                require(sample.volume == 0 || sample.capillary.has_value(),
                    "Occupied QBMM kinetic capillary donor lacks its recovered node state.");
                phase.temperature = sample.volume > 0 ? recovered.temperature : 0.;
                volumes[p] = sample.volume;
                capillary[p] = std::move(sample.capillary);
                thermal[p] = {};
            }
            else if (eqmom_native_detail::active_capillary_family(options, p))
            {
                // Sectional transport runs after this discrete stage. Its law input uses the lagged corrector stock.
                thermal[p] = {};
                volumes[p] = 0;
                if (occupied)
                {
                    const auto& schema = *options.eqmom_families[p];
                    const auto& law = *options.eqmom_surface_tension_laws[p];
                    const auto solved = eqmom_native_detail::sample_capillary_stock(schema,
                        donor.phase_numbers.at(p).value(), phase.moles, donor.eqmom_shape.at(p).value(),
                        *phase.thermodynamics, law, phase.temperature, pressure, options.eqmom_model.capillary_branch,
                        options.eqmom_model.capillary_domain, options.qbmm_capillary_energy_basis);
                    volumes[p] = solved.total_volume_m3;
                }
            }
            else
            {
                thermal[p] = thermal_trace(phase, !occupied || !(phase.temperature > 0), composition);
                volumes[p] = thermal[p].volume;
            }
        }
        for (size_t a = 0; a < phases.size(); ++a)
        {
            const size_t phase = phases[a], column = a * trace_columns;
            const auto& family = *options.qbmm_families[phase];
            const auto quadrature = invert_qbmm_moments(
                qbmm_cell_moments(family, qbmm_native_law_detail::kinetic_cell_view(family, donor, phase)));
            require(quadrature.valid(), "QBMM kinetic donor reconstruction failed.");
            auto& law = law_traces[c * phases.size() + a];
            const auto* capillary_state = !capillary.empty() && capillary[phase] ? &*capillary[phase] : nullptr;
            law.closure = qbmm_native_law_detail::evaluate_node_slip(
                options, mesh, donor, phase, bulk_volume, volumes, location, &law.observations, capillary_state);
            require(law.closure.active_atoms == quadrature.active_atoms, "QBMM kinetic donor atom layout differs.");
            trace(cell, column + BulkVolume) = bulk_volume;
            trace(cell, column + Rank) = quadrature.active_atoms;
            trace(cell, column + Density) = thermal[phase].density;
            trace(cell, column + MaterialMass) = thermal[phase].material_mass;
            trace(cell, column + Energy) = donor.phases[phase].internal_energy;
            trace(cell, column + CaloricSpecific) = thermal[phase].caloric_specific;
            set_trace_vector(trace, cell, column + Carrier, donor.velocity);
            for (size_t i = 0; i < nodes; ++i)
            {
                const size_t atom = column + FirstAtom + i * AtomColumns;
                trace(cell, atom + Weight) = quadrature.atoms[i].count;
                trace(cell, atom + Support) = quadrature.atoms[i].mass_over_scale;
                const auto* node =
                    capillary_state && i < capillary_state->active_atoms ? &capillary_state->nodes[i] : nullptr;
                require(!node || node->count == quadrature.atoms[i].count,
                    "QBMM kinetic capillary donor count disagrees with the represented atom.");
                const double caloric =
                    node ? donor.phases[phase].temperature * std::abs(node->dinternal_energy_dT) : 0.;
                require(std::isfinite(caloric) && (!node || caloric != 0 || node->dinternal_energy_dT == 0),
                    "QBMM kinetic capillary node caloric scale is not representable.");
                trace(cell, atom + NodeVolume) = node ? node->volume_m3 : 0.;
                trace(cell, atom + NodeEnergy) = node ? node->internal_energy_J : 0.;
                trace(cell, atom + NodeCaloric) = caloric;
                set_trace_vector(trace, cell, atom + Slip, law.closure.node_velocities[i]);
            }
        }
    }
}

size_t outgoing_column(size_t family, size_t direction, size_t atom)
{
    return (family * sides + direction) * nodes + atom;
}

double active_speed(double speed, size_t direction)
{
    return std::max(0., direction == 0 ? speed : -speed);
}

struct UnresolvedOffset
{
    LO face;
    size_t side;
};

std::vector<UnresolvedOffset> unresolved_offsets(const Mesh& mesh, const StageGeometry& geometry)
{
    std::vector<UnresolvedOffset> unresolved;
    std::vector<Mesh::Vec3> displacements;
    std::vector<double> weights;
    FaceOffsetFit fit;
    size_t maximum_faces = 0;
    for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
        maximum_faces = std::max(maximum_faces, static_cast<size_t>(mesh.faces(static_cast<LO>(c)).size()));
    displacements.reserve(maximum_faces);
    weights.reserve(maximum_faces);
    fit.reserve(maximum_faces);
    for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        const auto center = mesh.cell_centroid(cell);
        displacements.clear();
        for (const auto face : mesh.faces(cell))
            if (!mesh.is_geometry_exterior_face(face))
                displacements.push_back(geometry.cell_displacement(face, cell));
        fit.assign(displacements);
        for (const auto face : mesh.faces(cell))
            if (!mesh.is_geometry_exterior_face(face) &&
                !fit.weights(geometry.face_offset(face, cell, center), weights))
                unresolved.push_back({face, mesh.owner_cell(face) == cell ? 0u : 1u});
    }
    return unresolved;
}

template<class Trace, class Speeds>
void stage_speeds(const Mesh& mesh, const StageGeometry& geometry, const Flow::Traits::scalar_face_type& carrier,
    const Trace& trace, const Speeds& speeds, size_t families)
{
    for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        const bool wall = mesh.is_geometry_exterior_face(face);
        const double phi = carrier.local_value(face);
        const double sweep = geometry.sweep(face);
        require(std::isfinite(phi) && (!wall || phi == sweep), "QBMM kinetic carrier flux differs from a closed mesh.");
        const auto left = mesh.owner_cell(face);
        const auto right = wall ? left : mesh.opposite_or_periodic_neighbor_cell(face, left);
        const auto area = geometry.area_vector(face);
        for (size_t a = 0; a < families; ++a)
            for (size_t side = 0; side < sides; ++side)
            {
                const LO donor = side == 0 ? left : right;
                const size_t base = a * trace_columns;
                const auto rank = trace(donor, base + Rank);
                require(rank == 0 || rank == 1 || rank == 2, "Invalid exchanged QBMM kinetic atom mask.");
                for (size_t i = 0; i < nodes; ++i)
                {
                    double speed = 0;
                    if (!wall && i < rank)
                    {
                        const auto atom = base + FirstAtom + i * AtomColumns;
                        const auto slip = trace_vector(trace, donor, atom + Slip);
                        speed = projected_rate(phi, area, slip, nullptr, sweep);
                    }
                    speeds(face, outgoing_column(a, side, i)) = speed;
                }
            }
    }
}

template<class Speeds>
Sum outgoing_rates(const Mesh& mesh, LO cell, const Speeds& speeds, size_t family, size_t atom, int& exponent)
{
    const auto outgoing = [&](auto face)
    {
        const size_t side = mesh.owner_cell(face) == cell ? 0 : 1;
        return active_speed(speeds(face, outgoing_column(family, side, atom)), side);
    };
    Sum rate;
    double largest = 0;
    for (const auto face : mesh.faces(cell))
    {
        const double speed = outgoing(face);
        rate += speed;
        largest = std::max(largest, speed);
    }
    exponent = 0;
    if (largest > 0 && !std::isnormal(rate.value()))
    {
        // A sum of valid face speeds can overflow. Normalize by a power of two
        // before summing, also covering rates made up entirely of subnormals.
        exponent = std::ilogb(largest);
        rate = {};
        for (const auto face : mesh.faces(cell))
            rate += std::scalbn(outgoing(face), -exponent);
    }
    return rate;
}

// With independent exponents for h, q, c and V, neither h*q nor c*V
// underflows in the sign test. FMA retains the residual of each product.
double reservation_margin(double h, const Sum& rate, int rate_exponent, double cap, double volume, int& exponent)
{
    int h_exponent, cap_exponent, volume_exponent;
    const double hm = std::frexp(h, &h_exponent);
    const double cm = std::frexp(cap, &cap_exponent);
    const double vm = std::frexp(volume, &volume_exponent);
    const auto [high, correction] = rate.components();
    int shift;
    const double rm = std::frexp(high, &shift);
    const int used_exponent = h_exponent + rate_exponent + shift;
    const int cap_volume_exponent = cap_exponent + volume_exponent;
    exponent = std::max(used_exponent, cap_volume_exponent);
    Sum margin;
    add_product(margin, std::scalbn(cm, cap_volume_exponent - exponent), vm);
    add_product(margin, -std::scalbn(hm, used_exponent - exponent), rm);
    if (correction != 0)
    {
        int correction_exponent;
        const double cm_rate = std::frexp(correction, &correction_exponent);
        const double h_scaled = std::scalbn(hm, h_exponent + rate_exponent + correction_exponent - exponent);
        // At an exact tie the correction decides even when its magnitude
        // is outside the binary64 range of the comparison.
        if (h_scaled * cm_rate == 0 && margin.value() == 0)
            return std::copysign(std::numeric_limits<double>::denorm_min(), -correction);
        add_product(margin, -h_scaled, cm_rate);
    }
    return margin.value();
}

double reservation_limit(const Sum& rate, int rate_exponent, double cap, double volume)
{
    int cap_exponent, volume_exponent, shift;
    const double cm = std::frexp(cap, &cap_exponent);
    const double vm = std::frexp(volume, &volume_exponent);
    const double rm = std::frexp(rate.value(), &shift);
    const double infinity = std::numeric_limits<double>::infinity();
    const double largest = std::numeric_limits<double>::max();
    double bound = std::min(largest, std::scalbn(cm * vm / rm, cap_exponent + volume_exponent - rate_exponent - shift));
    const auto fits = [&](double duration)
    {
        int exponent;
        return duration == 0 || reservation_margin(duration, rate, rate_exponent, cap, volume, exponent) >= 0;
    };
    while (!fits(bound))
        bound = std::nextafter(bound, 0.);
    // The rounded quotient can be on either side of the limit. Check the
    // successor too, including when the quotient itself is subnormal.
    while (bound < largest)
    {
        const double next = std::nextafter(bound, infinity);
        if (!fits(next))
            return bound;
        bound = next;
    }
    return infinity;
}

template<class Speeds, class Trace>
double reserve(const Mesh& mesh, const Speeds& speeds, const Trace& trace, size_t families, double cfl)
{
    double local_limit = std::numeric_limits<double>::infinity();
    for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        const double volume = trace(cell, BulkVolume);
        require(std::isfinite(volume) && volume > 0, "Invalid QBMM kinetic bulk volume.");
        for (size_t a = 0; a < families; ++a)
            for (size_t i = 0; i < nodes; ++i)
            {
                int exponent;
                const Sum rate = outgoing_rates(mesh, cell, speeds, a, i, exponent);
                require(std::isfinite(rate.value()), "Nonfinite QBMM kinetic outgoing rate.");
                if (rate.value() > 0)
                    local_limit = std::min(local_limit, reservation_limit(rate, exponent, cfl, volume));
            }
    }
    return local_limit;
}

double moved_atom_count(double h, double speed, double volume, double weight)
{
    return product({h, speed, weight}, volume, eps);
}

template<class Speeds, class Trace>
double verify_reservations(const Mesh& mesh, const Speeds& speeds, const Trace& trace, size_t families, double h,
    double cap, std::vector<double>& remainders)
{
    double local_maximum = 0;
    for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        const double volume = trace(cell, BulkVolume);
        for (size_t a = 0; a < families; ++a)
            for (size_t i = 0; i < nodes; ++i)
            {
                auto& retained = remainders[(c * families + a) * nodes + i];
                const size_t atom = a * trace_columns + FirstAtom + i * AtomColumns;
                const double weight = trace(cell, atom + Weight);
                retained = weight;
                int rate_exponent;
                const Sum rate = outgoing_rates(mesh, cell, speeds, a, i, rate_exponent);
                if (rate.value() == 0)
                    continue;
                int exponent, volume_exponent;
                const double margin = reservation_margin(h, rate, rate_exponent, cap, volume, exponent);
                const double vm = std::frexp(volume, &volume_exponent);
                const double remaining = std::scalbn(margin / vm, exponent - volume_exponent);
                // Evaluate the reported fraction directly when cap minus
                // remaining would lose most of its significant bits.
                double actual = cap - remaining;
                if (actual < .5 * cap)
                {
                    int h_exponent, shift;
                    const double hm = std::frexp(h, &h_exponent);
                    const double rm = std::frexp(rate.value(), &shift);
                    actual = std::scalbn(hm * rm / vm, h_exponent + rate_exponent + shift - volume_exponent);
                }
                // The constructive stock uses the represented allocations
                // exchanged with the receivers. Keep the physical cap and
                // the no-borrowing count check independent.
                Sum stock;
                stock += weight;
                if (margin >= 0)
                    for (const auto face : mesh.faces(cell))
                    {
                        const size_t side = mesh.owner_cell(face) == cell ? 0 : 1;
                        const double speed = active_speed(speeds(face, outgoing_column(a, side, i)), side);
                        stock += -moved_atom_count(h, speed, volume, weight);
                    }
                retained = stock.value();
                local_maximum = std::max(
                    local_maximum, margin < 0 || retained < 0
                                       ? std::nextafter(std::max(actual, cap), std::numeric_limits<double>::infinity())
                                       : actual);
            }
    }
    return local_maximum;
}

void fill_species_packet(const QbmmPopulationSchema& family, double scaled_mass, std::span<double> moles)
{
    // Use the family composition and the same roundoff budget as its owning packet API.
    constexpr double composition_tolerance = 64 * eps;
    const auto fractions = family.mass_fractions();
    const auto& species = family.catalog().species();
    for (size_t s = 0; s < moles.size(); ++s)
        moles[s] =
            product({scaled_mass, family.mass_scale_kg(), fractions[s]}, species[s].molarMass, composition_tolerance);
    const double recovered = family.scaled_mass_change(moles);
    require(qbmm_detail::close(recovered, scaled_mass, composition_tolerance),
        "The QBMM packet cannot represent its requested mass.");
}

double capillary_product(double multiplier, double value, const char* message)
{
    const double amount = multiplier * value;
    require(std::isfinite(amount) && (std::isnormal(amount) || multiplier == 0 || value == 0), message);
    return amount;
}

template<class Trace, class Speeds, class Packet>
void stage_packets(const Mesh& mesh, const StageGeometry& geometry, const Flow::Options& options,
    const std::vector<size_t>& phases, const Trace& trace, const Speeds& speeds, const Packet& packet,
    size_t packet_columns, std::vector<FaceInterval>& intervals, Accumulator& caloric, Accumulator& energy, double h,
    int pressure_shift, std::span<Accumulator> channels, std::span<double> moles)
{
    const double pressure_h = std::scalbn(h, pressure_shift);
    for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        const bool wall = mesh.is_geometry_exterior_face(face);
        const auto left = mesh.owner_cell(face);
        const auto right = wall ? left : mesh.opposite_or_periodic_neighbor_cell(face, left);
        const auto area = geometry.area_vector(face);
        for (size_t a = 0; a < phases.size(); ++a)
        {
            const auto& family = *options.qbmm_families[phases[a]];
            const bool capillary = qbmm_detail::active_capillary_family(options, phases[a]);
            const size_t base = a * trace_columns;
            auto& interval = intervals[f * phases.size() + a];
            for (size_t side = 0; side < sides; ++side)
            {
                const double sign = side == 0 ? 1. : -1.;
                const auto donor = side == 0 ? left : right;
                const auto rank = static_cast<size_t>(trace(donor, base + Rank));
                const size_t first = (a * sides + side) * packet_columns;
                std::ranges::fill(channels, Accumulator{});
                Sum capillary_volume, capillary_energy;
                for (size_t i = 0; !wall && i < rank; ++i)
                {
                    const auto atom = base + FirstAtom + i * AtomColumns;
                    const double speed = speeds(face, outgoing_column(a, side, i));
                    const double outward = active_speed(speed, side);
                    if (outward == 0 && speed != 0)
                        continue;
                    const double weight = trace(donor, atom + Weight), support = trace(donor, atom + Support);
                    const auto slip = trace_vector(trace, donor, atom + Slip);
                    const double volume = trace(donor, base + BulkVolume);
                    const double density = trace(donor, base + Density);
                    require(std::isfinite(volume) && volume > 0, "Invalid QBMM kinetic packet divisor.");
                    if (capillary)
                    {
                        const double occupied = weight * trace(donor, atom + NodeVolume);
                        require(std::isfinite(occupied) && occupied > 0,
                            "QBMM kinetic capillary atom occupied volume is not representable.");
                        const double fraction = qbmm_native_law_detail::kinetic_ratio(occupied, volume);
                        const double alpha = capillary_product((speed == 0 ? .5 : 1.) * fraction, h,
                            "QBMM kinetic capillary pressure coefficient is not representable.");
                        interval.theta += std::scalbn(alpha, pressure_shift);
                        for (size_t axis = 0; axis < dimensions; ++axis)
                        {
                            const double slip_volume = finite_rate(alpha * slip.component(axis) * area.component(axis),
                                "QBMM kinetic capillary slip volume is not representable.");
                            interval.slip += std::scalbn(slip_volume, pressure_shift);
                        }
                    }
                    else
                    {
                        require(std::isfinite(density) && density > 0, "Invalid QBMM kinetic packet divisor.");
                        const double scale = family.mass_scale_kg();
                        const double side_weight = speed == 0 ? .5 : 1.;
                        interval.theta.append(
                            product_terms({pressure_h, side_weight, weight, support, scale}, volume, eps, density));
                        for (size_t axis = 0; axis < dimensions; ++axis)
                            interval.slip.append(product_terms({pressure_h, side_weight, weight, support, scale,
                                                                   slip.component(axis), area.component(axis)},
                                volume, eps, density));
                    }
                    if (outward == 0)
                        continue;
                    const auto carrier = trace_vector(trace, donor, base + Carrier);
                    const double count = moved_atom_count(h, outward, volume, weight);
                    const double h1 = product({count, support}, 1., eps);
                    channels[H0] += count;
                    channels[H1] += h1;
                    channels[H2] += product({count, support, support}, 1., eps);
                    channels[H3] += product({count, support, support, support}, 1., eps);
                    fill_species_packet(family, h1, moles);
                    auto& momentum = interval.momentum[side];
                    for (size_t s = 0; s < moles.size(); ++s)
                        channels[FirstSpecies + s] += moles[s];
                    const auto material = material_mass_terms(moles, family.catalog());
                    auto [mass, correction] = material.components();
                    require(std::isfinite(material.value()) && material.value() > 0,
                        "QBMM kinetic atom count and material transfer disagree.");
                    momentum[Mass] += sign * mass;
                    momentum[Mass] += sign * correction;
                    if (capillary)
                    {
                        const double energy_packet = capillary_product(count, trace(donor, atom + NodeEnergy),
                            "QBMM kinetic capillary energy packet is not representable.");
                        capillary_energy += energy_packet;
                        energy += std::abs(energy_packet);
                        capillary_volume += capillary_product(count, trace(donor, atom + NodeVolume),
                            "QBMM kinetic capillary volume packet is not representable.");
                        caloric += capillary_product(count, trace(donor, atom + NodeCaloric),
                            "QBMM kinetic capillary caloric packet is not representable.");
                    }
                    else
                    {
                        const double donor_mass = trace(donor, base + MaterialMass);
                        require(std::isfinite(donor_mass) && donor_mass > 0, "Invalid QBMM kinetic packet divisor.");
                        const double donor_energy = trace(donor, base + Energy);
                        auto energy_packet = product_terms({donor_energy, mass}, donor_mass, eps);
                        energy_packet += donor_energy * (correction / donor_mass);
                        channels[U].append(energy_packet);
                        const double energy_sign = std::copysign(1., donor_energy);
                        for (const double part : energy_packet.components())
                            energy += energy_sign * part;
                        channels[W].append(product_terms({mass}, density, eps));
                        channels[W] += correction / density;
                        caloric.append(product_terms({mass, trace(donor, base + CaloricSpecific)}, 1., eps));
                        caloric += correction * trace(donor, base + CaloricSpecific);
                    }
                    for (size_t axis = 0; axis < dimensions; ++axis)
                    {
                        const double carrier_velocity = sign * carrier.component(axis);
                        const double slip_velocity = sign * slip.component(axis);
                        add_product(momentum[CarrierMomentum + axis], mass, carrier_velocity);
                        add_product(momentum[CarrierMomentum + axis], correction, carrier_velocity);
                        add_product(momentum[DriftMomentum + axis], mass, slip_velocity);
                        add_product(momentum[DriftMomentum + axis], correction, slip_velocity);
                    }
                }
                if (capillary)
                {
                    channels[U].append(capillary_energy);
                    channels[W].append(capillary_volume);
                }
                for (size_t q = 0; q < packet_columns; ++q)
                {
                    const double amount = represented(channels[q]);
                    packet(face, first + q) = amount;
                    interval.direction[side][q] += sign * amount;
                }
            }
        }
    }
}

void compare(double actual, const Accumulator& constructive)
{
    auto defect = constructive;
    defect += -actual;
    const double scale = std::max(actual, constructive.value());
    const double magnitude = scale > 0 ? actual / scale + constructive.value() / scale : 0.;
    const double normalized = scale > 0 ? defect.value() / scale : defect.value();
    require(relative_difference(normalized, magnitude) <= 2 * qbmm_reconstruction_tolerance,
        "QBMM kinetic canonical endpoint disagrees with the constructive measure.");
}

double updated_amount(double before, const Accumulator& incoming, const Accumulator& outgoing, const Accumulator& net,
    bool depleted, bool nonnegative, double tolerance, double& maximum_residual)
{
    auto result = net;
    result += before;
    // A completely exhausted reconstructed measure can differ from the stored
    // donor by its inversion/product roundoff. Check that discrepancy against
    // the donor before adopting the incoming measure, including exact vacuum.
    if (depleted)
    {
        auto remainder = outgoing;
        remainder += -before;
        const double debit = outgoing.value();
        const double scale = std::max(std::abs(before), std::abs(debit));
        const double donor = scale > 0 ? std::abs(before) / scale + std::abs(debit) / scale : 0.;
        const double normalized = scale > 0 ? remainder.value() / scale : remainder.value();
        require(relative_difference(normalized, donor) <= 2 * qbmm_reconstruction_tolerance,
            "QBMM kinetic complete evacuation disagrees with the authoritative stock.");
    }
    else
        require(!nonnegative || result.value() >= 0, "QBMM kinetic withdrawal exceeds its canonical stock.");
    const double actual = represented(depleted ? incoming : result);
    if (actual == before && before != 0)
    {
        const bool withdrawal = before > 0 ? net.value() < 0 : net.value() > 0;
        require(!withdrawal, "QBMM kinetic net transfer is too small to update its authoritative stock.");
    }
    auto defect = result;
    defect += -actual;
    const double credit = incoming.value(), debit = outgoing.value();
    const double scale = std::max({std::abs(before), std::abs(actual), std::abs(credit), std::abs(debit)});
    const double magnitude = scale > 0 ? std::abs(before / scale) + std::abs(actual / scale) +
                                             std::abs(credit / scale) + std::abs(debit / scale)
                                       : 0.;
    const double normalized = scale > 0 ? defect.value() / scale : defect.value();
    const double residual = relative_difference(normalized, magnitude) / tolerance;
    require(residual <= 1, "QBMM kinetic component fails its canonical cell/face balance.");
    maximum_residual = std::max(maximum_residual, residual);
    return actual;
}

template<class Trace, class Packet>
void apply_packets(const Mesh& mesh, const Flow::Options& options, Flow::State& candidate,
    const std::vector<size_t>& phases, const Trace& trace, const Packet& packet, size_t packet_columns,
    const std::vector<double>& remainders, std::vector<CellInterval>& intervals, TransportResult& result,
    std::array<std::vector<Accumulator>, 3>& channels)
{
    auto& [incoming, outgoing, net] = channels;
    for (size_t c = 0; c < candidate.cells.size(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        auto& stock = candidate.cells[c];
        for (size_t a = 0; a < phases.size(); ++a)
        {
            const auto phase = phases[a];
            const auto& family = *options.qbmm_families[phase];
            const auto rank = static_cast<size_t>(trace(cell, a * trace_columns + Rank));
            for (auto& channel : channels)
                std::ranges::fill(channel, Accumulator{});
            for (const auto face : mesh.faces(cell))
            {
                const size_t side = mesh.owner_cell(face) == cell ? 0 : 1;
                const size_t out = (a * sides + side) * packet_columns;
                const size_t in = (a * sides + 1 - side) * packet_columns;
                for (size_t q = 0; q < packet_columns; ++q)
                {
                    const double credit = packet(face, in + q);
                    const double debit = packet(face, out + q);
                    incoming[q] += credit;
                    outgoing[q] += debit;
                    net[q] += credit;
                    net[q] += -debit;
                }
            }
            if (incoming[H0].value() == 0 && outgoing[H0].value() == 0)
                continue;
            std::array<Accumulator, 4> constructive;
            bool exhausted = rank > 0;
            for (size_t i = 0; i < rank; ++i)
            {
                const auto remainder = remainders[(c * phases.size() + a) * nodes + i];
                require(remainder >= 0, "QBMM kinetic constructive donor remainder is negative.");
                exhausted &= remainder == 0;
                const size_t atom = a * trace_columns + FirstAtom + i * AtomColumns;
                const double support = trace(cell, atom + Support);
                constructive[H0] += remainder;
                constructive[H1].append(product_terms({remainder, support}));
                constructive[H2].append(product_terms({remainder, support, support}));
                constructive[H3].append(product_terms({remainder, support, support, support}));
            }
            for (size_t k = 0; k < constructive.size(); ++k)
                constructive[k].append(incoming[k]);
            const auto before =
                qbmm_cell_moments(family, qbmm_native_law_detail::kinetic_cell_view(family, stock, phase));
            auto& shape = *stock.qbmm_shape[phase];
            auto& thermal = stock.phases[phase];
            const double tolerance = options.conservation_relative_tolerance;
            const auto update = [&](size_t channel, double before_amount, bool nonnegative, double& residual)
            {
                return updated_amount(before_amount, incoming[channel], outgoing[channel], net[channel], exhausted,
                    nonnegative, tolerance, residual);
            };
            *stock.phase_numbers[phase] = update(H0, before[0], true, result.maximum_population_residual);
            shape.H2 = update(H2, before[2], true, result.maximum_shape_residual);
            shape.H3 = update(H3, before[3], true, result.maximum_shape_residual);
            thermal.internal_energy = update(U, thermal.internal_energy, false, result.maximum_energy_residual);
            for (size_t s = 0; s < thermal.moles.size(); ++s)
                thermal.moles[s] = update(FirstSpecies + s, thermal.moles[s], true, result.maximum_species_residual);
            const auto after =
                qbmm_cell_moments(family, qbmm_native_law_detail::kinetic_cell_view(family, stock, phase));
            for (size_t k = 0; k < constructive.size(); ++k)
                compare(after[k], constructive[k]);
            const auto quadrature = invert_qbmm_moments(after);
            if (!quadrature.valid())
                throw std::invalid_argument(
                    std::string("QBMM kinetic compression failed at the represented endpoint (") +
                    qbmm_inversion_status_name(quadrature.status) + ").");
            auto& interval = intervals[c * phases.size() + a];
            interval.work_volume.append(net[W]);
            if (qbmm_detail::active_capillary_family(options, phase) && *stock.phase_numbers[phase] > 0)
                require(interval.work_volume.value() >= 0,
                    "QBMM kinetic capillary work volume is inconsistent with the transported stock.");
            interval.gross_volume.append(incoming[W]);
            interval.gross_volume.append(outgoing[W]);
        }
    }
}

} // namespace

TransportResult transport(const SP<const Flow::Mesh>& grid, const Flow::Options& options, const Flow::State& accepted,
    const Flow::State& thermodynamic_guess, Flow::State& candidate, const Flow::Traits::scalar_face_type& carrier_flux,
    const std::vector<std::vector<double>>& accepted_material_volumes, double dt, size_t corrector,
    const PlanarTransportGeometry* planar)
{
    const auto& mesh = *grid;
    const auto owned_cells = mesh.owned_cell_map(), overlap_cells = mesh.overlap_cell_map();
    const auto owned_faces = mesh.owned_face_map(), overlap_faces = mesh.overlap_face_map();
    const auto& comm = *owned_cells->getComm();
    const size_t nphase = options.qbmm_families.size(), nc = mesh.num_owned_cells(), nf = mesh.num_owned_faces();
    std::vector<size_t> phases;
    size_t packet_columns = 0;
    TransportResult result;
    TraceScratch trace_scratch;
    std::vector<LawTrace> laws;
    std::vector<double> remainders;
    std::vector<FaceInterval> faces;
    std::vector<CellInterval> cells;
    std::vector<Accumulator> face_channels;
    std::vector<double> species_packet;
    std::array<std::vector<Accumulator>, 3> cell_channels;
    Accumulator caloric, energy;
    const double cap = options.qbmm_model.kinetic_cfl;
    const int max_substeps = options.qbmm_model.maximum_kinetic_substeps;
    const bool axial = qbmm_detail::uses_axial_kinetic_transport(options, mesh);
    std::vector<UnresolvedOffset> unresolved;
    collective_detail::require_uniform_value(mesh, int(planar != nullptr), "QBMM kinetic planar transport selection");
    if (planar)
        planar->ale.validate(mesh, dt);
    collective_detail::collective_local_validation(mesh, "QBMM kinetic transport setup",
        [&]
        {
            require(accepted.cells.size() == nc && candidate.cells.size() == nc &&
                        thermodynamic_guess.cells.size() == nc && accepted_material_volumes.size() == nc,
                "QBMM kinetic owned-cell layout differs.");
            require(std::isfinite(dt) && dt > 0 && std::isfinite(cap) && cap > 0 && cap <= 1 && max_substeps > 0,
                "Invalid QBMM kinetic interval or CFL policy.");
            if (axial || planar)
                qbmm_detail::validate_capability(options, mesh, planar != nullptr, {}, false);
            if (planar)
            {
                require(planar->old_faces.size() == mesh.num_faces() && planar->old_cell_centers.size() == nc,
                    "QBMM kinetic planar accepted geometry layout differs.");
                const auto finite = [](const Mesh::Vec3& value)
                { return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z); };
                require(std::ranges::all_of(planar->old_cell_centers, finite) &&
                            std::ranges::all_of(planar->old_faces,
                                [&](const auto& face)
                                {
                                    return finite(face.owner_to_neighbor) && finite(face.owner_to_face) &&
                                           finite(face.neighbor_to_face) && finite(face.area_vector);
                                }),
                    "QBMM kinetic planar accepted geometry is nonfinite.");
                for (size_t f = 0; f < nf; ++f)
                {
                    const auto face = static_cast<LO>(f);
                    const double phi = carrier_flux.local_value(face);
                    const double sweep = planar->ale.face_mesh_fluxes()[f];
                    require(std::isfinite(phi - sweep), "QBMM kinetic relative carrier flux is nonfinite.");
                    require(!mesh.is_geometry_exterior_face(face) || (mesh.is_boundary_face(face) && phi == sweep),
                        "QBMM kinetic planar transport requires impermeable physical walls.");
                }
            }
            else if (axial)
                unresolved = unresolved_offsets(mesh, StageGeometry(mesh, nullptr, dt, dt));
            for (size_t p = 0; p < nphase; ++p)
                if (options.qbmm_families[p])
                {
                    phases.push_back(p);
                    packet_columns = FirstSpecies + options.qbmm_families[p]->catalog().species().size();
                }
            require(!phases.empty(), "QBMM kinetic mode has no bound phase.");
            result.owned_flux.resize(nphase);
            result.advected_material_volumes = accepted_material_volumes;
            result.integrated_faces.resize(nf);
            faces.resize(nf * phases.size());
            cells.resize(nc * phases.size());
            laws.resize(nc * phases.size());
            remainders.resize(nc * phases.size() * nodes);
            trace_scratch.thermal.resize(nphase);
            trace_scratch.volumes.resize(nphase);
            if (qbmm_detail::active_capillarity(options))
                trace_scratch.capillary.resize(nphase);
            if (nc != 0)
            {
                trace_scratch.donor = thermodynamic_guess.cells.front();
                size_t maximum_species = 0;
                for (const auto& phase : trace_scratch.donor.phases)
                    maximum_species = std::max(maximum_species, phase.moles.size());
                trace_scratch.composition.reserve(maximum_species);
            }
            face_channels.resize(packet_columns);
            species_packet.resize(packet_columns - FirstSpecies);
            for (auto& channel : cell_channels)
                channel.resize(packet_columns);
            for (const auto p : phases)
            {
                require(options.qbmm_families[p]->catalog().species().size() == species_packet.size(),
                    "QBMM kinetic family catalog sizes differ.");
                result.owned_flux[p].resize(nf);
            }
            for (auto& face : faces)
                for (auto& direction : face.direction)
                    direction.resize(packet_columns);
            for (size_t c = 0; c < nc; ++c)
            {
                require(thermodynamic_guess.cells[c].phases.size() == nphase &&
                            accepted_material_volumes[c].size() == nphase,
                    "QBMM kinetic phase or material-volume layout differs.");
                for (size_t a = 0; a < phases.size(); ++a)
                {
                    const double volume = accepted_material_volumes[c][phases[a]];
                    require(std::isfinite(volume) && volume >= 0, "Invalid QBMM kinetic accepted material volume.");
                    auto& cell = cells[c * phases.size() + a];
                    cell.work_volume += volume;
                    cell.gross_volume += volume;
                }
            }
        });
    // The imports below are private to this invocation, tied to these maps,
    // this immutable family/catalog order, and the synchronized substep loop.
    collective_detail::require_uniform_value(mesh, corrector, "QBMM kinetic corrector index");
    collective_detail::require_uniform_value(mesh, dt, "QBMM kinetic requested interval");
    // A short interval can have a representable pressure rate even when
    // multiplying it by the duration would erase the integrated coefficient.
    const int pressure_shift = std::max(0, -std::ilogb(dt) - 1);
    collective_detail::require_uniform_value(mesh, cap, "QBMM kinetic CFL cap");
    collective_detail::require_uniform_value(mesh, max_substeps, "QBMM kinetic substep cap");
    collective_detail::require_uniform_value(mesh, phases.size(), "QBMM kinetic family count");
    for (const auto phase : phases)
    {
        const auto& family = *options.qbmm_families[phase];
        collective_detail::require_uniform_value(mesh, phase, "QBMM kinetic phase index");
        collective_detail::require_uniform_value(mesh, family.fingerprint(), "QBMM kinetic family fingerprint");
        collective_detail::require_uniform_value(
            mesh, int(qbmm_detail::active_capillary_family(options, phase)), "QBMM kinetic capillary family selection");
        collective_detail::require_uniform_value(
            mesh, family.catalog().fingerprint(), "QBMM kinetic catalog fingerprint");
    }
    const Import cell_import(owned_cells, overlap_cells), face_import(owned_faces, overlap_faces);
    std::optional<Overlap> traces, speeds, packets;
    collective_detail::collective_local_validation(mesh, "QBMM kinetic owner/ghost buffers",
        [&]
        {
            traces.emplace(cell_import, owned_cells, overlap_cells, phases.size() * trace_columns);
            speeds.emplace(face_import, owned_faces, overlap_faces, phases.size() * sides * nodes);
            packets.emplace(face_import, owned_faces, overlap_faces, phases.size() * sides * packet_columns);
        });

    const auto maximum = [&](double value)
    {
        double global = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &value, &global);
        return global;
    };
    double remaining = dt;
    while (remaining > 0)
    {
        if (result.substeps >= max_substeps)
            throw std::runtime_error("QBMM kinetic transport exhausted its subcycle cap.");
        const StageGeometry geometry(mesh, planar, dt, remaining);
        collective_detail::collective_local_validation(mesh, "QBMM kinetic owned donor laws and caloric traces",
            [&]
            {
                stage_traces(mesh, geometry, options, accepted, thermodynamic_guess, candidate, phases, traces->write(),
                    laws, trace_scratch);
            });
        traces->synchronize();
        const auto trace = traces->read();
        collective_detail::collective_local_validation(mesh, "QBMM kinetic canonical face speeds",
            [&] { stage_speeds(mesh, geometry, carrier_flux, trace, speeds->write(), phases.size()); });
        speeds->synchronize();
        const auto speed = speeds->read();
        double local_limit = std::numeric_limits<double>::infinity();
        collective_detail::collective_local_validation(mesh, "QBMM kinetic all-face owner reserved rates",
            [&]
            {
                if (planar && axial)
                    unresolved = unresolved_offsets(mesh, geometry);
                for (const auto& offset : unresolved)
                    for (size_t a = 0; a < phases.size(); ++a)
                        for (size_t i = 0; i < nodes; ++i)
                            require(
                                active_speed(speed(offset.face, outgoing_column(a, offset.side, i)), offset.side) == 0.,
                                "QBMM kinetic one-ring geometry cannot reproduce this outgoing face offset.");
                local_limit = reserve(mesh, speed, trace, phases.size(), cap);
            });
        // The minimum of cap / max_local(sum |q| / V) is the same limit as
        // the global maximum outgoing rate. Reducing the reciprocal bound
        // keeps an otherwise representable duration when q/V overflows.
        double limit = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &local_limit, &limit);
        double h = std::min(remaining, limit);
        for (;;)
        {
            h = exact_interval_substep(remaining, h);
            require(h > 0 && (h == remaining || remaining - h < remaining),
                "QBMM kinetic subcycle has no representable time progress.");
            double local_cfl = 0;
            collective_detail::collective_local_validation(mesh, "QBMM kinetic fractions actually used",
                [&] { local_cfl = verify_reservations(mesh, speed, trace, phases.size(), h, cap, remainders); });
            const double used = maximum(local_cfl);
            if (used <= cap)
            {
                result.maximum_cfl = std::max(result.maximum_cfl, used);
                break;
            }
            h = std::nextafter(h, 0.);
        }
        collective_detail::collective_local_validation(mesh, "QBMM kinetic per-atom interval applicability",
            [&]
            {
                for (size_t c = 0; c < nc; ++c)
                    for (size_t a = 0; a < phases.size(); ++a)
                    {
                        const auto phase = phases[a];
                        auto& law = laws[c * phases.size() + a];
                        qbmm_native_law_detail::validate_node_slip_interval(
                            options, phase, law.closure, h, &law.observations);
                        const auto cell = static_cast<LO>(c);
                        for (size_t i = 0; i < law.closure.active_atoms; ++i)
                        {
                            const auto atom = a * trace_columns + FirstAtom + i * AtomColumns;
                            const double mass_kg = product(
                                {trace(cell, atom + Support), options.qbmm_families[phase]->mass_scale_kg()}, 1., eps);
                            result.law_receipts.push_back(
                                {mesh.cell_geometry_global_id(cell), phase, static_cast<size_t>(result.substeps), i, h,
                                    mass_kg, law.closure.node_velocities[i], law.observations[i]});
                        }
                    }
                result.substep_durations.push_back(h);
            });
        collective_detail::collective_local_validation(mesh, "QBMM kinetic canonical directional packets",
            [&]
            {
                stage_packets(mesh, geometry, options, phases, trace, speed, packets->write(), packet_columns, faces,
                    caloric, energy, h, pressure_shift, face_channels, species_packet);
            });
        packets->synchronize();
        collective_detail::collective_local_validation(mesh, "QBMM kinetic constructive compression and balances",
            [&]
            {
                apply_packets(mesh, options, candidate, phases, trace, packets->read(), packet_columns, remainders,
                    cells, result, cell_channels);
            });
        ++result.substeps;
        remaining -= h;
    }
    collective_detail::collective_local_validation(mesh, "QBMM kinetic interval receipts and work volumes",
        [&]
        {
            Accumulator covered;
            covered += dt;
            for (const auto h : result.substep_durations)
                covered += -h;
            require(covered.value() == 0, "QBMM kinetic substeps do not cover the requested interval exactly.");
            for (size_t c = 0; c < nc; ++c)
                for (size_t a = 0; a < phases.size(); ++a)
                {
                    const auto phase = phases[a];
                    const auto& cell = cells[c * phases.size() + a];
                    const auto& phase_state = candidate.cells[c].phases[phase];
                    if (*candidate.cells[c].phase_numbers[phase] == 0)
                    {
                        const bool consistent_volume =
                            relative_difference(cell.work_volume.value(), cell.gross_volume.value()) <=
                            2 * qbmm_reconstruction_tolerance;
                        require(phase_state.internal_energy == 0 && consistent_volume,
                            "Locally empty kinetic phase has inconsistent canonical energy/work-volume packets.");
                        result.advected_material_volumes[c][phase] = 0;
                    }
                    else
                        result.advected_material_volumes[c][phase] = represented(cell.work_volume);
                }
            for (size_t f = 0; f < nf; ++f)
            {
                const auto face = static_cast<LO>(f);
                // The physical slip coefficient excludes mesh motion. The pressure split is
                // anchored at the same carrier-relative rate used by the mixture projection.
                const double carrier =
                    carrier_flux.local_value(face) - (planar ? planar->ale.face_mesh_fluxes()[f] : 0.);
                std::array<Accumulator, sides> mass;
                std::array<Accumulator, dimensions> drift;
                Accumulator theta, slip, material_volume;
                for (size_t a = 0; a < phases.size(); ++a)
                {
                    const auto& interval = faces[f * phases.size() + a];
                    theta.append(interval.theta);
                    slip.append(interval.slip);
                    for (size_t side = 0; side < sides; ++side)
                    {
                        material_volume.append(interval.direction[side][W]);
                        mass[side].append(interval.momentum[side][Mass]);
                        for (size_t axis = 0; axis < dimensions; ++axis)
                            drift[axis].append(interval.momentum[side][DriftMomentum + axis]);
                    }
                    result.owned_flux[phases[a]][f] = face_receipt(interval, dt, carrier, pressure_shift);
                }
                auto net_mass = mass[0];
                net_mass.append(mass[1]);
                auto& momentum = result.integrated_faces[f];
                momentum.forward_mass = rounded_rate(mass[0]);
                momentum.backward_mass = -rounded_rate(mass[1]);
                momentum.net_mass = rounded_rate(net_mass);
                momentum.theta = std::scalbn(rounded_rate(theta), -pressure_shift);
                momentum.slip = std::scalbn(rounded_rate(slip), -pressure_shift);
                momentum.material_volume = rounded_rate(material_volume);
                for (size_t axis = 0; axis < dimensions; ++axis)
                    momentum.drift[axis] = rounded_rate(drift[axis]);
            }
            result.local_caloric_transport_magnitude = represented(caloric);
            result.local_energy_transport_magnitude = represented(energy);
        });
    validate_closed_balances(
        mesh, options, accepted, candidate, phases, packet_columns, accepted_material_volumes, result);
    result.maximum_species_residual = maximum(result.maximum_species_residual);
    result.maximum_population_residual = maximum(result.maximum_population_residual);
    result.maximum_shape_residual = maximum(result.maximum_shape_residual);
    result.maximum_energy_residual = maximum(result.maximum_energy_residual);
    return result;
}
} // namespace SimpleFluid::Reacting::qbmm_kinetic_detail
