/** @file LowMachSourceStage.hh
 * @brief Private local source validation and reference-safe fixed-point residuals.
 */
#pragma once
#include "solvers/LowMachMixtureSolver.hh"
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/details/LowMachFourierScale.hh"
#include "utils/Require.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace SimpleFluid::Reacting::source_stage_detail
{
using Flow = LowMachMixtureSolver;
using ::SimpleFluid::require;
/** Use the endpoint operands only so large turnover cannot hide a lost small stock. */
SIMPLEFLUID_SOLVERS_LOCAL inline void validate_source_endpoint(double transported, double packet, double actual)
{
    require(
        std::isfinite(transported) && transported >= 0 && std::isfinite(packet) && std::isfinite(actual) && actual >= 0,
        "Nonfinite or negative source endpoint input.");
    SimpleFluid::detail::CompensatedSum<double> replay;
    replay += transported;
    replay += packet;
    const auto recovered = replay.value();
    const auto endpoint = static_cast<double>(actual);
    auto error = replay;
    error += -endpoint;
    constexpr double eps = std::numeric_limits<double>::epsilon();
    const auto bound = 64 * eps * std::abs(recovered) + 64 * eps * std::abs(endpoint);
    require(std::isfinite(recovered) && recovered >= 0 && (recovered == 0) == (actual == 0) &&
                std::isfinite(error.value()) && std::isfinite(bound) && std::abs(error.value()) <= bound,
        "Rounded source packet cannot replay its actual sequential endpoint.");
}
/** Check the binary64 net projection of an independently replayed material endpoint. */
SIMPLEFLUID_SOLVERS_LOCAL inline void validate_source_projection(double transported, double packet, double endpoint)
{
    SimpleFluid::detail::CompensatedSum<double> error;
    error += transported;
    error += packet;
    error += -static_cast<double>(endpoint);
    const auto bound = 64 * std::numeric_limits<double>::epsilon() *
                       std::max({std::abs(transported), std::abs(packet), std::abs(endpoint)});
    require(std::isfinite(transported) && transported >= 0 && std::isfinite(packet) && std::isfinite(endpoint) &&
                endpoint >= 0 && std::abs(error.value()) <= bound,
        "Rounded source packet differs from the authoritative material endpoint.");
}
SIMPLEFLUID_SOLVERS_LOCAL inline double mass(std::span<const double> moles, const SpeciesCatalog& catalog)
{
    detail::CompensatedSum<double> total;
    for (size_t s = 0; s < moles.size(); ++s)
        detail::binary64::append_product(total, moles[s], catalog.species()[s].molarMass);
    return total.value();
}
SIMPLEFLUID_SOLVERS_LOCAL inline double normalized(double difference, double scale, double tolerance)
{
    if (difference == 0)
        return 0;
    if (!(scale > 0) || !std::isfinite(scale) || !std::isfinite(difference))
        return std::numeric_limits<double>::infinity();
    return static_cast<double>(std::abs(difference) / scale / tolerance);
}
SIMPLEFLUID_SOLVERS_LOCAL inline double species_packet(
    std::span<const Flow::CellSources> cells, size_t c, size_t a, size_t s)
{
    return cells.empty() || cells[c].species_moles.empty() ? 0 : cells[c].species_moles[a][s];
}
SIMPLEFLUID_SOLVERS_LOCAL inline double energy_packet(std::span<const Flow::CellSources> cells, size_t c, size_t a)
{
    return cells.empty() || cells[c].internal_energy.empty() ? 0 : cells[c].internal_energy[a];
}
SIMPLEFLUID_SOLVERS_LOCAL inline void validate_packets(
    std::span<const Flow::CellSources> sources, size_t cells, size_t phases, size_t species)
{
    require(sources.empty() || sources.size() == cells, "Source stage returned a different owned-cell layout.");
    for (const auto& source : sources)
    {
        require((source.species_moles.empty() || source.species_moles.size() == phases) &&
                    (source.internal_energy.empty() || source.internal_energy.size() == phases),
            "Source stage changed phase layout.");
        for (const auto& phase : source.species_moles)
        {
            require(phase.size() == species, "Source stage changed species layout.");
            for (const double value : phase)
                require(std::isfinite(value), "Nonfinite source-stage molar packet.");
        }
        for (const double value : source.internal_energy)
            require(std::isfinite(value), "Nonfinite source-stage energy packet.");
        for (size_t axis = 0; axis < 3; ++axis)
            require(std::isfinite(source.momentum.component(axis)), "Nonfinite source-stage impulse.");
    }
}
SIMPLEFLUID_SOLVERS_LOCAL inline void validate_events(const std::vector<std::vector<double>>& events, size_t cells)
{
    require(events.empty() || events.size() == cells, "Source stage returned a different gross-event cell layout.");
    for (const auto& cell : events)
        for (const double value : cell)
            require(std::isfinite(value) && value >= 0, "Gross source events must be finite and nonnegative.");
}
SIMPLEFLUID_SOLVERS_LOCAL inline void validate_event_shape(
    const std::vector<std::vector<double>>& current, const std::vector<std::vector<double>>& previous)
{
    require(current.size() == previous.size(), "Source stage changed its gross-event layout.");
    for (size_t c = 0; c < current.size(); ++c)
        require(current[c].size() == previous[c].size(), "Source stage changed its gross-event dimensions.");
}
SIMPLEFLUID_SOLVERS_LOCAL inline void validate_fourier_face(const Flow::FourierFaceResolution& face)
{
    require(std::isfinite(face.energy) && std::isfinite(face.decrease) && face.decrease >= 0 &&
                std::isfinite(face.increase) && face.increase >= 0,
        "Fourier packet and temperature resolution must be finite, with nonnegative bounds.");
    const fourier_thermal_detail::HeatScale scale{face.thermal_scale, face.thermal_scale_exponent};
    require(scale.valid() && (scale.value > 0. || face.energy == 0.), "Invalid Fourier thermal comparison scale.");
}

SIMPLEFLUID_SOLVERS_LOCAL inline void validate_fourier_resolution(
    const Flow::FourierGrossResolutions& resolution, const std::vector<std::vector<double>>& events)
{
    require(resolution.empty() || resolution.size() == events.size(), "Fourier gross resolution rows differ.");
    for (size_t c = 0; c < resolution.size(); ++c)
    {
        size_t first_available = 0;
        for (const auto& stage : resolution[c])
        {
            const auto channel = stage.positive_channel();
            require(channel >= first_available && channel < events[c].size() && events[c].size() - channel >= 2,
                "Fourier gross resolution channel pair is invalid or overlaps.");
            first_available = channel + 2;
            std::array<SimpleFluid::detail::CompensatedSum<double>, 2> gross;
            const auto faces = stage.faces();
            for (size_t i = 0; i < faces.size(); ++i)
            {
                const auto& face = faces[i];
                require(i == 0 || faces[i - 1].geometry_identity < face.geometry_identity,
                    "Fourier resolution faces must have unique ordered canonical identities.");
                validate_fourier_face(face);
                gross[face.energy < 0 ? 1 : 0] += std::abs(static_cast<double>(face.energy));
            }
            for (size_t sign = 0; sign < gross.size(); ++sign)
                require(static_cast<double>(gross[sign].value()) == events[c][channel + sign],
                    "Fourier face resolution packets must reproduce the exact directional gross totals.");
        }
    }
}

SIMPLEFLUID_SOLVERS_LOCAL inline std::array<double, 2> fourier_temperature_bounds(double owner, double neighbor,
    double conductance, double owner_resolution = 0., double neighbor_resolution = 0., double step = 1.)
{
    const auto spacing = [](double temperature)
    {
        const double below = temperature - std::nextafter(temperature, 0.);
        const double above = std::nextafter(temperature, std::numeric_limits<double>::infinity());
        return std::array{below, std::isfinite(above) ? above - temperature : below};
    };
    const auto [owner_down, owner_up] = spacing(owner);
    const auto [neighbor_down, neighbor_up] = spacing(neighbor);
    if (!(std::isfinite(conductance) && conductance > 0 && std::isfinite(step) && step > 0))
        return {};
    int conductance_exponent, step_exponent;
    const double g = std::frexp(conductance, &conductance_exponent);
    const double h = std::frexp(step, &step_exponent);
    const auto bound = [&](double owner_spacing, double neighbor_spacing)
    {
        const double largest = std::max({owner_spacing, neighbor_spacing, owner_resolution, neighbor_resolution});
        if (!(largest > 0) || !std::isfinite(largest))
            return 0.;
        const int shift = std::ilogb(largest);
        detail::CompensatedSum<double> uncertainty;
        for (const double spacing : {owner_spacing, neighbor_spacing})
            uncertainty.append(detail::binary64::product_terms({g, h, std::scalbn(spacing, -shift - 1)}));
        for (const double resolution : {owner_resolution, neighbor_resolution})
            uncertainty.append(detail::binary64::product_terms({g, h, std::scalbn(resolution, -shift)}));

        const int exponent = shift + conductance_exponent + step_exponent;
        const double value = std::scalbn(uncertainty.value(), exponent);
        // Subnormal uncertainty grants no allowance, including a value just
        // below the normal range that rounds to the smallest normal.
        if (!(value > std::numeric_limits<double>::min()) || !std::isfinite(value))
            return 0.;
        uncertainty += -std::scalbn(value, -exponent);
        const double result =
            uncertainty.value() > 0 ? std::nextafter(value, std::numeric_limits<double>::infinity()) : value;
        return std::isfinite(result) ? result : 0.;
    };
    // Owner minus neighbor extends to their facing midpoints.
    return {bound(owner_down, neighbor_up), bound(owner_up, neighbor_down)};
}

struct ResidualMaximum
{
    double residual = 0;
    std::optional<Flow::GrossResidualWitness> winner;

    void include(double value, const Flow::GrossResidualWitness& candidate)
    {
        const auto key = [](const Flow::GrossResidualWitness& value)
        {
            return std::tie(value.geometry_cell, value.channel_metadata.stage, value.channel_metadata.stage_index,
                value.channel, value.geometry_face);
        };
        if (!winner || value > residual || (value == residual && key(candidate) < key(*winner)))
        {
            winner = candidate;
            residual = value;
        }
    }
};

struct FourierComparison : ResidualMaximum
{
    double fourier_uncertainty = 0;
};

SIMPLEFLUID_SOLVERS_LOCAL inline FourierComparison fourier_face_error(
    std::span<const Flow::FourierFaceResolution> current, std::span<const Flow::FourierFaceResolution> previous,
    double tolerance, Flow::Pack::global_ordinal_type cell = {}, size_t stage = 0, size_t channel = 0)
{
    require(current.size() == previous.size(), "Fourier resolution face count changed between correctors.");
    FourierComparison maximum;
    for (size_t i = 0; i < current.size(); ++i)
    {
        const auto& now = current[i];
        const auto& old = previous[i];
        require(now.geometry_identity == old.geometry_identity, "Fourier resolution canonical face changed.");
        const auto direction = [](double packet) { return (packet > 0) - (packet < 0); };
        using fourier_thermal_detail::HeatScale;
        const auto reference = std::max(HeatScale{now.thermal_scale, now.thermal_scale_exponent},
            HeatScale{old.thermal_scale, old.thermal_scale_exponent});
        // Two insulated sides have no participating contact. A switch in
        // either direction still compares against the conducting scale.
        if (reference.value == 0. && now.energy == 0. && old.energy == 0.)
            continue;
        const Flow::GrossResidualWitness witness{.geometry_cell = cell,
            .geometry_face = now.geometry_identity,
            .fourier_stage = stage,
            .channel_metadata = {Flow::GrossResidualStage::FaceTransport, stage, std::nullopt},
            .channel = channel,
            .current_direction = direction(now.energy),
            .previous_direction = direction(old.energy),
            .current_packet = now.energy,
            .previous_packet = old.energy,
            .scale = reference.value,
            .relative_tolerance = tolerance,
            .current_decrease = now.decrease,
            .current_increase = now.increase,
            .previous_decrease = old.decrease,
            .previous_increase = old.increase,
            .scale_exponent = reference.exponent};
        if (now.energy == old.energy)
        {
            maximum.include(0, witness);
            continue;
        }
        const auto& greater = now.energy > old.energy ? now : old;
        const auto& lesser = now.energy > old.energy ? old : now;
        const double high = greater.energy, low = lesser.energy;
        const double decrease = greater.decrease, increase = lesser.increase;
        // One quarter scale accommodates both signed packets and both bounds.
        constexpr double quarter_maximum = std::numeric_limits<double>::max() / 4;
        const double factor =
            std::max({std::abs(high), std::abs(low), decrease, increase}) > quarter_maximum ? .25 : 1.;
        const double uncertainty = factor * decrease + factor * increase;
        detail::CompensatedSum<double> excess;
        excess += factor * high;
        excess += -factor * low;
        excess += -factor * decrease;
        excess += -factor * increase;
        const double gap = std::max(0., excess.value());
        maximum.include(reference.normalized_gap(gap, tolerance, factor), witness);
        maximum.fourier_uncertainty = std::max(
            maximum.fourier_uncertainty, std::min(uncertainty, factor * std::numeric_limits<double>::max()) / factor);
    }
    return maximum;
}

SIMPLEFLUID_SOLVERS_LOCAL inline FourierComparison fourier_error(const Flow::FourierGrossResolutions& current,
    const Flow::FourierGrossResolutions& previous, double thermal_tolerance, const Flow::Mesh& mesh)
{
    require(current.size() == previous.size(), "Fourier resolution rows changed between correctors.");
    FourierComparison maximum;
    for (size_t c = 0; c < current.size(); ++c)
    {
        const auto cell = mesh.cell_geometry_global_id(static_cast<Flow::Pack::local_ordinal_type>(c));
        require(current[c].size() == previous[c].size(), "Fourier resolution stage count changed.");
        for (size_t stage = 0; stage < current[c].size(); ++stage)
        {
            const auto& now = current[c][stage];
            const auto& old = previous[c][stage];
            require(now.positive_channel() == old.positive_channel() && now.face_stage() == old.face_stage(),
                "Fourier resolution stage or channel changed.");
            const auto faces = fourier_face_error(
                now.faces(), old.faces(), thermal_tolerance, cell, now.face_stage(), now.positive_channel());
            if (faces.winner)
                maximum.include(faces.residual, *faces.winner);
            maximum.fourier_uncertainty = std::max(maximum.fourier_uncertainty, faces.fourier_uncertainty);
        }
    }
    return maximum;
}

SIMPLEFLUID_SOLVERS_LOCAL inline double event_error(
    const std::vector<std::vector<double>>& current, const std::vector<std::vector<double>>& previous, double tolerance)
{
    validate_event_shape(current, previous);
    double maximum = 0;
    for (size_t c = 0; c < current.size(); ++c)
        for (size_t i = 0; i < current[c].size(); ++i)
        {
            const double now = current[c][i], old = previous[c][i];
            maximum = std::max(maximum, normalized(now - old, std::max(now, old), tolerance));
        }
    return maximum;
}
using EqmomEventMasses = std::span<const eqmom_native_detail::GrossEventMass>;

SIMPLEFLUID_SOLVERS_LOCAL inline double count_reference(double kg, double bubble_mass_kg)
{
    if (!(bubble_mass_kg > 0.))
        return 0.;
    const double count = kg / bubble_mass_kg;
    return std::isfinite(count) ? count : 0.;
}

SIMPLEFLUID_SOLVERS_LOCAL inline ResidualMaximum event_error(const std::vector<std::vector<double>>& current,
    const std::vector<std::vector<double>>& previous, double tolerance,
    const Flow::FourierGrossResolutions& current_fourier, const Flow::Mesh& mesh,
    std::span<const Flow::GrossChannelMetadata> metadata,
    std::span<const eqmom_native_detail::GrossReference> references = {}, EqmomEventMasses current_event_masses = {},
    EqmomEventMasses previous_event_masses = {})
{
    require(references.empty() || references.size() == metadata.size(),
        "EQMOM gross references differ from channel layout.");
    require(current_fourier.empty() || current_fourier.size() == current.size(), "Fourier resolution rows differ.");
    validate_event_shape(current, previous);
    require(
        current_event_masses.size() == previous_event_masses.size() &&
            (current_event_masses.empty() || (!current.empty() && current_event_masses.size() % current.size() == 0)),
        "EQMOM family event mass rows differ from the source layout.");
    const auto event_phases = current_event_masses.empty() ? 0 : current_event_masses.size() / current.size();
    ResidualMaximum maximum;
    for (size_t c = 0; c < current.size(); ++c)
    {
        const auto cell = mesh.cell_geometry_global_id(static_cast<Flow::Pack::local_ordinal_type>(c));
        using FourierStages = std::span<const Flow::FourierGrossResolution>;
        const auto now_stages = current_fourier.empty() ? FourierStages{} : FourierStages(current_fourier[c]);
        size_t stage = 0;
        for (size_t i = 0; i < current[c].size(); ++i)
        {
            if (stage < now_stages.size() && i == now_stages[stage].positive_channel())
            {
                // Only the validated heat pair is covered by the signed face
                // check. Diffusion in the same stage stays in this comparison.
                ++stage;
                ++i;
                continue;
            }
            const double now = current[c][i], old = previous[c][i];
            const auto channel = metadata.empty() ? Flow::GrossChannelMetadata{} : metadata[i];
            double scale = std::max(now, old);
            if (!references.empty() && references[i].scale > scale)
            {
                const auto& entry = references[i];
                // A tiny shape change alone is not evidence of a trace
                // population. Require both directional packets to be covered.
                const double n = current[c][entry.count_channel], prior = previous[c][entry.count_channel];
                if (now <= n && old <= prior && std::max(n, prior) <= entry.scale)
                    scale = entry.scale;
            }
            if (scale > 0. && !current_event_masses.empty() && !references.empty() &&
                references[i].event_mass_tolerance_kg > 0.)
            {
                const auto mass = channel.direction == 1 ? &eqmom_native_detail::GrossEventMass::birth_kg
                                                         : &eqmom_native_detail::GrossEventMass::death_kg;
                require(
                    channel.stage == Flow::GrossResidualStage::EqmomPopulation && channel.stage_index < event_phases,
                    "EQMOM event mass reference is outside the family layout.");
                const auto event = c * event_phases + channel.stage_index;
                const double now_mass = current_event_masses[event].*mass;
                const double old_mass = previous_event_masses[event].*mass;
                // Both populated packets must have a physical mass bound. The
                // larger bound yields a common conservative count reference.
                if ((now == 0. || now_mass > 0.) && (old == 0. || old_mass > 0.))
                {
                    const double reference =
                        count_reference(references[i].event_mass_tolerance_kg, std::max(now_mass, old_mass));
                    scale = std::max(scale, reference);
                }
            }
            const Flow::GrossResidualWitness witness{.geometry_cell = cell,
                .geometry_face = std::nullopt,
                .fourier_stage = std::nullopt,
                .channel_metadata = channel,
                .channel = i,
                .current_direction = channel.direction,
                .previous_direction = channel.direction,
                .current_packet = now,
                .previous_packet = old,
                .scale = scale,
                .relative_tolerance = tolerance};
            maximum.include(normalized(now - old, scale, tolerance), witness);
        }
    }
    return maximum;
}

SIMPLEFLUID_SOLVERS_LOCAL inline double number_packet(std::span<const Flow::CellSources> cells, size_t c, size_t a)
{
    return cells.empty() || cells[c].population_number_changes.empty() ? 0 : cells[c].population_number_changes[a];
}
SIMPLEFLUID_SOLVERS_LOCAL inline QbmmShapeState shape_packet(
    std::span<const Flow::CellSources> cells, size_t c, size_t a)
{
    return cells.empty() || cells[c].qbmm_shape_changes.empty()
               ? QbmmShapeState{}
               : cells[c].qbmm_shape_changes[a].value_or(QbmmShapeState{});
}
SIMPLEFLUID_SOLVERS_LOCAL inline double shape_source_error(std::span<const Flow::CellSources> current,
    std::span<const Flow::CellSources> previous, const Flow::QbmmSourceCells& receipts,
    const Flow::QbmmSourceCells& previous_receipts, const Flow::TransportSnapshot& transported, double tolerance)
{
    double maximum = 0;
    for (size_t c = 0; c < transported.cells.size(); ++c)
        for (size_t a = 0; a < transported.qbmm_families.size(); ++a)
        {
            if (!transported.qbmm_families[a])
                continue;
            const auto now = shape_packet(current, c, a), old = shape_packet(previous, c, a);
            maximum = std::max({maximum,
                normalized(
                    static_cast<double>(now.H2) - old.H2, std::max(std::abs(now.H2), std::abs(old.H2)), tolerance),
                normalized(
                    static_cast<double>(now.H3) - old.H3, std::max(std::abs(now.H3), std::abs(old.H3)), tolerance)});
            // Compare the raw integrated event algebra too. A small event can be below
            // the ULP of a large stored shape moment in both consecutive candidates.
            for (size_t k = 0; k < 2; ++k)
            {
                const auto x = receipts.at(c).at(a).value().event_shape_change[k];
                const auto y = previous_receipts.at(c).at(a).value().event_shape_change[k];
                maximum = std::max(maximum, normalized(x - y, std::max(std::abs(x), std::abs(y)), tolerance));
            }
        }
    return maximum;
}
SIMPLEFLUID_SOLVERS_LOCAL inline void validate_number_packets(
    std::span<const Flow::CellSources> sources, size_t cells, std::span<const Flow::PhaseRoleDescriptor> roles)
{
    require(sources.empty() || sources.size() == cells, "Population source owned-cell layout differs.");
    for (const auto& source : sources)
    {
        require(source.population_number_changes.empty() || source.population_number_changes.size() == roles.size(),
            "Population source physical-phase layout differs.");
        for (size_t a = 0; a < source.population_number_changes.size(); ++a)
        {
            const double change = source.population_number_changes[a];
            require(std::isfinite(change) && (roles[a].role == Flow::PhaseRole::DispersedGas || change == 0),
                "Population number sources must be finite and bulk sources exactly zero.");
        }
    }
}
SIMPLEFLUID_SOLVERS_LOCAL inline void validate_phase_numbers(
    const Flow::CellState& cell, std::span<const Flow::PhaseRoleDescriptor> roles)
{
    require(cell.phases.size() == roles.size() && cell.phase_numbers.size() == roles.size(),
        "Population state physical-phase layout differs.");
    for (size_t a = 0; a < roles.size(); ++a)
    {
        const auto& number = cell.phase_numbers[a];
        if (roles[a].role != Flow::PhaseRole::DispersedGas)
        {
            require(!number, "Bulk phases do not own a population number.");
            continue;
        }
        require(number && std::isfinite(*number) && *number >= 0,
            "Dispersed phase requires an explicit finite nonnegative number.");
        const auto& phase = cell.phases[a];
        require(phase.thermodynamics && phase.moles.size() == phase.thermodynamics->catalog().species().size() &&
                    std::all_of(
                        phase.moles.begin(), phase.moles.end(), [](double n) { return std::isfinite(n) && n >= 0; }),
            "Dispersed number inventory has invalid species layout or amounts.");
        const bool occupied = std::any_of(phase.moles.begin(), phase.moles.end(), [](double n) { return n > 0; });
        require(occupied == (*number > 0), "Empty dispersed gas and zero population number must coincide exactly.");
        if (occupied)
        {
            const double phase_mass = static_cast<double>(mass(phase.moles, phase.thermodynamics->catalog()));
            require(std::isfinite(phase_mass) && phase_mass > 0,
                "Occupied dispersed mass is not representable; no numerical phase floor is supplied.");
        }
    }
}
struct SIMPLEFLUID_SOLVERS_LOCAL CaloricReference
{
    double energy = 0, capacity = 0;
    bool available = false;
};
SIMPLEFLUID_SOLVERS_LOCAL inline CaloricReference caloric_reference(const Flow::TransportPhaseInventory& transported,
    const PhaseThermalState& guess, const PhaseThermalState& accepted, std::optional<double> recovered_capacity = {})
{
    const auto& catalog = guess.thermodynamics->catalog();
    const auto guess_mass = mass(guess.moles, catalog), accepted_mass = mass(accepted.moles, catalog);
    const auto stage_mass = mass(transported.moles, catalog);
    const auto* phase = guess_mass > 0 && guess.temperature > 0         ? &guess
                        : accepted_mass > 0 && accepted.temperature > 0 ? &accepted
                                                                        : nullptr;
    if (!phase)
        return {};
    const double phase_mass = phase == &guess ? guess_mass : accepted_mass;
    CaloricReference result;
    result.energy = stage_mass > 0 ? static_cast<double>(transported.internal_energy) / stage_mass
                                   : static_cast<double>(phase->internal_energy) / phase_mass;
    if (recovered_capacity)
        result.capacity = *recovered_capacity;
    else
    {
        detail::CompensatedSum<double> total;
        for (const double n : phase->moles)
            total += n;
        std::vector<double> x;
        x.reserve(phase->moles.size());
        for (const double n : phase->moles)
            x.push_back(n / total.value());
        const auto point = phase->thermodynamics->evaluate(phase->temperature, phase->absolute_pressure, x);
        result.capacity =
            detail::binary64::product({phase_mass, phase->temperature, point.internal_energy_temperature});
    }
    result.available = true;
    require(std::isfinite(result.energy) && std::isfinite(result.capacity) && result.capacity > 0,
        "Source-stage caloric reference/capacity is invalid.");
    return result;
}
SIMPLEFLUID_SOLVERS_LOCAL inline double signed_count_reference(
    const eqmom_native_detail::GrossEventMass& now, const eqmom_native_detail::GrossEventMass& old, double kg)
{
    if (now.has_collision || old.has_collision || (now.births > 0. && !(now.birth_kg > 0.)) ||
        (now.deaths > 0. && !(now.death_kg > 0.)) || (old.births > 0. && !(old.birth_kg > 0.)) ||
        (old.deaths > 0. && !(old.death_kg > 0.)))
        return 0.;
    const double reference = count_reference(kg, std::max({now.birth_kg, now.death_kg, old.birth_kg, old.death_kg}));
    return now.births + now.deaths <= reference && old.births + old.deaths <= reference ? reference : 0.;
}

SIMPLEFLUID_SOLVERS_LOCAL inline double source_error(std::span<const Flow::CellSources> current,
    std::span<const Flow::CellSources> previous, const Flow::TransportSnapshot& transported, const Flow::State& guess,
    const Flow::State& accepted, const Flow::Options& options,
    std::span<const std::vector<double>> guess_capacities = {},
    std::span<const std::vector<double>> accepted_capacities = {}, EqmomEventMasses current_event_masses = {},
    EqmomEventMasses previous_event_masses = {}, double event_mass_tolerance_kg = 0.)
{
    double maximum = 0;
    for (size_t c = 0; c < transported.cells.size(); ++c)
    {
        const auto phases = transported.cells[c].phases.size();
        for (size_t a = 0; a < phases; ++a)
        {
            const auto& catalog = guess.cells[c].phases[a].thermodynamics->catalog();
            const double number_now = number_packet(current, c, a), number_old = number_packet(previous, c, a);
            double number_scale = std::max(std::abs(number_now), std::abs(number_old));
            if (number_scale > 0. && !current_event_masses.empty())
            {
                const auto event = c * phases + a;
                number_scale = std::max(number_scale, signed_count_reference(current_event_masses[event],
                                                          previous_event_masses[event], event_mass_tolerance_kg));
            }
            maximum =
                std::max(maximum, normalized(number_now - number_old, number_scale, options.source_relative_tolerance));
            detail::CompensatedSum<double> mass_current, mass_previous, mass_change;
            bool active = false;
            for (size_t s = 0; s < catalog.species().size(); ++s)
            {
                const double now = species_packet(current, c, a, s), old = species_packet(previous, c, a, s);
                active = active || now != 0 || old != 0;
                maximum = std::max(maximum,
                    normalized(now - old, std::max(std::abs(now), std::abs(old)), options.source_relative_tolerance));
                const double molar_mass = catalog.species()[s].molarMass;
                detail::binary64::append_product(mass_current, now, molar_mass);
                detail::binary64::append_product(mass_previous, old, molar_mass);
                detail::binary64::append_product(mass_change, now, molar_mass);
                detail::binary64::append_product(mass_change, -old, molar_mass);
            }
            const double energy_current = energy_packet(current, c, a), energy_previous = energy_packet(previous, c, a);
            active = active || energy_current != 0 || energy_previous != 0;
            if (!active)
                continue;
            const auto& guess_phase = guess.cells[c].phases[a];
            std::optional<double> capacity;
            if (!guess_capacities.empty())
                capacity = guess_phase.temperature > 0 ? guess_capacities[c][a] : accepted_capacities[c][a];
            const auto reference =
                caloric_reference(transported.cells[c].phases[a], guess_phase, accepted.cells[c].phases[a], capacity);
            if (!reference.available)
            {
                maximum = std::numeric_limits<double>::infinity();
                continue;
            }
            // A common additive mass-energy reference cancels before comparison.
            // No absolute one-joule floor, and no formation-offset-sized tolerance.
            const auto shifted = [&](double energy, const detail::binary64::Sum& mass)
            {
                detail::binary64::Sum result;
                result += energy;
                for (const double term : mass.components())
                    detail::binary64::append_product(result, -reference.energy, term);
                return result;
            };
            const double now = shifted(energy_current, mass_current).value();
            const double old = shifted(energy_previous, mass_previous).value();
            detail::binary64::Sum difference;
            difference += energy_current;
            difference += -energy_previous;
            for (const double term : mass_change.components())
                detail::binary64::append_product(difference, -reference.energy, term);
            maximum = std::max(
                maximum, normalized(difference.value(), reference.capacity + std::abs(now) + std::abs(old),
                             std::min(options.source_relative_tolerance, options.conservation_relative_tolerance)));
        }
        for (size_t axis = 0; axis < 3; ++axis)
        {
            const double now = current.empty() ? 0 : current[c].momentum.component(axis);
            const double old = previous.empty() ? 0 : previous[c].momentum.component(axis);
            maximum = std::max(maximum,
                normalized(now - old, std::max(std::abs(now), std::abs(old)), options.source_relative_tolerance));
        }
    }
    return maximum;
}
SIMPLEFLUID_SOLVERS_LOCAL inline double transport_error(const Flow::TransportSnapshot& current,
    const Flow::TransportSnapshot& previous, const Flow::State& guess, const Flow::State& accepted,
    const Flow::Options& options, std::span<const std::vector<double>> guess_capacities = {},
    std::span<const std::vector<double>> accepted_capacities = {})
{
    require(current.cells.size() == previous.cells.size() &&
                current.accepted_generation == previous.accepted_generation &&
                current.old_geometry_epoch == previous.old_geometry_epoch &&
                current.new_geometry_epoch == previous.new_geometry_epoch && current.time_step == previous.time_step &&
                current.accepted_time == previous.accepted_time &&
                current.schema_fingerprint == previous.schema_fingerprint &&
                current.qbmm_families == previous.qbmm_families,
        "Transport snapshots do not belong to one immutable preview frame.");
    double maximum = 0;
    for (size_t c = 0; c < current.cells.size(); ++c)
    {
        require(current.old_control_volumes[c] == previous.old_control_volumes[c] &&
                    current.new_control_volumes[c] == previous.new_control_volumes[c],
            "Source corrector changed geometry authority.");
        for (size_t a = 0; a < current.cells[c].phases.size(); ++a)
        {
            const auto& now = current.cells[c].phases[a];
            const auto& old = previous.cells[c].phases[a];
            const auto& catalog = guess.cells[c].phases[a].thermodynamics->catalog();
            for (size_t s = 0; s < now.moles.size(); ++s)
                maximum = std::max(maximum,
                    normalized(static_cast<double>(now.moles[s]) - old.moles[s],
                        std::max(std::abs(now.moles[s]), std::abs(old.moles[s])), options.source_relative_tolerance));
            const auto& guess_phase = guess.cells[c].phases[a];
            std::optional<double> capacity;
            if (!guess_capacities.empty())
                capacity = guess_phase.temperature > 0 ? guess_capacities[c][a] : accepted_capacities[c][a];
            const auto reference = caloric_reference(now, guess_phase, accepted.cells[c].phases[a], capacity);
            detail::binary64::Sum delta_mass, difference;
            for (size_t s = 0; s < now.moles.size(); ++s)
            {
                const double molar_mass = catalog.species()[s].molarMass;
                detail::binary64::append_product(delta_mass, now.moles[s], molar_mass);
                detail::binary64::append_product(delta_mass, -old.moles[s], molar_mass);
            }
            difference += now.internal_energy;
            difference += -old.internal_energy;
            if (reference.available)
            {
                for (const double term : delta_mass.components())
                    detail::binary64::append_product(difference, -reference.energy, term);
                maximum = std::max(
                    maximum, normalized(difference.value(), reference.capacity,
                                 std::min(options.source_relative_tolerance, options.conservation_relative_tolerance)));
            }
            else if (difference.value() != 0 || delta_mass.value() != 0)
                maximum = std::numeric_limits<double>::infinity();
            maximum = std::max(
                maximum, normalized(static_cast<double>(now.advected_material_volume) - old.advected_material_volume,
                             std::max(std::abs(now.advected_material_volume), std::abs(old.advected_material_volume)),
                             options.volume_relative_tolerance));
            require(now.population_number.has_value() == old.population_number.has_value(),
                "Population ownership changed within an immutable transport preview.");
            if (now.population_number)
                maximum =
                    std::max(maximum, normalized(static_cast<double>(*now.population_number) - *old.population_number,
                                          std::max(std::abs(*now.population_number), std::abs(*old.population_number)),
                                          options.source_relative_tolerance));
            require(now.qbmm_shape.has_value() == old.qbmm_shape.has_value(),
                "QBMM shape ownership changed within an immutable transport preview.");
            if (now.qbmm_shape)
                for (auto moment : {&QbmmShapeState::H2, &QbmmShapeState::H3})
                {
                    const double latest = (*now.qbmm_shape).*moment;
                    const double prior = (*old.qbmm_shape).*moment;
                    maximum = std::max(maximum,
                        normalized(latest - prior, std::max(latest, prior), options.source_relative_tolerance));
                }
        }
    }
    return maximum;
}
SIMPLEFLUID_SOLVERS_LOCAL inline double thermal_error(
    const Flow::State& current, const Flow::State& previous, const Flow::Options& options)
{
    double maximum = 0;
    for (size_t c = 0; c < current.cells.size(); ++c)
        for (size_t a = 0; a < current.cells[c].phases.size(); ++a)
        {
            const auto& now = current.cells[c].phases[a];
            const auto& old = previous.cells[c].phases[a];
            maximum =
                std::max(maximum, normalized(static_cast<double>(now.temperature) - old.temperature,
                                      std::max(now.temperature, old.temperature), options.thermal_relative_tolerance));
            if (now.temperature > 0 || old.temperature > 0)
            {
                maximum = std::max(maximum,
                    normalized(static_cast<double>(now.absolute_pressure) - old.absolute_pressure,
                        std::max(now.absolute_pressure, old.absolute_pressure), options.thermal_relative_tolerance));
                // The stored pressure is the carrier pressure, including for phases with a node EOS pressure jump.
                const double actual = current.thermodynamic_pressure + current.cells[c].mechanical_pressure;
                const double prior = previous.thermodynamic_pressure + previous.cells[c].mechanical_pressure;
                detail::CompensatedSum<double> pressure_change, pressure_error;
                pressure_change += current.thermodynamic_pressure;
                pressure_change += -previous.thermodynamic_pressure;
                pressure_change += current.cells[c].mechanical_pressure;
                pressure_change += -previous.cells[c].mechanical_pressure;
                pressure_error += now.absolute_pressure;
                pressure_error += -current.thermodynamic_pressure;
                pressure_error += -current.cells[c].mechanical_pressure;
                maximum =
                    std::max(maximum, normalized(pressure_change.value(), std::max(std::abs(actual), std::abs(prior)),
                                          options.thermal_relative_tolerance));
                maximum = std::max(maximum,
                    normalized(pressure_error.value(), std::max(std::abs(actual), std::abs(now.absolute_pressure)),
                        options.thermal_relative_tolerance));
            }
        }
    return maximum;
}
} // namespace SimpleFluid::Reacting::source_stage_detail
