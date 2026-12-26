#pragma once

#include "MoM/EqmomPopulationEvents.hh"
#include "MoM/details/EqmomOverlap.hh"
#include "utils/details/Binary64Arithmetic.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
struct EqmomDirectionalJoinTransfer
{
    double count = 0, mass_kg = 0;
    std::vector<double> species_moles;
    /// Momentum carried in physical coordinates by the crossing packets.
    std::array<double, 3> impulse_kg_m_per_s{};

    [[nodiscard]] std::array<double, 3> recipient_force_N(double accepted_interval_s) const
    {
        if (!std::isfinite(accepted_interval_s) || accepted_interval_s <= 0)
            throw std::invalid_argument("EQMOM join force requires a finite positive accepted interval.");
        auto force = impulse_kg_m_per_s;
        for (double& component : force)
        {
            component /= accepted_interval_s;
            if (!std::isfinite(component))
                throw std::invalid_argument("Unrepresentable EQMOM join force.");
        }
        return force;
    }

    [[nodiscard]] std::array<double, 3> donor_force_N(double accepted_interval_s) const
    {
        auto force = recipient_force_N(accepted_interval_s);
        for (double& component : force)
            component = -component;
        return force;
    }
};

struct EqmomJoinTransfer
{
    std::size_t right_segment;
    EqmomDirectionalJoinTransfer forward, backward;
};

struct EqmomJoinTransferEvaluation
{
    double duration_s = 0;
    std::vector<EqmomJoinTransfer> joins;
};

namespace eqmom_join_detail
{
// A compact native record owns its lossless expansion through its shared
// handle. Keep the public record layout independent of the storage policy.
struct NativeReplayOwner
{
    using Visitor = std::function<void(const EqmomFrozenAllocationReceipt&)>;
    const EqmomSubstepReplayRecord* record;
    std::function<void(const EqmomPopulationSchema&, const EqmomSubstepReplayRecord&, const Visitor&, bool)> visit;
    std::size_t tail;
    void operator()(const EqmomSubstepReplayRecord* p) const { delete p; }
};

inline const NativeReplayOwner* native_replay(const std::shared_ptr<const EqmomSubstepReplayRecord>& record)
{
    const auto* owner = std::get_deleter<NativeReplayOwner>(record);
    return owner && owner->record == record.get() ? owner : nullptr;
}

// Operator time is not elapsed time. Validate both edges of each split
// group, including the only legal omissions (a vacant collision donor).
inline void validate_chronology(
    const EqmomSubstepReplayRecord& record, const EqmomSubstepReplayRecord* previous, bool final)
{
    using enum EqmomReplayStage;
    const auto vacant = [](const EqmomExpandedMoments& stock)
    { return !stock.moments.empty() && std::ranges::all_of(stock.moments, [](double value) { return value == 0.; }); };
    const auto same_interval = [&](const EqmomSubstepReplayRecord& other)
    { return other.step_id == record.step_id && other.substep_id == record.substep_id; };
    const auto valid = [&]
    {
        if (record.stage == FirstCollision && (final || vacant(record.predecessor_moments)))
            return false;
        if (record.stage == FilmAndBirths && final && !vacant(record.successor_moments))
            return false;
        if (previous && previous->stage == FirstCollision)
            return record.stage == FilmAndBirths && same_interval(*previous) &&
                   record.start_time_s == previous->start_time_s && .5 * record.duration_s == previous->duration_s;
        if (record.stage == LastCollision)
            return previous && previous->stage == FilmAndBirths && same_interval(*previous) &&
                   !vacant(previous->successor_moments) && record.duration_s == .5 * previous->duration_s &&
                   record.start_time_s == previous->start_time_s + record.duration_s;
        if (record.stage != Unsplit && record.stage != FirstCollision &&
            !(record.stage == FilmAndBirths && vacant(record.predecessor_moments)))
            return false;
        if (!previous)
            return true;
        if (previous->stage == FilmAndBirths && !vacant(previous->successor_moments))
            return false;
        const double end = previous->start_time_s + previous->duration_s;
        const double scale = std::max({previous->duration_s, std::abs(end), std::abs(record.start_time_s)});
        return std::abs(end - record.start_time_s) <= 4096 * detail::binary64::epsilon * scale &&
               (record.step_id > previous->step_id ||
                   (record.step_id == previous->step_id && record.substep_id > previous->substep_id));
    };
    if (!valid())
        throw std::invalid_argument("EQMOM frozen substeps must be contiguous and chronological.");
    if (record.stage != Unsplit)
    {
        const bool collision = record.stage != FilmAndBirths;
        if (collision && record.dissolved_film)
            throw std::invalid_argument("Collision stages cannot exchange dissolved material.");
        for (const auto& event : record.allocations)
        {
            using enum EqmomAllocationKind;
            if (event.kind == ProductDestination)
                continue;
            const bool allowed = collision
                                     ? event.kind == Coalescence || event.kind == Breakup
                                     : event.kind == Film || event.kind == FilmDestination || event.kind == Birth ||
                                           event.kind == LowerOutlet || event.kind == UpperOutlet;
            if (!allowed)
                throw std::invalid_argument("Foreign EQMOM split allocation.");
        }
    }
}

/** Decode the final label and certify the geometry shared by diagnostics and thermal replay. */
[[nodiscard]] inline std::size_t film_recipient(
    const EqmomPopulationSchema& schema, const EqmomFrozenAllocationReceipt& route)
{
    const auto last = schema.segments().size() - 1;
    const auto final = route.second_donor_segment.value_or(last);
    if (!schema.has_overlap() || route.kind != EqmomAllocationKind::FilmDestination || !route.donor_segment ||
        !schema.segment_supports_mass(*route.donor_segment, route.donor_mass_kg) || !std::isfinite(route.count) ||
        route.count <= 0 || !std::isfinite(route.product_mass_kg) || route.product_mass_kg == route.donor_mass_kg ||
        route.second_donor_mass_kg != 0 || route.second_product_mass_kg != 0 || route.counterpart ||
        !route.family_mole_change.empty() ||
        (route.second_donor_segment ? !schema.segment_supports_mass(final, route.product_mass_kg)
                                    : !(route.product_mass_kg >= schema.segments().back().upper_mass_kg)) ||
        (final > *route.donor_segment && route.product_mass_kg < route.donor_mass_kg) ||
        (final < *route.donor_segment && route.product_mass_kg > route.donor_mass_kg))
        throw std::invalid_argument("Invalid EQMOM frozen film destination.");
    return final;
}

// Keep a common binary exponent until a physical kg, molar or momentum total is requested.
class TransferSum
{
public:
    void add(std::initializer_list<double> factors)
    {
        int exponent;
        const auto packet = detail::binary64::normalized_ratio(factors, {}, exponent);
        if (packet.value() == 0)
            return;
        if (d_sum.value() == 0)
            d_exponent = exponent;
        else if (exponent > d_exponent)
        {
            const auto [high, low] = d_sum.components();
            d_sum = detail::binary64::Sum::from_components(
                std::scalbn(high, d_exponent - exponent), std::scalbn(low, d_exponent - exponent));
            d_exponent = exponent;
        }
        for (const double part : packet.components())
            d_sum += std::scalbn(part, exponent - d_exponent);
    }

    [[nodiscard]] double value(double fraction = 1., double divisor = 1.) const
    {
        int exponent;
        const auto scaled = detail::binary64::normalized_ratio({d_sum.value(), fraction}, {divisor}, exponent);
        const double amount = std::scalbn(scaled.value(), d_exponent + exponent);
        if (!std::isfinite(amount))
            throw std::invalid_argument("Unrepresentable EQMOM join transfer.");
        return amount;
    }

private:
    detail::binary64::Sum d_sum;
    int d_exponent = 0;
};
} // namespace eqmom_join_detail

/** Sum gross join traffic over the accepted interval of an overlapping family.
 * Velocity supplies physical m/s at the original donor label and original kg per bubble.
 * Use the conditional band-crossing mass, or the exact cut mass at a hard join.
 * Each crossing contributes equal and opposite momentum to the two sides of the join.
 */
[[nodiscard]] inline EqmomJoinTransferEvaluation evaluate_eqmom_join_transfers(const EqmomPopulationSchema& schema,
    std::span<const std::shared_ptr<const EqmomSubstepReplayRecord>> substeps,
    const std::function<std::array<double, 3>(std::size_t, double)>& velocity)
{
    if (!schema.has_overlap() || !velocity)
        throw std::invalid_argument("EQMOM join transfer evaluation requires overlap and a donor velocity.");
    const eqmom_source_detail::EqmomOverlap overlap(schema);
    struct Traffic
    {
        eqmom_join_detail::TransferSum count, mass;
        std::array<eqmom_join_detail::TransferSum, 3> impulse;
    };
    std::vector<std::array<Traffic, 2>> traffic(schema.segments().size() - 1);
    detail::binary64::Sum duration;
    const EqmomSubstepReplayRecord* previous = nullptr;
    for (const auto& substep : substeps)
    {
        if (!substep || substep->family_fingerprint != schema.fingerprint() || !std::isfinite(substep->duration_s) ||
            substep->duration_s <= 0 || !std::isfinite(substep->start_time_s + substep->duration_s) ||
            !(substep->start_time_s + substep->duration_s > substep->start_time_s))
            throw std::invalid_argument("Invalid EQMOM join transfer substep.");
        eqmom_join_detail::validate_chronology(*substep, previous, &substep == &substeps.back());
        if (substep->stage == EqmomReplayStage::Unsplit || substep->stage == EqmomReplayStage::FilmAndBirths)
            duration += substep->duration_s;
        previous = substep.get();
        const auto add = [&](const EqmomFrozenAllocationReceipt& route)
        {
            if (route.kind != EqmomAllocationKind::FilmDestination)
                return;
            const auto final = eqmom_join_detail::film_recipient(schema, route);
            const auto donor = *route.donor_segment;
            if (donor == final)
                return;
            const auto donor_velocity = velocity(donor, route.donor_mass_kg);
            if (!std::ranges::all_of(donor_velocity, [](double component) { return std::isfinite(component); }))
                throw std::invalid_argument("Invalid EQMOM physical donor velocity.");
            for (auto join = std::min(donor, final); join < std::max(donor, final); ++join)
            {
                auto& totals = traffic[join][donor < final ? 0 : 1];
                const double mass = overlap.crossing_mass_kg(join, route.donor_mass_kg, route.product_mass_kg);
                totals.count.add({route.count});
                totals.mass.add({route.count, mass});
                for (std::size_t d = 0; d < donor_velocity.size(); ++d)
                    totals.impulse[d].add({route.count, mass, donor_velocity[d]});
            }
        };
        const auto* native = eqmom_join_detail::native_replay(substep);
        if (native && substep->stage == EqmomReplayStage::FilmAndBirths)
            native->visit(schema, *substep, add, false);
        else
            for (const auto& route : substep->allocations)
                add(route);
    }
    EqmomJoinTransferEvaluation result{duration.value(), {}};
    if (!std::isfinite(result.duration_s))
        throw std::invalid_argument("Unrepresentable EQMOM join transfer interval.");
    result.joins.reserve(traffic.size());
    const auto publish = [&](const Traffic& totals)
    {
        EqmomDirectionalJoinTransfer transfer{totals.count.value(), totals.mass.value(), {}};
        const auto& species = schema.catalog().species();
        for (std::size_t s = 0; s < species.size(); ++s)
            transfer.species_moles.push_back(totals.mass.value(schema.mass_fractions()[s], species[s].molarMass));
        for (std::size_t d = 0; d < transfer.impulse_kg_m_per_s.size(); ++d)
            transfer.impulse_kg_m_per_s[d] = totals.impulse[d].value();
        return transfer;
    };
    for (std::size_t i = 0; i < traffic.size(); ++i)
        result.joins.push_back({i + 1, publish(traffic[i][0]), publish(traffic[i][1])});
    return result;
}
} // namespace SimpleFluid::Reacting
