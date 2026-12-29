/** @file LowMachFilmResponse.cc
 * @brief Separate accepted birth and film packets and differentiate their frozen dissolved pool.
 */
#include "solvers/details/LowMachFilmResponse.hh"
#include <algorithm>
#include <cmath>
#include <limits>

namespace SimpleFluid::Reacting::vented_detail
{
FilmResponse::FilmResponse(
    const EqmomPopulationSchema& schema, const EqmomEventBatch& events, bool enabled, const CellSpeciesState* donor)
    : family(schema), film(events.film.has_value())
{
    if (!enabled)
        return;
    if (film)
    {
        const auto& law = *events.film;
        liquid_volume = law.liquid_volume_m3;
        // Freeze the realized birth debit, even for threshold-limited
        // births. Its change belongs solely to the separate birth hinge.
        if (const auto* tagged = law.values.target<eqmom_source_detail::FrozenMassFilmLaw>())
            partial = tagged->pressure_partial();
        if (partial && donor)
        {
            species = family.catalog().index(law.species);
            dissolved = donor->amount(family.catalog(), law.species, SpeciesPhase::Dissolved);
        }
    }
    if (film || !events.birth_atoms.empty() || !events.birth_kernels.empty())
        totals.resize(family.segments().size());
}

void FilmResponse::accept(const EqmomSubstepReplayRecord& record)
{
    using enum EqmomAllocationKind;
    if (totals.empty() || record.stage == EqmomReplayStage::FirstCollision ||
        record.stage == EqmomReplayStage::LastCollision)
        return;

    // A split stage samples the law at a predicted midpoint mass.
    // Its replay contains the original donor, not that evaluation mass.
    // Keep the material history, but do not bind a partial at the wrong point.
    const bool centered = record.stage == EqmomReplayStage::FilmAndBirths;
    if (centered && !dissolved)
        partial = nullptr;
    for (auto& t : totals)
        t.exposure = t.shifted = {};
    std::optional<double> reference;
    const auto expose = [&](std::size_t r, double mass, double count)
    {
        if (!partial)
            return;
        // Only the explicitly supplied derivative is sampled. No callback
        // providing physical film rates is invoked during prediction.
        eqmom_source_detail::FrozenMassFilmLaw::PressurePartial point{};
        try
        {
            const auto tag = family.segments()[r].law_regime_tag;
            point = (*partial)(mass, tag);
            if (centered)
            {
                if (!point.initial)
                {
                    partial = nullptr;
                    return;
                }
                const auto& initial = *point.initial;
                const double drive = std::fma(-liquid_volume, initial.equilibrium_mol_per_m3, *dissolved);
                const double dn = (.5 * record.duration_s / liquid_volume) * initial.coefficient_m_per_s *
                                  initial.transfer_area_m2 * drive;
                const double predicted = std::fma(dn, family.catalog().species()[species].molarMass, mass);
                if (predicted != mass && family.segment_supports_mass(r, predicted))
                    point = (*partial)(predicted, tag);
            }
        }
        catch (...)
        {
            partial = {};
            return;
        }
        const double ka = point.coefficient_area_m3_per_s;
        const double slope = point.equilibrium_mol_per_m3_per_Pa;
        const double alpha = record.duration_s * ka * count;
        if (!(alpha >= 0. && std::isfinite(alpha) && std::isfinite(slope)))
        {
            partial = {};
            return;
        }
        if (alpha == 0.)
            return;
        if (!reference)
            reference = slope;
        totals[r].exposure += alpha;
        totals[r].shifted += alpha * (slope - *reference);
    };
    const auto add_birth = [&](std::size_t r, double count, double kg)
    {
        totals[r].births += count;
        totals[r].birth_mass += count * kg;
    };

    const auto routed = [&](const EqmomFrozenAllocationReceipt& target, double kg)
    {
        return target.kind == ProductDestination && target.product_mass_kg == kg && target.second_donor_segment &&
               *target.second_donor_segment < totals.size() &&
               family.segment_supports_mass(*target.second_donor_segment, kg);
    };
    const auto& packets = record.allocations;
    for (std::size_t i = 0; i < packets.size(); ++i)
    {
        const auto& a = packets[i];
        if (a.kind == Birth)
        {
            // In an overlap, atoms route before the Birth packet while
            // continuous kernels append a single label after each sample.
            if (family.has_overlap() && i && routed(packets[i - 1], a.product_mass_kg))
            {
                auto j = i;
                double count = 0.;
                while (j && routed(packets[j - 1], a.product_mass_kg))
                    count += packets[--j].count;
                if (std::abs(count - a.count) <= 16 * std::numeric_limits<double>::epsilon() * a.count)
                {
                    for (; j < i; ++j)
                        add_birth(*packets[j].second_donor_segment, packets[j].count, a.product_mass_kg);
                    continue;
                }
            }
            if (family.has_overlap() && i + 1 < packets.size() && routed(packets[i + 1], a.product_mass_kg) &&
                packets[i + 1].count == a.count)
                add_birth(*packets[i + 1].second_donor_segment, a.count, a.product_mass_kg);
            else if (const auto r = family.owning_segment(a.product_mass_kg))
                add_birth(*r, a.count, a.product_mass_kg);
        }
        if (!film || !a.donor_segment || *a.donor_segment >= totals.size())
            continue;
        const auto r = *a.donor_segment;
        auto& t = totals[r];
        if (a.kind == Film)
        {
            t.films += a.count;
            t.donor_mass += a.count * a.donor_mass_kg;
            t.film_mass += a.count * (a.product_mass_kg - a.donor_mass_kg);
            expose(r, a.donor_mass_kg, a.count);
        }
        else if (a.kind == LowerOutlet)
        {
            // First passage may split a single debit between two packets.
            t.film_mass += -a.count * a.donor_mass_kg;
            partial = {}; // Moving support needs a boundary derivative.
        }
        else if (a.kind == UpperOutlet)
            partial = {};
    }
    if (!partial)
        return;
    // Overlap replay omits unchanged donors, including single atoms
    // alongside a moving donor in the same segment. Reconcile the active
    // packets against the predecessor before differentiating the pool.
    const auto& donors = record.predecessor_samples;
    for (size_t first = 0; first < donors.size();)
    {
        const auto r = donors[first].segment_index;
        size_t end = first;
        Sum all, moved;
        while (end < donors.size() && donors[end].segment_index == r)
            all += donors[end++].weight;
        for (const auto& a : packets)
            if (a.kind == Film && a.donor_segment == r)
                moved += a.count;
        if (all.value() - moved.value() > 64. * std::numeric_limits<double>::epsilon() * all.value())
        {
            // Only fill a genuine subset of this support. A restricted
            // continuous rule can have entirely different abscissas.
            std::vector<double> missing;
            for (size_t i = first; i < end; ++i)
                missing.push_back(donors[i].weight);
            for (const auto& a : packets)
                if (a.kind == Film && a.donor_segment == r)
                {
                    double count = a.count;
                    for (size_t i = first; i < end && count > 0.; ++i)
                        if (donors[i].physical_mass_kg == a.donor_mass_kg)
                        {
                            auto& available = missing[i - first];
                            const double take = std::min(available, count);
                            count -= take;
                            available -= take;
                        }
                    if (count > 64. * std::numeric_limits<double>::epsilon() * a.count)
                    {
                        partial = nullptr;
                        return;
                    }
                }
            for (size_t i = first; i < end; ++i)
                if (missing[i - first] > 0.)
                    expose(r, donors[i].physical_mass_kg, missing[i - first]);
        }
        first = end;
    }
    // Carry the realized stock across accepted substeps only. Grouped
    // transfer amounts supersede the rounded per-donor diagnostics.
    if (dissolved && partial)
    {
        Sum stock;
        stock += *dissolved;
        const auto* groups = record.dissolved_film && record.dissolved_film->grouped_material
                                 ? &*record.dissolved_film->grouped_material
                                 : nullptr;
        if (groups)
            for (const auto& group : *groups)
                stock += -group.family_moles;
        for (const auto& packet : packets)
        {
            if (groups && packet.kind == Film)
                continue;
            const auto* phase = packet.counterpart ? std::get_if<EqmomPhaseExchange>(&*packet.counterpart) : nullptr;
            if (phase && *phase == EqmomPhaseExchange::Dissolved && species < packet.family_mole_change.size())
                stock += -packet.family_mole_change[species];
        }
        dissolved = stock.value();
    }
    if (!partial || !reference)
        return;

    // Center at one equilibrium slope before contraction so that even
    // extremely stiff equal-slope donors retain the finite pool response.
    // The next accepted substep inherits the end concentration derivative.
    Sum a, b;
    for (const auto& t : totals)
    {
        a += t.exposure.value();
        b += t.shifted.value();
    }
    const double theta = centered ? .5 : 1.;
    const double shift =
        std::fma(liquid_volume, pool_derivative - *reference, theta * b.value()) / (liquid_volume + theta * a.value());
    pool_derivative += (shift + *reference - pool_derivative) / theta;
    for (auto& t : totals)
    {
        const double moles = std::fma(t.exposure.value(), shift, -t.shifted.value());
        t.derivative += family.mixture_molar_mass_kg_per_mol() * moles;
        if (!(std::isfinite(t.derivative.value()) && std::isfinite(pool_derivative)))
            partial = {};
    }
}

std::vector<SegmentTransfer> FilmResponse::finish() const
{
    std::vector<SegmentTransfer> result;
    result.reserve(totals.size());
    for (const auto& t : totals)
    {
        auto& packet = result.emplace_back();
        packet.birth_kg = t.birth_mass.value();
        packet.birth_count = t.births.value();
        packet.film_kg = t.film_mass.value();
        packet.film_count = t.films.value();
        packet.film_donor_kg = t.donor_mass.value();
        if (partial)
            packet.film_kg_per_pa = t.derivative.value();
    }
    return result;
}

} // namespace SimpleFluid::Reacting::vented_detail
