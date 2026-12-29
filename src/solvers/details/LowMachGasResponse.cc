/** @file LowMachGasResponse.cc
 * @brief Continuous, monotone pressure predictor for a gas source with a birth threshold.
 */
#include "solvers/details/LowMachGasResponse.hh"
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace SimpleFluid::Reacting::vented_detail
{
void CoupledStep::damp_restage_pressure(Flow::State& guess, const eqmom_native_detail::SourceBatch& sources) const
{
    // The next height starts a fresh source partition. A full pressure rise
    // from a newly refined forming sample can cross shutoff on that fresh
    // partition and reverse the next projection. Dampen just the seed before
    // the height predictor adds its cap response.
    for (size_t c = 0; c < guess.cells.size(); ++c)
    {
        auto& cell = guess.cells[c];
        const double projected = guess.thermodynamic_pressure + cell.mechanical_pressure;
        for (size_t a = 0; a < cell.phases.size(); ++a)
        {
            const auto& sample = response[c * cell.phases.size() + a];
            if (!sample.forming || projected <= sample.sampled_pressure)
                continue;
            const auto& receipt = sources.cells[c][a];
            if (!receipt || !receipt->reused_substep_schedule || receipt->refinements == 0)
                continue;
            const double pressure = std::midpoint(sample.sampled_pressure, projected);
            cell.mechanical_pressure = pressure - guess.thermodynamic_pressure;
            for (auto& phase : cell.phases)
                phase.absolute_pressure = pressure;
            break; // All forming families share the same liquid pressure.
        }
    }
}

double GasHinge::slope(double dp) const
{
    return dp < switch_delta || (dp == switch_delta && forming) ? c_on : c_off;
}

double GasHinge::change(double dp) const
{
    // Integrate each traversed interval. Subtracting the two absolute
    // affine values would lose small changes far from the threshold.
    if (switch_delta <= std::min(0., dp))
        return c_off * dp;
    if (switch_delta >= std::max(0., dp))
        return c_on * dp;
    if (dp > 0.)
        return std::fma(c_off, dp - switch_delta, c_on * switch_delta);
    return std::fma(c_on, dp - switch_delta, c_off * switch_delta);
}

double GasHistory::update(double p, double source, double mass, double volume, double fixed_compliance, bool producing,
    const eqmom_native_detail::SourceReceipt* receipt)
{
    return sample(p, source, mass, volume, fixed_compliance, producing, receipt, nullptr);
}

double GasHistory::update_forming(double p, double source, double mass, double volume, double fixed_compliance,
    const eqmom_native_detail::SourceReceipt& receipt, const SpeciesCatalog& catalog)
{
    return sample(p, source, mass, volume, fixed_compliance, true, &receipt, &catalog);
}

void GasHistory::observe_partition(const eqmom_native_detail::SourceReceipt* receipt)
{
    // The same number of adaptive half-steps can cover different intervals.
    // Compare their durations in order. A single full step needs no storage.
    repartitioned = false;
    if (receipt)
    {
        // Collision half-steps share the central film interval. Only the
        // full operator exposure identifies a leaf of the physical schedule.
        const auto physical = [](const auto& entry)
        { return entry->stage == EqmomReplayStage::Unsplit || entry->stage == EqmomReplayStage::FilmAndBirths; };
        const auto leaves = std::ranges::count_if(receipt->replay, physical);
        const std::size_t count = leaves > 1 ? static_cast<std::size_t>(leaves) : 0;
        repartitioned = (receipt->reused_substep_schedule && receipt->refinements > 0) || count != partition.size();
        partition.resize(count);
        if (count)
        {
            std::size_t i = 0;
            for (const auto& entry : receipt->replay)
                if (physical(entry))
                {
                    repartitioned |= partition[i] != entry->duration_s;
                    partition[i++] = entry->duration_s;
                }
        }
    }
    if (repartitioned)
    {
        on = off = {};
        active = film = 0.;
    }
}

double GasHistory::sample(double p, double source, double mass, double volume, double fixed_compliance, bool producing,
    const eqmom_native_detail::SourceReceipt* receipt, const SpeciesCatalog* catalog, double donor_share)
{
    const double previous = forming ? on.specific_volume : off.specific_volume;
    const double v = mass > 0. ? volume / mass : previous;
    observe_partition(receipt);

    // A reversal inside the bracket is useful. A new sample on the wrong
    // side of the opposite branch supersedes that stale boundary.
    if (producing && p >= off.pressure)
    {
        off = {};
        film = 0.;
    }
    if (!producing && p <= on.pressure)
    {
        on = {};
        active = 0.;
    }

    auto& prior = producing ? on : off;
    auto& compliance = producing ? active : film;
    if (prior.pressure > 0.)
    {
        const double dp = p - prior.pressure;
        constexpr double eps = std::numeric_limits<double>::epsilon();
        const double resolution = std::sqrt(eps);
        const double scale = std::max(p, prior.pressure);
        const bool resolved = std::abs(dp) > resolution * scale;
        const bool steep = producing && active > fixed_compliance && std::abs(dp) > 64. * eps * scale &&
                           std::abs(prior.source - source) > resolution * std::max(prior.source, source);
        if (resolved || steep)
        {
            double b = v * ((prior.source - source) / dp);
            // For a mixed stock compare the two forming volumes at the same
            // transported mass. Bound the correction as in the smooth predictor.
            if (producing && mass > source && b > fixed_compliance)
            {
                const double mixed = b + (prior.specific_volume - v) * ((mass - source + prior.source) / dp);
                if (mixed > fixed_compliance && mixed >= b / 2. && mixed < b)
                    b = mixed;
            }
            if (std::isfinite(b) && b >= 0. && (resolved || (b >= active / 2. && b / 2. <= active)))
            {
                // Keep a rising-pressure plateau from erasing the dominant
                // forming response in one projection.
                const bool plateau = producing && dp > 0. && active > fixed_compliance;
                compliance = plateau ? std::max(b, active / 2.) : b;
            }
        }
    }
    else if (catalog && mass > 0. && receipt->predecessor.population.number > 0.)
    {
        // The dissolved stock precedes the entire split, even when collision
        // records precede the first film exchange. At refined onset value the
        // incremental mass without differencing pressure across partitions.
        double marginal = v;
        const double added = source - source_mass;
        if (repartitioned && !forming && added > 0.)
        {
            const double mixed = v + (v - previous) * ((mass - added) / added);
            if (mixed > v / 2. && mixed < v)
                marginal = mixed;
        }
        for (const auto& record : receipt->replay)
            if (record->dissolved_film)
            {
                const auto s = catalog->index(record->dissolved_film->species);
                const double donor = receipt->dissolved_predecessor_moles.at(s) * catalog->species()[s].molarMass;
                const double seed = marginal * (donor / p) * donor_share;
                if (std::isfinite(seed) && seed > 0.)
                    active = seed;
                break;
            }
    }
    prior = {p, source, v};
    // A plateau secant between distant forming observations can be
    // nearly flat. On a switch the resolved crossing gives a lower
    // bound on the forming response. Subsequent same-side observations
    // then determine the local tangent independently of that chord.
    if (producing != forming && on.pressure > 0. && off.pressure > 0.)
    {
        const double width = off.pressure - on.pressure;
        if (width > std::sqrt(std::numeric_limits<double>::epsilon()) * off.pressure)
        {
            const double across = on.specific_volume * ((on.source - off.source) / width);
            if (std::isfinite(across) && across > active)
                active = across;
        }
    }
    source_mass = source;
    occupied = mass > 0.;
    forming = producing;
    fit(p);
    return hinge.slope(0.);
}

void GasHistory::fit(double p)
{
    if (on.pressure == 0. || off.pressure == 0.)
    {
        const double b = forming ? active : film;
        hinge = {b, b, 0., forming};
        return;
    }

    // Both affine branches must account for the measured loss of source
    // between the samples. Value this difference at the forming specific
    // volume, even if the newborn population has since disappeared.
    const double width = off.pressure - on.pressure;
    const double loss = on.specific_volume * (on.source - off.source);
    const double upper = std::max(active, film);
    double offset = 0.;
    if (upper > film && std::isfinite(loss))
    {
        // Work in pressure differences so a switch close to the anchor
        // is not rounded away by adding the absolute carrier pressure.
        const double distance = std::fma(-(forming ? film : upper), width, loss) / (upper - film);
        const double lower = std::nextafter(on.pressure, off.pressure) - p;
        const double higher = std::nextafter(off.pressure, on.pressure) - p;
        // Adjacent absolute pressures still admit a midpoint in increments.
        offset = lower <= higher ? std::clamp(distance, lower, higher) : (forming ? .5 : -.5) * width;
    }
    hinge = {upper, film, offset, forming};
}

void GasResponse::sample_segments(GasInventory anchor, std::span<const SegmentTransfer> transfers, double pressure,
    double fixed, const eqmom_native_detail::SourceReceipt* receipt, const SpeciesCatalog& catalog, bool track_births)
{
    anchor.inherit_empty_temperature(inventory);
    inventory = std::move(anchor);
    const auto initial = inventory.evaluate(0.);
    isothermal = initial.valid ? initial.tangent : 0.;
    segments.resize(inventory.segments.size());
    double total_birth = 0.;
    for (const auto& t : transfers)
        total_birth += t.birth_kg;
    forming = total_birth > 0.;
    sampled_pressure = pressure;
    double positive = 0., negative = 0.;
    for (size_t r = 0; r < segments.size(); ++r)
    {
        auto& s = segments[r];
        const SegmentTransfer t = transfers.empty() ? SegmentTransfer{} : transfers[r];
        if (t.birth_count > 0.)
            s.representative_mass = t.birth_kg / t.birth_count;
        else if (t.film_count > 0.)
            s.representative_mass = t.film_donor_kg / t.film_count;
        const auto v = inventory.specific(r, 0., s.representative_mass);
        // Unit specific volume here fits a mass law. Never difference
        // the compression of pre-existing bubbles into the birth slope.
        if (track_births)
        {
            const double b = t.birth_kg;
            const double fixed_mass = v.valid && v.volume > 0. ? fixed / v.volume : 0.;
            if (b > 0. && receipt)
                s.births.sample(pressure, b, b, b, fixed_mass, true, receipt, &catalog, b / total_birth);
            else
                s.births.update(pressure, b, b, b, fixed_mass, b > 0., receipt);
        }
        else
            s.births.observe_partition(receipt);
        auto& h = s.births.hinge;
        if (!v.valid)
        {
            h = {};
            s.film_compliance = 0.;
            s.previous_pressure = 0.;
            continue;
        }
        // An opaque law supplies no first-sweep derivative. Compare only
        // like partitions and value the signed change on its own segment.
        double rate = 0.;
        const double dp = pressure - s.previous_pressure;
        if (t.film_kg_per_pa)
            rate = -*t.film_kg_per_pa;
        else if (s.previous_pressure > 0. && !s.births.repartitioned &&
                 std::abs(dp) >
                     std::sqrt(std::numeric_limits<double>::epsilon()) * std::max(pressure, s.previous_pressure))
            rate = (s.previous_film - t.film_kg) / dp;
        s.previous_pressure = pressure;
        s.previous_film = t.film_kg;
        s.film_compliance = std::isfinite(rate) ? rate : 0.;
        const double contribution = s.film_compliance * v.volume;
        if (contribution > 0.)
            positive += contribution;
        else
            negative -= contribution;
    }
    // Redistribution may expand one segment while the shared pool
    // contracts. Preserve the net volume derivative at the anchor and
    // distribute it over contracting segments to stay monotone away from it.
    if (negative > 0.)
    {
        const double scale = positive > negative ? (positive - negative) / positive : 0.;
        for (auto& s : segments)
            s.film_compliance = std::max(0., s.film_compliance) * scale;
    }
}

bool GasResponse::crossed(double previous, double current) const
{
    const auto crosses = [&](const GasHinge& h) { return h.c_on != h.c_off && h.slope(previous) != h.slope(current); };
    return crosses(hinge) || std::ranges::any_of(segments, [&](const auto& s) { return crosses(s.births.hinge); });
}

namespace
{
Compression inventory_change(std::span<const GasResponse> phases, double fixed, double dp)
{
    Compression result{fixed * dp, fixed};
    if (dp == 0.)
        return result;
    for (const auto& phase : phases)
    {
        if (phase.isothermal == 0.)
            continue;
        const auto q = phase.inventory.evaluate(dp);
        if (!q.valid)
            return {.valid = false};
        result.change += std::fma(-phase.isothermal, dp, q.compression);
        result.tangent += q.tangent - phase.isothermal;
    }
    return result;
}
} // namespace

Compression gas_response(std::span<const GasResponse> phases, double fixed, double dp)
{
    auto result = inventory_change(phases, fixed, dp);
    if (!result.valid)
        return result;
    if (result.tangent < 0.)
    {
        // A negative thermal background can dominate after compression.
        // End the integral at its stationary point and continue flat.
        double left = 0., right = dp;
        for (int i = 0; i < 52; ++i)
        {
            const double x = std::midpoint(left, right);
            const auto q = inventory_change(phases, fixed, x);
            if (!q.valid)
                return q;
            if (q.tangent < 0.)
                right = x;
            else
                left = x;
        }
        result = inventory_change(phases, fixed, left);
        result.tangent = 0.;
    }
    for (const auto& phase : phases)
    {
        result.tangent += phase.hinge.slope(dp);
        result.change += phase.hinge.change(dp);
        for (size_t r = 0; r < phase.segments.size(); ++r)
        {
            const auto& s = phase.segments[r];
            const auto& h = s.births.hinge;
            if (h.c_on == 0. && s.film_compliance == 0.)
                continue;
            const auto v = phase.inventory.specific(r, dp, s.representative_mass);
            if (!v.valid)
                return {.valid = false};
            result.tangent += (s.film_compliance + h.slope(dp)) * v.volume;
            if (dp == 0.)
                continue;
            const auto integral = [&](double x) { return phase.inventory.integral(r, x, s.representative_mass); };
            const double full = integral(dp);
            const double bound = std::clamp(h.switch_delta, std::min(0., dp), std::max(0., dp));
            const double below = bound == 0. ? 0. : bound == dp ? full : integral(bound);
            const double forming = dp > 0. ? below : full - below;
            result.change += (s.film_compliance + h.c_off) * full + (h.c_on - h.c_off) * forming;
        }
    }
    result.valid = std::isfinite(result.change) && std::isfinite(result.tangent) && result.tangent >= 0.;
    return result;
}

double gas_slope(std::span<const GasResponse> phases, double fixed, double dp)
{
    const auto result = gas_response(phases, fixed, dp);
    return result.valid ? result.tangent : std::numeric_limits<double>::quiet_NaN();
}

double gas_change(std::span<const GasResponse> phases, double fixed, double dp)
{
    const auto result = gas_response(phases, fixed, dp);
    return result.valid ? result.change : std::numeric_limits<double>::quiet_NaN();
}
} // namespace SimpleFluid::Reacting::vented_detail
