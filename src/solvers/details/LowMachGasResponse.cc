/** @file LowMachGasResponse.cc
 * @brief Preview-local gas source compliance for the coupled pressure projection.
 */
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace SimpleFluid::Reacting
{
void vented_detail::CoupledStep::damp_restage_pressure(
    Flow::State& guess, const eqmom_native_detail::SourceBatch& sources) const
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
            if (!sample.forming || projected <= sample.pressure)
                continue;
            const auto& receipt = *sources.cells[c][a];
            if (!receipt.reused_substep_schedule || receipt.refinements == 0)
                continue;
            const double pressure = std::midpoint(sample.pressure, projected);
            cell.mechanical_pressure = pressure - guess.thermodynamic_pressure;
            for (auto& phase : cell.phases)
                phase.absolute_pressure = pressure;
            break; // All forming families share the same liquid pressure.
        }
    }
}

double vented_detail::CoupledStep::GasResponse::update_forming(double p, double source, double mass, double volume,
    double fixed_compliance, const eqmom_native_detail::SourceReceipt& receipt, const SpeciesCatalog& catalog)
{
    const bool initial = pressure == 0.;
    const bool refined_onset = !forming && receipt.reused_substep_schedule && receipt.refinements > 0;
    const double change = source - source_mass;
    const double previous = specific_volume;
    update(p, source, mass, volume, fixed_compliance, true);
    if ((!initial && !refined_onset) || mass <= 0. || receipt.predecessor.population.number <= 0.)
        return slope;
    // Activation can refine a retained film partition. A secant across
    // different partitions includes a discretization jump. Re-seed with
    // the dissolved inventory scale and value the incremental gas at a
    // common transported mass, with the same factor-two bound as below.
    double v = specific_volume;
    if (!initial && change > 0.)
    {
        const double mixed = v + (v - previous) * ((mass - change) / change);
        if (mixed > v / 2. && mixed < v)
            v = mixed;
    }
    // A Strang replay starts with collisions. The dissolved stock still
    // precedes the entire split, independent of the first film ordinal.
    for (const auto& record : receipt.replay)
        if (record->dissolved_film)
        {
            const auto s = catalog.index(record->dissolved_film->species);
            const double donor = receipt.dissolved_predecessor_moles[s] * catalog.species()[s].molarMass;
            const double estimate = v * (donor / p);
            if (std::isfinite(estimate))
                slope = estimate;
            break;
        }
    return slope;
}

double vented_detail::CoupledStep::GasResponse::update(
    double p, double source, double mass, double volume, double fixed_compliance, bool producing)
{
    // Keep the last occupied specific volume across phase disappearance.
    const double prior_specific_volume = specific_volume;
    if (mass > 0.)
        specific_volume = volume / mass;
    if (source == 0. && source_mass == 0.)
    {
        // Two inactive samples say nothing about the slope on the active
        // side. While pressure falls back towards activation, decay the
        // previous secant instead of removing its whole diagonal at once.
        slope = p < pressure ? .5 * slope : 0.;
    }
    else if (pressure > 0.)
    {
        const double dp = p - pressure;
        constexpr double eps = std::numeric_limits<double>::epsilon();
        const double resolution = std::sqrt(eps);
        const bool resolved_pressure = std::abs(dp) > resolution * std::max(p, pressure);
        const bool resolved_source = forming && producing && slope > fixed_compliance &&
                                     std::abs(dp) > 64. * eps * std::max(p, pressure) &&
                                     std::abs(source_mass - source) > resolution * std::max(source_mass, source);
        if (resolved_pressure || resolved_source)
        {
            // On shutoff the remaining film population can have a very
            // different volume per mass. Value the lost source on the
            // forming side of the switch, as on activation.
            const double active_volume = forming && !producing ? prior_specific_volume : specific_volume;
            double response = active_volume * ((source_mass - source) / dp);
            // For a mixed stock the mean specific volume can overestimate
            // the marginal volume of a newborn. Compare both trial volumes
            // at the same transported mass, limiting the change to a factor two.
            if (forming && producing && mass > source && response > fixed_compliance)
            {
                const double mixed =
                    response + (prior_specific_volume - specific_volume) * ((mass - source + source_mass) / dp);
                if (mixed > fixed_compliance && mixed >= response / 2. && mixed < response)
                    response = mixed;
            }
            // A continuing film can have a large offset. Only its change over
            // this pressure interval competes with fixed-stock compression.
            const bool returning = !forming && !producing && p < pressure && shutoff_slope > fixed_compliance;
            if (returning && std::abs(response) <= fixed_compliance && std::abs(response) < shutoff_slope / 2.)
                slope = shutoff_slope / 2.;
            else if (std::isfinite(response) && response >= 0. &&
                     (resolved_pressure || (response >= slope / 2. && response / 2. <= slope)))
            {
                // On the approach to shutoff, a nearly flat birth plateau
                // can lose the resolved response in one projection. Limit
                // decay while this slope dominates fixed-stock compression.
                const bool collapse =
                    forming && producing && p > pressure && slope > fixed_compliance && response < slope / 2.;
                slope = collapse ? slope / 2. : response;
            }
        }
    }
    // Keep the forming-side scale only across shutoff and a falling-pressure
    // return. An independent film-only secant cannot start this history.
    if (producing || (!forming && p >= pressure))
        shutoff_slope = 0.;
    else if (forming)
        shutoff_slope = slope;
    else
        shutoff_slope = std::min(shutoff_slope, slope);
    pressure = p;
    source_mass = source;
    forming = producing;
    return slope;
}

} // namespace SimpleFluid::Reacting
