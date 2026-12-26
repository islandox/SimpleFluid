/** @file EqmomPopulationFilm.cc
 * @brief Frozen film coefficients, finite active set, allocations, and native stock reconciliation.
 */
#include "MoM/details/EqmomPopulationFilmSolve.hh"

#include "MoM/details/EqmomSourceReceipts.hh"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <numeric>
#include <sstream>
#include <utility>

namespace SimpleFluid::Reacting::eqmom_event_detail
{
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using eqmom_source_detail::film_node_moles;
using eqmom_source_detail::FilmMaterial;
using eqmom_source_detail::OverlapOutlet;
using eqmom_source_detail::scaled_material;
using EqmomCharacteristicDetail::Terminal;
using enum EqmomEventStatus;

bool BirthBudget::select(double available_at_threshold)
{
    require(std::isfinite(available_at_threshold), IntegrationFailure, "Nonfinite EQMOM threshold balance.");
    if (available_at_threshold < 0)
        return false;
    if (available_at_threshold > maximum)
    {
        debit = maximum;
        return false;
    }
    debit = available_at_threshold;
    return true;
}

namespace
{
EqmomFilmValues evaluate_film(const EqmomImplicitFilm& law, const EqmomSecondaryPoint& point, std::uint32_t regime)
{
    const auto values = law.values(point, regime);
    require(nonnegative(values.coefficient_m_per_s) && nonnegative(values.transfer_area_m2) &&
                nonnegative(values.equilibrium_mol_per_m3),
        InvalidInput, "Invalid EQMOM frozen film properties.");
    return values;
}

struct FilmInputs
{
    std::size_t species;
    double available, molar_mass;
    bool complete_dissolution;
};

FilmInputs check_film_inputs(const SourceWork& work, const CellSpeciesState& initial)
{
    const auto& law = *work.batch.film;
    const auto& schema = work.schema;
    const auto& catalog = schema.catalog();
    const std::size_t species = catalog.index(law.species);
    for (std::size_t s = 0; s < schema.mass_fractions().size(); ++s)
        require((schema.mass_fractions()[s] > 0) == (s == species), InvalidInput,
            "EQMOM implicit film requires a pure transferred species.");
    require(catalog.allows(law.species, SpeciesPhase::Dissolved), InvalidInput,
        "The EQMOM film species must be allowed in Dissolved.");
    const double available = initial.amount(catalog, law.species, SpeciesPhase::Dissolved);
    const double molar_mass = catalog.species()[species].molarMass;
    const auto* lower_outlet =
        work.batch.lower_outlet ? std::get_if<EqmomPhaseExchange>(&*work.batch.lower_outlet) : nullptr;
    const bool complete_dissolution = lower_outlet && *lower_outlet == EqmomPhaseExchange::Dissolved;
    return {species, available, molar_mass, complete_dissolution};
}

std::size_t freeze_film_samples(const SourceWork& work, FilmCoefficientReuse* reuse, std::vector<FilmSample>& samples)
{
    if (work.overlap)
        return 0;
    const auto& law = *work.batch.film;
    const double duration_per_liquid_volume = work.batch.duration_s / law.liquid_volume_m3;
    std::size_t active = 0;
    for (const auto& point : work.pre.rule.points)
    {
        const auto values = film_values(work, point, reuse);
        const double alpha =
            (duration_per_liquid_volume * point.weight) * values.coefficient_m_per_s * values.transfer_area_m2;
        require(nonnegative(alpha), IntegrationFailure, "Unrepresentable EQMOM film coefficient.");
        samples.push_back({alpha, values.equilibrium_mol_per_m3});
        active += alpha > 0;
    }
    return active;
}

double recenter_film_samples(
    const SourceWork& work, const FilmInputs& inputs, const Sum& released, std::span<FilmSample> samples)
{
    const auto& law = *work.batch.film;
    const auto available = inputs.available;
    const auto molar_mass = inputs.molar_mass;
    const auto complete_dissolution = inputs.complete_dissolution;
    // Solve directly for the concentration sample D0 + theta*(D1-D0).
    // Exhausted donors and the conditional birth debit are full-step amounts.
    const bool midpoint = work.record.stage == EqmomReplayStage::FilmAndBirths;
    const double theta = midpoint ? .5 : 1.;
    double largest_alpha = 1;
    for (const auto& sample : samples)
        if (!sample.exhausted)
            largest_alpha = std::max(largest_alpha, sample.alpha);
    Sum denominator, dissolved_endpoint;
    denominator += 1 / largest_alpha;
    dissolved_endpoint += available / largest_alpha;
    for (const double part : released.components())
        dissolved_endpoint += (theta * part) / largest_alpha;
    for (const auto& sample : samples)
        if (!sample.exhausted)
        {
            const double coefficient = (theta * sample.alpha) / largest_alpha;
            denominator += coefficient;
            add_product(dissolved_endpoint, coefficient * law.liquid_volume_m3, sample.equilibrium);
        }
    const double solved = dissolved_endpoint.value() / denominator.value();
    require(nonnegative(solved), IntegrationFailure, "Unrepresentable EQMOM implicit dissolved endpoint.");

    for (std::size_t i = 0; i < samples.size(); ++i)
    {
        auto& local = samples[i];
        if (local.exhausted || !(local.alpha > 0))
            continue;
        const auto& p = work.pre.rule.points[i];
        // Recenter at this sample's equilibrium to retain the transfer even
        // when the rounded dissolved endpoint is indistinguishable from equilibrium.
        const double response = (local.alpha / largest_alpha) / denominator.value();
        Sum transfer;
        transfer += response * std::fma(-law.liquid_volume_m3, local.equilibrium, available);
        for (const double part : released.components())
            add_product(transfer, response, theta * part);
        for (const auto& other : samples)
            if (!other.exhausted)
            {
                const double difference = (other.equilibrium - local.equilibrium) * law.liquid_volume_m3;
                add_product(transfer, response * (theta * other.alpha), difference);
            }
        local.amount = transfer.value();
        local.mass = std::fma(local.amount / p.weight, molar_mass, p.physical_mass_kg);
        require(std::isfinite(local.mass), IntegrationFailure, "EQMOM implicit film resize is nonfinite.");
        if (!complete_dissolution && local.mass < 0)
            throw Failure{SpeciesDonorOverdraw, "EQMOM implicit film exceeds the original bubble mass.",
                EqmomDonorShortfall{p.segment_index, i, law.species, SpeciesPhase::Dispersed, -local.amount,
                    p.weight * (p.physical_mass_kg / molar_mass)}};
    }
    return midpoint ? std::fma(2., solved, -available) : solved;
}

std::size_t cap_exhausted_samples(
    const SourceWork& work, double molar_mass, std::span<FilmSample> samples, Sum& released)
{
    std::size_t capped = 0;
    for (std::size_t i = 0; i < samples.size(); ++i)
    {
        auto& sample = samples[i];
        if (sample.exhausted || !(sample.alpha > 0))
            continue;
        const auto& p = work.pre.rule.points[i];
        const double inventory = p.weight * (p.physical_mass_kg / molar_mass);
        if (sample.mass <= 0 || sample.amount <= -inventory)
        {
            sample.exhausted = true;
            sample.mass = 0.;
            sample.amount = -inventory;
            released += inventory;
            ++capped;
        }
    }
    return capped;
}

double solve_frozen_film(
    const SourceWork& work, const FilmInputs& inputs, std::size_t active, std::span<FilmSample> samples)
{
    Sum released;
    // Recenter at each equilibrium with the birth debit still separate from
    // the original stock, including after complete dissolution of a sample.
    released += -work.budget.debit;
    double solved = inputs.available;
    while (active > 0)
    {
        solved = recenter_film_samples(work, inputs, released, samples);
        const auto prior_active = active;
        if (inputs.complete_dissolution)
            active -= cap_exhausted_samples(work, inputs.molar_mass, samples, released);
        // Replacing an unlimited withdrawal with the available inventory
        // lowers the dissolved solution, so exhausted samples remain exhausted.
        if (active == prior_active)
            break;
        if (active == 0)
        {
            Sum endpoint = released;
            endpoint += inputs.available;
            solved = endpoint.value();
            require(nonnegative(solved), IntegrationFailure, "Unrepresentable EQMOM implicit dissolved endpoint.");
        }
    }
    return solved;
}

double solve_conditional_samples(
    SourceWork& work, const FilmInputs& inputs, std::size_t active, std::span<FilmSample> samples)
{
    const auto& law = *work.batch.film;
    const double threshold = *work.batch.birth_equilibrium_mol_per_m3;
    for (std::size_t i = 0; i < samples.size(); ++i)
    {
        auto& sample = samples[i];
        if (sample.alpha == 0)
            continue;
        const auto& point = work.pre.rule.points[i];
        // The switch fixes the final stock, even when the film samples its midpoint.
        double drive = law.liquid_volume_m3 * (threshold - sample.equilibrium);
        if (work.record.stage == EqmomReplayStage::FilmAndBirths)
            drive = std::midpoint(drive, std::fma(-law.liquid_volume_m3, sample.equilibrium, inputs.available));
        sample.amount = sample.alpha * drive;
        sample.mass = std::fma(sample.amount / point.weight, inputs.molar_mass, point.physical_mass_kg);
    }
    Sum residual, released;
    residual += work.budget.threshold_increment;
    if (inputs.complete_dissolution &&
        cap_exhausted_samples(work, inputs.molar_mass, samples, released) == samples.size())
        residual += -work.pre.moles[inputs.species];
    else
        for (const auto& sample : samples)
            residual += sample.amount;
    if (work.budget.select(-residual.value()))
    {
        for (const auto& sample : samples)
            require(nonnegative(sample.mass), SpeciesDonorOverdraw, "EQMOM film exceeds original donor mass.");
        return law.liquid_volume_m3 * threshold;
    }
    // Only the threshold branch owns the provisional allocations.
    for (auto& sample : samples)
        sample.exhausted = false;
    return solve_frozen_film(work, inputs, active, samples);
}

struct FilmAllocations
{
    Sum net;
    bool all_exit_lower;
};

// Near a smooth support exit the Hermite survival is quadratic in the
// distance d to the edge. Its fractional loss rate scales as 1/d, which
// is not integrable against a Beta endpoint of shape <= 1. A sharp cut
// also removes a boundary layer of measure proportional to d^shape.
// Refitting the depleted tail would expose it to this loss a second time.
bool preserve_film_donors(const SourceWork& work)
{
    if (!work.measure.subdivided || !work.measure.fixed_law || work.base ||
        !work.batch.film->values.target<eqmom_source_detail::FrozenMassFilmLaw>())
        return false;
    const auto& schema = work.schema;
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const auto& inverted = work.pre.inversion.segments[r];
        if (!schema.segment_is_cubic_beta1(r) || !inverted.active_components)
            continue;
        const auto& c = inverted.components.front();
        if (c.width > 0. && std::min(c.local_mean, 1. - c.local_mean) <= c.width)
            return true;
    }
    return false;
}

FilmAllocations allocate_film_routes(SourceWork& work, const FilmInputs& inputs,
    std::span<const EqmomSecondaryPoint> points, std::span<const FilmSample> samples, bool grouped)
{
    const auto& schema = work.schema;
    const auto species = inputs.species;
    const auto molar_mass = inputs.molar_mass;
    const auto complete_dissolution = inputs.complete_dissolution;
    FilmMaterial material;
    Sum net;
    const EqmomTransferCounterpart dissolved_counterpart = EqmomPhaseExchange::Dissolved;
    std::vector<double> packet(work.pre.moles.size());
    const double lower_mass = schema.segments().front().lower_mass_kg;
    bool all_exit_lower = work.overlap.has_value() || complete_dissolution ||
                          schema.lower_boundary_policy() == EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum;
    // After subdivision keep the certified continuous panel destinations
    // together through the window, including both sides of each split.
    const auto base_size = grouped && preserve_film_donors(work) ? 0 : (work.base ? work.base_points : points.size());
    require(base_size <= points.size(), IntegrationFailure, "Missing EQMOM cohort donors.");
    const auto prior = points.size() - base_size;
    auto* successor = work.measure.end;
    if (successor)
        successor->atoms.reserve(prior);
    for (std::size_t i = 0; i < samples.size(); ++i)
    {
        // Continuous panels and base Diracs are a positive prefix. Snapshot
        // it before adding any cohort contribution, even for an empty base.
        if (successor && i == base_size)
            values(work.endpoint, successor->base.moments);
        const bool cohort = i >= base_size;
        const auto& p = points[i];
        const auto& local = samples[i];
        if (!(local.alpha > 0))
        {
            all_exit_lower = false;
            work.retain(p.segment_index, p.local_coordinate, p.weight);
            if (cohort)
                successor->atoms.push_back({p.segment_index, p.physical_mass_kg, p.weight});
            continue;
        }
        const double amount = local.amount;
        const double mass = local.mass;
        if (work.overlap && mass == p.physical_mass_kg)
        {
            all_exit_lower = false;
            work.retain(p.segment_index, p.local_coordinate, p.weight);
            if (cohort)
                successor->atoms.push_back({p.segment_index, p.physical_mass_kg, p.weight});
            continue;
        }
        work.exact_film_identity = false;
        // In a continuous panel, dividing a rounded native tail packet by
        // its tiny weight can lose the accuracy of the per-bubble solve.
        const double per_bubble = grouped ? local.per_bubble_amount : amount / p.weight;
        if (!agrees((mass - p.physical_mass_kg) / molar_mass, per_bubble, roundoff,
                std::abs(p.physical_mass_kg / molar_mass)))
        {
            if (!grouped)
                throw Failure{IntegrationFailure, "EQMOM film resize does not represent the solved material exchange."};
            std::ostringstream diagnostic;
            diagnostic.precision(17);
            diagnostic << "EQMOM film resize does not represent the solved material exchange. "
                       << "count=" << p.weight << " old_kg=" << p.physical_mass_kg << " new_kg=" << mass
                       << " native_moles=" << amount << " moles_per_bubble=" << per_bubble
                       << " start_s=" << work.batch.start_time_s << " dt_s=" << work.batch.duration_s;
            throw Failure{IntegrationFailure, std::move(diagnostic).str()};
        }
        work.debit(p.segment_index, p.local_coordinate, p.weight);
        const eqmom_source_detail::EqmomMassAbscissa start(p.physical_mass_kg), finish(mass);
        const auto route =
            work.overlap ? std::optional{work.overlap->route(p.segment_index, start, finish, p.weight)} : std::nullopt;
        const bool lower_exit = route ? route->outlet == OverlapOutlet::Lower : mass < lower_mass;
        const bool upper_exit = route && route->outlet == OverlapOutlet::Upper;
        if (route && lower_exit && mass > 0)
            require(complete_dissolution, MissingBoundaryOutlet,
                "EQMOM overlap film lower exit requires a dissolved outlet.");
        const auto destination = schema.owning_segment(mass);
        all_exit_lower &= lower_exit || (complete_dissolution && mass == 0);
        EqmomFrozenAllocationReceipt resize{
            EqmomAllocationKind::Film, p.weight, p.segment_index, {}, p.physical_mass_kg, 0, mass};
        if (grouped)
        {
            material.add(p.weight, p.physical_mass_kg, mass, lower_mass, route.has_value());
            if (work.retain_replay)
            {
                packet[species] = film_node_moles(schema, species, p.weight, mass - p.physical_mass_kg);
                work.receipt(std::move(resize), &dissolved_counterpart, packet);
            }
        }
        else
        {
            packet[species] = amount;
            work.material(std::move(resize), dissolved_counterpart, 0, packet, false);
            net += amount;
        }

        if (grouped && mass > 0 && lower_exit)
        {
            work.outlet += p.weight;
            EqmomFrozenAllocationReceipt terminal{
                EqmomAllocationKind::LowerOutlet, p.weight, p.segment_index, {}, mass};
            if (work.retain_replay)
                packet[species] = film_node_moles(schema, species, p.weight, -mass);
            work.receipt(std::move(terminal), &dissolved_counterpart, packet, true);
        }
        else if (route && !lower_exit)
        {
            const auto record_route = [&](std::optional<std::size_t> target, double weight)
            {
                const auto recipient = target.value_or(schema.segments().size() - 1);
                const bool forward = p.segment_index < recipient;
                for (std::size_t join = std::min(p.segment_index, recipient);
                    join < std::max(p.segment_index, recipient); ++join)
                {
                    const double crossing_mass = work.overlap->crossing_mass_kg(join, start, finish);
                    (forward ? work.forward : work.backward)[join] += weight;
                    (forward ? work.forward_kg : work.backward_kg)[join].add({weight, crossing_mass});
                    work.net_kg[join].add({forward ? weight : -weight, crossing_mass});
                }
                if (work.retain_replay)
                    work.receipt({EqmomAllocationKind::FilmDestination, weight, p.segment_index, target,
                        p.physical_mass_kg, 0, mass});
            };
            if (upper_exit)
            {
                if (p.segment_index + 1 < schema.segments().size())
                    record_route(std::nullopt, p.weight);
                work.terminal(Terminal::Upper, mass, p.weight, p.segment_index, false);
            }
            else
                route->for_each_segment(
                    [&](std::size_t target, const auto& branch)
                    {
                        const auto y = local.receiver.coordinate(work.overlap->coordinate(target), finish);
                        branch.for_each(
                            [&](double weight)
                            {
                                work.produce(target, y, weight);
                                if (cohort)
                                    successor->atoms.push_back({target, mass, weight});
                                record_route(target, weight);
                            });
                    });
        }
        else if (mass > 0)
            work.product(mass, p.weight, p.segment_index, false);
        else
            work.terminal(Terminal::Lower, mass, p.weight, p.segment_index, false);

        // With grouped film, only an upper exit reserves original inventory outside the shared dissolved route.
        if (!grouped || (route ? upper_exit : !destination && mass >= lower_mass))
        {
            const double from_original = destination ? std::max(0., p.physical_mass_kg - mass) : p.physical_mass_kg;
            if (local.exhausted)
                work.family.reserved_debit[species] += -amount;
            else
                work.reserve_original_material(scaled_material(work.schema, p.weight, from_original));
        }
        if (route)
            continue;
        if (mass > p.physical_mass_kg)
            for (std::size_t r = p.segment_index + 1; r < schema.segments().size(); ++r)
            {
                if (mass < schema.segments()[r].lower_mass_kg)
                    break;
                work.forward[r - 1] += p.weight;
            }
        else if (destination != p.segment_index)
            for (std::size_t r = p.segment_index; r > 0 && mass < schema.segments()[r].lower_mass_kg; --r)
                work.backward[r - 1] += p.weight;
    }
    if (successor)
    {
        if (!prior)
            values(work.endpoint, successor->base.moments);
        if (work.exact_film_identity && work.base)
            *successor = *work.measure.start;
        else if (work.exact_film_identity)
        {
            successor->base = work.pre.moments;
            successor->atoms.clear();
        }
        // A refreshed stage may later observe packet weight. Only a
        // window with an immutable mass/regime law permits exact grouping.
        if (prior && successor->bands.empty() && work.measure.fixed_law &&
            work.batch.film->values.target<eqmom_source_detail::FrozenMassFilmLaw>())
            coalesce_cohorts(*successor, *work.measure.cache);
    }
    if (grouped)
    {
        auto groups = material.groups(schema, species);
        for (std::size_t i = 0; i < groups.size(); ++i)
        {
            packet[species] = groups[i].family_moles;
            work.exchange(packet, dissolved_counterpart);
            net += packet[species];
            if (work.compact)
                work.compact->grouped_exchanges[i] = {species, packet[species]};
        }
        if (work.retain_replay)
            work.record.dissolved_film->grouped_material = groups;
    }
    return {net, all_exit_lower};
}

void audit_film_balance(SourceWork& work, const FilmInputs& inputs, const Sum& net, double solved)
{
    const auto available = inputs.available;
    const auto species = inputs.species;
    const auto complete_dissolution = inputs.complete_dissolution;
    Sum audited;
    audited += available;
    for (const double part : net.components())
        audited += -part;
    require(agrees(audited.value(), solved, roundoff, available), InconsistentEndpoint,
        "EQMOM film exchange disagrees with the shared dissolved solve.");
    if (work.budget.debit > 0)
    {
        Sum requested;
        if (net.value() > 0)
            requested.append(net);
        requested += work.budget.debit;
        auto excess = requested;
        excess += -available;
        if (excess.value() > 0)
            throw Failure{SpeciesDonorOverdraw, "Conditional EQMOM births exceed the original dissolved donor.",
                EqmomDonorShortfall{
                    {}, {}, work.batch.film->species, SpeciesPhase::Dissolved, requested.value(), available}};
    }
    if (complete_dissolution || work.overlap || work.budget.maximum > 0)
    {
        // Only net uptake from the jointly solved film exchange is an
        // original dissolved donor reservation. Later births reserve separately.
        auto& reserved = work.dissolved.reserved_debit[species];
        reserved = {};
        if (net.value() > 0)
            reserved.append(net);
    }
}

void reconcile_exhausted_family(SourceWork& work, const FilmInputs& inputs)
{
    const auto species = inputs.species;
    const auto complete_dissolution = inputs.complete_dissolution;
    // Each frozen donor has exited. The film and outlet packets partition
    // its sampled inventory, while the native stock owns the exact debit.
    const double original = work.pre.moles[species];
    Sum partition;
    partition.append(work.family.debit[species]);
    for (const double part : work.family.credit[species].components())
        partition += -part;
    require(agrees(work.family.reserved_debit[species].value(), original, roundoff) &&
                agrees(partition.value(), original, roundoff),
        InconsistentEndpoint, "EQMOM film and outlet packets do not account for the exhausted original stock.");
    work.family.credit[species] = Sum{};
    work.family.debit[species] = Sum{};
    work.family.debit[species] += original;
    work.family.reserved_debit[species] = work.family.debit[species];
    if (complete_dissolution || work.overlap)
    {
        work.dissolved.credit[species] = work.family.debit[species];
        if (work.retain_replay)
            work.record.dissolved_film->exhausted_original_stock = true;
    }
}
} // namespace

bool FilmCoefficientReuse::begin(const EqmomImplicitFilm& film)
{
    // A library that cannot recognize hidden RTTI across images simply uses
    // the supplied callback with its ordinary evaluation semantics.
    const auto* law = film.values.target<eqmom_source_detail::FrozenMassFilmLaw>();
    const int rounding = std::fegetround();
    if (!law || rounding == -1 || (law_ && (species_ != film.species || rounding_ != rounding || !law_->matches(*law))))
    {
        // A refreshed environment or opaque callback ends the old lifetime.
        // Evaluate this stage directly and allow a later one to start fresh.
        table_.reset();
        law_.reset();
        return false;
    }
    collect_ = window_ || !law_;
    law_ = *law;
    species_ = film.species;
    rounding_ = rounding;
    return true;
}

EqmomFilmValues FilmCoefficientReuse::values(
    const EqmomImplicitFilm& law, const EqmomSecondaryPoint& point, std::uint32_t regime)
{
    const std::size_t buckets = window_ ? window_buckets : comparison_buckets;
    if (!table_)
        table_ = window_ ? std::make_unique_for_overwrite<Bucket[]>(window_buckets)
                         : std::make_unique_for_overwrite<Bucket[]>(comparison_buckets);
    const auto bits = std::bit_cast<std::uint64_t>(point.physical_mass_kg);
    auto hash = bits ^ (static_cast<std::uint64_t>(regime) << 32);
    hash ^= hash >> 33;
    hash *= 0xff51afd7ed558ccdULL;
    hash ^= hash >> 33;
    auto& bucket = table_[hash & (buckets - 1)];
    for (const auto& entry : std::span{bucket.entries}.first(bucket.size))
        if (entry.mass_bits == bits && entry.regime == regime)
            return entry.values;
    const auto values = evaluate_film(law, point, regime);
    if (collect_)
    {
        // FIFO replacement bounds the probe count even when the working
        // set exceeds capacity. A failed evaluation leaves the bucket intact.
        bucket.entries[bucket.next] = {bits, regime, values};
        bucket.next = (bucket.next + 1) % ways;
        if (bucket.size < ways)
            ++bucket.size;
    }
    return values;
}

EqmomFilmValues film_values(const SourceWork& work, const EqmomSecondaryPoint& point, FilmCoefficientReuse* reuse)
{
    const auto regime = work.schema.segments()[point.segment_index].law_regime_tag;
    const auto& law = *work.batch.film;
    return reuse ? reuse->values(law, point, regime) : evaluate_film(law, point, regime);
}

void film(SourceWork& work, const CellSpeciesState& initial, FilmCoefficientReuse* reuse)
{
    work.exact_film_identity = work.overlap.has_value();
    const auto inputs = check_film_inputs(work, initial);
    const auto& law = *work.batch.film;
    auto& budget = work.budget;
    if (const auto threshold = work.batch.birth_equilibrium_mol_per_m3)
    {
        require(!work.overlap || inputs.complete_dissolution, InvalidInput,
            "Conditional EQMOM overlap film requires a dissolved lower outlet.");
        budget.maximum = maximum_birth_debit(work.schema, work.batch, inputs.molar_mass);
        budget.threshold_increment = std::fma(law.liquid_volume_m3, *threshold, -inputs.available);
    }
    if (reuse && !reuse->begin(law))
        reuse = nullptr;
    std::vector<FilmSample> samples;
    const auto active = freeze_film_samples(work, reuse, samples);

    const bool coupled = budget.maximum > 0;
    const bool reachable = budget.threshold_increment <= work.pre.moles[inputs.species];
    if (active == 0 && (!work.overlap || work.pre.number == 0))
    {
        if (coupled && reachable)
            budget.select(-budget.threshold_increment);
        budget.endpoint = inputs.available - budget.debit;
        for (std::size_t k = 0; k < work.endpoint.size(); ++k)
            work.endpoint[k] += work.pre.moments.moments[k];
        return;
    }

    if ((inputs.complete_dissolution || work.overlap || coupled) && work.retain_replay)
        work.record.dissolved_film = EqmomDissolvedFilmReceipt{law.species};

    // A physical lower cut can skip the off-branch root even when the
    // combined inventory cannot reach the birth threshold.
    const bool coupled_panels =
        coupled &&
        (work.overlap || (inputs.complete_dissolution &&
                             work.schema.lower_boundary_policy() == EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum));
    double solved = 0;
    if (!coupled_panels)
        solved = coupled && reachable ? solve_conditional_samples(work, inputs, active, samples)
                                      : solve_frozen_film(work, inputs, active, samples);
    std::vector<EqmomSecondaryPoint> continuous_points;
    std::span<const EqmomSecondaryPoint> points = work.pre.rule.points;
    if ((!coupled || coupled_panels) &&
        solve_continuous_film(work, inputs.species, inputs.available, inputs.complete_dissolution, reuse, solved,
            continuous_points, samples, coupled ? &budget : nullptr))
    {
        points = continuous_points;
        if (work.retain_replay)
            work.record.dissolved_film->includes_lower_outlet = true;
    }

    const auto allocations = allocate_film_routes(work, inputs, points, samples, !continuous_points.empty());
    if (work.overlap && work.retain_replay)
        work.record.dissolved_film->retention = std::move(work.overlap->retention);
    budget.endpoint = solved;
    audit_film_balance(work, inputs, allocations.net, solved + budget.debit);
    if (allocations.all_exit_lower)
        reconcile_exhausted_family(work, inputs);
}
} // namespace SimpleFluid::Reacting::eqmom_event_detail
