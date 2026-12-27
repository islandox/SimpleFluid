/** @file EqmomPopulationEvents.cc
 * @brief Frozen state, shared ledgers, and chronological EQMOM population source trials.
 */
#include "MoM/details/EqmomPopulationEventWork.hh"

#include "MoM/details/EqmomSourceReceipts.hh"

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting::eqmom_source_detail
{
void FilmTransfer::add(const EqmomPopulationSchema& schema, const EqmomOverlap& overlap, std::size_t donor,
    double before, double after, double weight, bool atom)
{
    add(schema, overlap, donor, FilmGeometry(before, after), weight, atom);
}

void FilmTransfer::add(const EqmomPopulationSchema& schema, const EqmomOverlap& overlap, std::size_t donor,
    const FilmGeometry& geometry, double weight, bool atom)
{
    const double before = geometry.start.kg(), after = geometry.finish.kg();
    if (occupied_exit || after == before || weight == 0.)
        return;
    const auto segments = schema.segments();
    if (after >= segments[donor].upper_mass_kg || after <= segments[donor].lower_mass_kg)
    {
        occupied_exit = true;
        return;
    }
    const bool forward = after > before;
    if (forward ? !schema.join_has_overlap(donor) : !donor || !schema.join_has_overlap(donor - 1))
        return;
    const auto target = forward ? donor + 1 : donor - 1;
    if (forward ? after <= segments[target].lower_mass_kg : after >= segments[target].upper_mass_kg)
        return;

    if (atom)
        mass_bound.add({weight, after});

    // Lift before the Hermite split. Restore the units only on the sum so even
    // corrections below the native lattice contribute to the same decision.
    const int shift = std::max(0, -std::ilogb(weight));
    const double unit = std::scalbn(1., -shift);
    const auto receiver = overlap.coordinate(target);
    const double y = geometry.coordinate(receiver);
    width = schema.moment_width(target);
    overlap.route(donor, geometry.start, geometry.finish, std::scalbn(weight, shift))
        .for_each(
            [&](std::size_t r, double count)
            {
                if (r != target)
                    return;
                if (receiver.cubic_beta1())
                {
                    const auto packet = receiver.native_packet(y, count);
                    for (std::size_t k = 0; k < width; ++k)
                        moments[k].add({unit, packet[k]});
                    return;
                }
                // A Gamma coordinate can exceed one. Keep the exponent
                // separate through the raw powers even for a lifted count.
                moments[0].add({unit, count});
                moments[1].add({unit, count, y});
                moments[2].add({unit, count, y, y});
                if (width == 5)
                {
                    moments[3].add({unit, count, y, y, y});
                    moments[4].add({unit, count, y, y, y, y});
                }
            });
}

bool FilmTransfer::retain(double floor) const
{
    if (occupied_exit)
        return false;
    if (floor > 0 && mass_bound.value() < floor)
        return true;
    return std::ranges::any_of(
        std::span{moments}.first(width), [](const auto& moment) { return !std::isnormal(moment.value()); });
}
} // namespace SimpleFluid::Reacting::eqmom_source_detail

namespace SimpleFluid::Reacting::eqmom_event_detail
{
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using eqmom_coordinate_detail::ScaledMass;
using eqmom_source_detail::EqmomOverlap;
using eqmom_source_detail::OverlapOutlet;
using eqmom_source_detail::scaled_material;
using EqmomCharacteristicDetail::Characteristic;
using EqmomCharacteristicDetail::Terminal;
using enum EqmomEventStatus;

void require(bool condition, EqmomEventStatus status, const char* message)
{
    if (!condition)
        throw Failure{status, message};
}

bool nonnegative(double value)
{
    return std::isfinite(value) && value >= 0;
}

bool agrees(double a, double b, double tolerance, double scale)
{
    return std::isfinite(a) && std::isfinite(b) &&
           std::abs(a - b) <= tolerance * std::max({std::abs(a), std::abs(b), scale});
}

void add_product(Sum& sum, double a, double b)
{
    const double product = a * b;
    require(std::isfinite(product), IntegrationFailure, "Nonfinite EQMOM source product.");
    sum += product;
    sum += std::fma(a, b, -product);
}

std::vector<double> values(const MomentSums& sums)
{
    std::vector<double> result;
    values(sums, result);
    return result;
}

void values(const MomentSums& sums, std::vector<double>& result)
{
    result.clear();
    result.reserve(sums.size());
    for (const auto& sum : sums)
    {
        require(std::isfinite(sum.value()), IntegrationFailure, "Nonfinite EQMOM source total.");
        result.push_back(sum.value());
    }
}

double local_upper(const EqmomSegmentSpec& segment)
{
    return segment.kernel == EqmomKernelKind::Beta ? 1 : std::numeric_limits<double>::infinity();
}

namespace
{
void add_atom_to_block(
    const EqmomSegmentCoordinate& coordinate, std::span<Sum> block, double y, double count, std::span<Sum> paired = {})
{
    if (coordinate.cubic_beta1())
    {
        const auto packet = coordinate.native_packet(y, count);
        for (std::size_t k = 0; k < block.size(); ++k)
        {
            require(std::isfinite(packet[k]), IntegrationFailure, "Nonfinite native EQMOM source packet.");
            block[k] += packet[k];
            if (!paired.empty())
                paired[k] += packet[k];
        }
        return;
    }
    auto term = ScaledMass::product({count});
    for (std::size_t k = 0; k < block.size(); ++k)
    {
        const double amount = term.in_units(0);
        require(std::isfinite(amount), IntegrationFailure, "Nonfinite EQMOM source moment product.");
        term.append_to(block[k], 0);
        if (!paired.empty())
            term.append_to(paired[k], 0);
        term = term.times(y);
    }
}
} // namespace

void add_atom(const EqmomSegmentCoordinate& coordinate, std::span<Sum> block, double y, double count)
{
    add_atom_to_block(coordinate, block, y, count);
}

void add_atom(const EqmomPopulationSchema& schema, std::span<Sum> sums, std::size_t r, double y, double count)
{
    add_atom_to_block(
        EqmomSegmentCoordinate{schema, r}, sums.subspan(schema.moment_offset(r), schema.moment_width(r)), y, count);
}

void add_raw_moments(const EqmomPopulationSchema& schema, MomentSums& sums, std::size_t r, const RawMoments& raw)
{
    const auto block = EqmomSegmentCoordinate{schema, r}.project_raw_moments(raw);
    for (std::size_t k = 0; k < schema.moment_width(r); ++k)
        sums[schema.moment_offset(r) + k] += block[k];
}

void sort_cuts(Cuts& cuts)
{
    std::ranges::sort(cuts);
    cuts.erase(std::unique(cuts.begin(), cuts.end()), cuts.end());
}

void cut(Cuts& cuts, double lower, double upper, double candidate)
{
    if (lower < candidate && candidate < upper)
        cuts.push_back(candidate);
}

std::vector<Measure> panel_rule(const EqmomPopulationSchema& schema, std::size_t r,
    const EqmomPrimaryComponent& component, double lower, double upper, bool atom, unsigned refinement,
    bool cluster_upper)
{
    if (atom)
        return {{component.local_mean, component.weight}};
    try
    {
        const auto coordinate = EqmomSegmentCoordinate{schema, r};
        return eqmom_source_detail::positive_rule(
            schema.segments()[r].kernel, component, lower, upper, coordinate, refinement, cluster_upper);
    }
    catch (const std::invalid_argument& error)
    {
        throw Failure{IntegrationFailure, error.what()};
    }
}

bool same_signature(std::span<const double> old, std::span<const double> newer, double tolerance)
{
    return std::ranges::equal(old, newer, [=](double a, double b) { return agrees(a, b, tolerance); });
}

bool same_routed_signature(std::span<const double> coarse, std::span<const double> fine, double tolerance,
    std::size_t orders, double number, double mass_kg, int shift)
{
    if (coarse.size() != fine.size() || orders > fine.size() || fine.size() - orders < 5 ||
        !same_signature(coarse.first(orders), fine.first(orders), tolerance))
        return false;
    // Use the frozen dispersed inventory, excluding dissolved material which
    // may be much larger. Never compare a packet count to a mass in kg.
    const auto floor = [shift](double stock)
    {
        const double lifted = std::scalbn(1.e-12 * stock, shift);
        return std::isfinite(lifted) && lifted > 0 ? lifted : 0.;
    };
    const double counts = floor(number), kg = floor(mass_kg);
    const auto material = fine.size() - 5;
    for (auto i = orders; i < fine.size(); ++i)
    {
        const double a = coarse[i], b = fine[i];
        // Joins alternate count and kg. Material ends in lower count,
        // lower kg and upper count after the two directional kg changes.
        const bool count = i < material ? (i - orders) % 2 == 0 : i == material + 2 || i == material + 4;
        if ((a == 0) != (b == 0) || (a != 0 && std::signbit(a) != std::signbit(b)) ||
            !agrees(a, b, tolerance, count ? counts : kg))
            return false;
    }
    return true;
}

namespace
{
SpeciesPhase exchange_phase(EqmomPhaseExchange phase)
{
    switch (phase)
    {
        case EqmomPhaseExchange::Dissolved:
            return SpeciesPhase::Dissolved;
        case EqmomPhaseExchange::BulkGas:
            return SpeciesPhase::Resolved;
    }
    throw Failure{InvalidInput, "Invalid EQMOM phase counterpart."};
}

std::vector<double> native_stock(const EqmomPopulationSchema& schema, const CellSpeciesState& species)
{
    species.validate(schema.catalog());
    std::vector<double> moles;
    moles.reserve(schema.catalog().species().size());
    for (const auto& s : schema.catalog().species())
        moles.push_back(species.amount(schema.catalog(), s.id, SpeciesPhase::Dispersed, schema.population()));
    return moles;
}

ClosureStorage freeze(const EqmomPopulationSchema& schema, const EqmomPopulationState& state, std::vector<double> moles)
{
    const double scaled_mass = schema.scaled_mass(moles);
    auto moments = eqmom_unpack_moments(schema, state.number, moles, state.shape);
    auto inversion = invert_eqmom_moments(schema, moments);
    require(inversion.valid(), InvalidState, "EQMOM source predecessor inversion is inadmissible.");
    auto rule = build_eqmom_quadrature(schema, moments, inversion);
    return {{schema.fingerprint(), state, std::move(moles), scaled_mass, std::move(inversion)}, std::move(moments),
        std::move(rule)};
}

void validate_batch(
    const EqmomPopulationSchema& schema, const EqmomEventBatch& batch, const EqmomSourceControls& controls)
{
    constexpr unsigned max_admitted_panel_refinements = 8;
    const double end = batch.start_time_s + batch.duration_s;
    require(batch.family_fingerprint == schema.fingerprint() && std::isfinite(batch.start_time_s) &&
                batch.duration_s > 0 && std::isfinite(end) && end > batch.start_time_s &&
                std::isfinite(batch.bulk_volume_m3) && batch.bulk_volume_m3 > 0,
        InvalidInput, "Invalid EQMOM event batch provenance, time or volume.");
    require(controls.integration_relative_tolerance >= roundoff && controls.integration_relative_tolerance < 1 &&
                controls.max_panel_refinements <= max_admitted_panel_refinements &&
                nonnegative(controls.minimum_overlap_transfer_mass_kg),
        InvalidInput, "Invalid EQMOM panel integration controls.");
    require(!schema.has_overlap() || !batch.growth, InvalidInput,
        "EQMOM overlap uses implicit film; characteristic growth requires hard cuts.");
    require(batch.collision_measure == EqmomCollisionMeasure::Continuous ||
                (batch.collision_measure == EqmomCollisionMeasure::Secondary && !batch.growth && !batch.disappearance),
        InvalidInput, "Secondary EQMOM collisions exclude characteristic growth and independent disappearance.");
    if (batch.birth_equilibrium_mol_per_m3)
        require(batch.film && nonnegative(*batch.birth_equilibrium_mol_per_m3), InvalidInput,
            "Conditional EQMOM birth requires a film law and a finite nonnegative equilibrium.");
    if (batch.film)
    {
        require(!batch.growth && !batch.disappearance, InvalidInput,
            "EQMOM implicit film is incompatible with growth or disappearance.");
        require(batch.film->values && std::isfinite(batch.film->liquid_volume_m3) && batch.film->liquid_volume_m3 > 0,
            InvalidInput, "Invalid EQMOM frozen film law or liquid volume.");
    }
    const auto valid_bounds = [&](std::span<const double> bounds)
    { return bounds.size() == schema.segments().size() && std::ranges::all_of(bounds, nonnegative); };
    const auto& c = batch.coalescence;
    require(nonnegative(c.constant) && nonnegative(c.additive) && nonnegative(c.support_bound) &&
                (!c.kernel || (!(c.constant > 0) && !(c.additive > 0))) && (!c.segment_pair_bound || c.kernel),
        InvalidInput, "Invalid EQMOM coalescence kernel configuration.");
    if (batch.breakup)
    {
        const auto& b = *batch.breakup;
        require(b.frequency && valid_bounds(b.support_bounds) &&
                    (static_cast<bool>(b.daughter_density) == b.daughters.empty()) &&
                    std::ranges::all_of(b.daughters,
                        [](const auto& d) { return d.fraction > 0 && d.fraction < 1 && nonnegative(d.probability); }),
            InvalidInput, "Invalid EQMOM breakup law or support certificate.");
    }
    if (batch.disappearance)
        require(batch.disappearance->frequency && valid_bounds(batch.disappearance->support_bounds), InvalidInput,
            "Invalid EQMOM disappearance law or support certificate.");
    if (batch.growth)
    {
        const auto& g = *batch.growth;
        require(static_cast<bool>(g.rate) == g.affine.empty() &&
                    (!g.reserved_fraction || (*g.reserved_fraction >= 0 && *g.reserved_fraction <= 1)) &&
                    std::ranges::all_of(g.time_breaks_s, [](double t) { return std::isfinite(t); }) &&
                    std::ranges::all_of(g.turning_masses_kg, nonnegative),
            InvalidInput, "Invalid EQMOM growth law or participation fraction.");
        for (std::size_t i = 0; i < g.affine.size(); ++i)
        {
            const auto& law = g.affine[i];
            const auto previous = std::span{g.affine}.first(i);
            require(nonnegative(law.reference_mass_kg) && std::isfinite(law.speed_kg_per_s) &&
                        std::isfinite(law.slope_per_s) &&
                        std::ranges::find(previous, law.law_regime_tag, &EqmomAffineGrowth::law_regime_tag) ==
                            previous.end(),
                InvalidInput, "Invalid or duplicate EQMOM affine growth regime.");
        }
        if (!g.affine.empty())
            for (const auto& s : schema.segments())
                require(
                    std::ranges::find(g.affine, s.law_regime_tag, &EqmomAffineGrowth::law_regime_tag) != g.affine.end(),
                    InvalidInput, "An EQMOM segment is missing its affine growth regime.");
    }
}

eqmom_source_detail::NativeMaterialStep material_step(const SourceWork& work)
{
    const auto inventory = [](const Stocks& stocks, std::size_t s)
    {
        auto change = stocks.credit[s];
        for (const double debit : stocks.debit[s].components())
            change += -debit;
        return eqmom_source_detail::NativeMaterialStep::Inventory{
            change.components(), stocks.reserved_debit[s].components()};
    };
    eqmom_source_detail::NativeMaterialStep result;
    const auto species = work.external.size();
    result.family.reserve(species);
    result.dissolved.reserve(species);
    result.bulk_gas.reserve(species);
    result.external.reserve(species);
    for (std::size_t s = 0; s < species; ++s)
    {
        result.family.push_back(inventory(work.family, s));
        result.dissolved.push_back(inventory(work.dissolved, s));
        result.bulk_gas.push_back(inventory(work.bulk, s));
        result.external.push_back(work.external[s].components());
    }
    return result;
}
} // namespace

bool ClosureProof::matches(
    const EqmomPopulationSchema& schema, const EqmomPopulationState& state, std::span<const double> stocks) const
{
    const auto same_bits = [](double a, double b)
    { return std::bit_cast<std::uint64_t>(a) == std::bit_cast<std::uint64_t>(b); };
    return fingerprint == schema.fingerprint() && same_bits(population.number, state.number) &&
           population.shape.omitted_count_segment == state.shape.omitted_count_segment &&
           population.shape.omitted_mass_moment_segment == state.shape.omitted_mass_moment_segment &&
           std::ranges::equal(population.shape.extra_scalars, state.shape.extra_scalars, same_bits) &&
           std::ranges::equal(moles, stocks, same_bits);
}

Frozen ClosureView::frozen() const
{
    return {proof->moles, *moments, proof->inversion, *rule, proof->scaled_mass, proof->population.number};
}

ClosureView ClosureStorage::view() const
{
    return {&proof, &moments, &rule};
}

Stocks::Stocks(std::size_t n) : debit(n), credit(n), reserved_debit(n) {}

void Stocks::add(std::size_t s, double amount, bool reserve)
{
    if (amount > 0)
        credit[s] += amount;
    else
    {
        debit[s] += -amount;
        if (reserve)
            reserved_debit[s] += -amount;
    }
}

void CompactStepReceipts::append_to(BoussinesqSourceReceipts& result, Sum& lower_exits_total) const
{
    for (const auto& exchange : grouped_exchanges)
        if (exchange.family_moles != 0)
            result.exchanges.push_back(exchange);
    result.exchanges.insert(result.exchanges.end(), exchanges.begin(), exchanges.end());
    for (const double count : lower_exits)
        lower_exits_total += count;
    result.substeps += 1 + collision_steps;
    result.reduced_substeps += reduced + reduced_collisions;
    result.dissolved_counterparts &= dissolved_counterparts;
}

SourceWork::SourceWork(const EqmomPopulationSchema& s, const EqmomEventBatch& b, const EqmomSourceControls& c,
    const Frozen& f, bool replay, CompactStepReceipts* receipts,
    const std::optional<EqmomQuadratureRule>& thermal_anchor)
    : schema(s), batch(b), controls(c), pre(f),
      overlap(s.has_overlap() ? std::optional<EqmomOverlap>{std::in_place, s} : std::nullopt),
      overlap_rounding(overlap ? std::fegetround() : -1), endpoint(schema.total_moment_width()),
      consumed(endpoint.size()), created(endpoint.size()), expected_pairs(endpoint.size()),
      actual_pairs(endpoint.size()), family(f.moles.size()), dissolved(f.moles.size()), bulk(f.moles.size()),
      external(f.moles.size()), forward(schema.segments().size() - 1), backward(forward.size()),
      forward_kg(overlap ? forward.size() : 0), backward_kg(forward_kg.size()), net_kg(forward_kg.size()),
      retain_replay(replay), compact(receipts), material_packet(f.moles.size())
{
    if (!retain_replay)
        return;
    record.family_fingerprint = schema.fingerprint();
    record.step_id = b.step_id;
    record.substep_id = b.substep_id;
    record.start_time_s = b.start_time_s;
    record.duration_s = b.duration_s;
    record.predecessor_samples = thermal_anchor ? thermal_anchor->points : f.rule.points;
    record.predecessor_moments = f.moments;
}

void SourceWork::exchange(
    std::span<const double> packet, const EqmomTransferCounterpart& counterpart, bool reserve_family)
{
    Stocks* paired = nullptr;
    if (const auto* phase = std::get_if<EqmomPhaseExchange>(&counterpart))
        paired = exchange_phase(*phase) == SpeciesPhase::Dissolved ? &dissolved : &bulk;
    else
        require(!std::get<EqmomReservoirExchange>(counterpart).identity.empty(), InvalidInput,
            "EQMOM material exchange requires a named reservoir.");
    for (std::size_t i = 0; i < family.debit.size(); ++i)
    {
        const double moles = packet[i];
        family.add(i, moles, reserve_family);
        if (paired)
            paired->add(i, -moles);
        else
            external[i] += moles;
    }
}

void SourceWork::receipt(EqmomFrozenAllocationReceipt allocation, const EqmomTransferCounterpart* counterpart,
    std::span<const double> packet, bool grouped)
{
    if (record.stage == EqmomReplayStage::FirstCollision || record.stage == EqmomReplayStage::LastCollision)
    {
        const double weighted = .5 * allocation.count;
        require(weighted > 0 && weighted * 2 == allocation.count, IntegrationFailure,
            "Unrepresentable EQMOM half-weight collision allocation.");
        allocation.count = weighted;
    }
    if (retain_replay)
    {
        if (counterpart)
            allocation.counterpart = *counterpart;
        if (!packet.empty())
            allocation.family_mole_change.assign(packet.begin(), packet.end());
        record.allocations.push_back(std::move(allocation));
        return;
    }
    if (!compact)
        return;
    if (allocation.kind == EqmomAllocationKind::LowerOutlet)
        compact->lower_exits.push_back(allocation.count);
    if (grouped)
        return;
    const auto* phase = counterpart ? std::get_if<EqmomPhaseExchange>(counterpart) : nullptr;
    for (std::size_t s = 0; s < packet.size(); ++s)
    {
        if (packet[s] == 0)
            continue;
        compact->dissolved_counterparts &= phase && *phase == EqmomPhaseExchange::Dissolved;
        compact->exchanges.push_back({s, packet[s]});
    }
}

void SourceWork::material(EqmomFrozenAllocationReceipt allocation, const EqmomTransferCounterpart& counterpart,
    double scaled_mass_change, std::span<const double> supplied, bool reserve_family)
{
    if (supplied.empty())
    {
        eqmom_coordinate_detail::species_moles(schema, scaled_mass_change, material_packet);
        supplied = material_packet;
    }
    exchange(supplied, counterpart, reserve_family);
    receipt(std::move(allocation), &counterpart, supplied);
}

void SourceWork::reserve_original_material(double scaled_mass)
{
    eqmom_coordinate_detail::species_moles(schema, scaled_mass, material_packet);
    for (std::size_t i = 0; i < material_packet.size(); ++i)
        family.reserved_debit[i] += material_packet[i];
}

void SourceWork::retain(std::size_t segment, double local, double count)
{
    const auto coordinate = overlap ? overlap->coordinate(segment) : EqmomSegmentCoordinate{schema, segment};
    add_atom(coordinate, std::span{endpoint}.subspan(schema.moment_offset(segment), schema.moment_width(segment)),
        local, count);
}

void SourceWork::debit(std::size_t segment, double local, double count)
{
    const auto coordinate = overlap ? overlap->coordinate(segment) : EqmomSegmentCoordinate{schema, segment};
    add_atom(coordinate, std::span{consumed}.subspan(schema.moment_offset(segment), schema.moment_width(segment)),
        local, count);
}

void SourceWork::add_pair_donor(MomentSums& stock, std::size_t segment, double local, double count)
{
    const auto offset = schema.moment_offset(segment), width = schema.moment_width(segment);
    const auto coordinate = overlap ? overlap->coordinate(segment) : EqmomSegmentCoordinate{schema, segment};
    const auto stock_block = std::span{stock}.subspan(offset, width);
    const auto marginal_block = std::span{actual_pairs}.subspan(offset, width);
    // The stock uses the overlap's frozen curvature coefficient. The pair
    // marginal evaluates that coefficient in the current rounding mode.
    if (overlap && coordinate.cubic_beta1() && (overlap_rounding < 0 || std::fegetround() != overlap_rounding))
    {
        add_atom_to_block(coordinate, stock_block, local, count);
        add_atom_to_block(EqmomSegmentCoordinate{schema, segment}, marginal_block, local, count);
        return;
    }
    add_atom_to_block(coordinate, stock_block, local, count, marginal_block);
}

void SourceWork::produce(std::size_t segment, double local, double count)
{
    const auto offset = schema.moment_offset(segment), width = schema.moment_width(segment);
    const auto coordinate = overlap ? overlap->coordinate(segment) : EqmomSegmentCoordinate{schema, segment};
    add_atom_to_block(coordinate, std::span{endpoint}.subspan(offset, width), local, count,
        std::span{created}.subspan(offset, width));
}

void SourceWork::product_destination(std::size_t segment, double mass, double count)
{
    if (overlap && (retain_replay || record.stage == EqmomReplayStage::FirstCollision ||
                       record.stage == EqmomReplayStage::LastCollision))
        receipt({EqmomAllocationKind::ProductDestination, count, {}, segment, 0, 0, mass});
}

void SourceWork::terminal(
    Terminal terminal, double mass, double count, std::optional<std::size_t> donor, bool reserve_family)
{
    require(record.stage != EqmomReplayStage::FirstCollision && record.stage != EqmomReplayStage::LastCollision,
        SupportViolation, "EQMOM split collision product leaves the closed dispersed support.");
    outlet += count;
    const bool lower = terminal == Terminal::Lower;
    EqmomFrozenAllocationReceipt allocation{
        lower ? EqmomAllocationKind::LowerOutlet : EqmomAllocationKind::UpperOutlet, count, donor, {}, mass};
    if (lower && !(mass > 0))
    {
        receipt(std::move(allocation));
        return;
    }
    const auto& handler = lower ? batch.lower_outlet : batch.upper_outlet;
    require(handler.has_value(), MissingBoundaryOutlet, "EQMOM terminal material has no declared counterpart.");
    material(std::move(allocation), *handler, -scaled_material(schema, count, mass), {}, reserve_family);
}

void SourceWork::product(double mass, double count, std::size_t donor, bool reserve_family)
{
    require(
        std::isfinite(mass) && mass > 0, SupportViolation, "EQMOM source product mass must be positive and finite.");
    if (overlap)
    {
        const auto route = overlap->product(mass, count);
        route.for_each(
            [&](std::size_t target, double weight)
            {
                produce(target, EqmomSegmentCoordinate{schema, target}.physical_mass_kg_to_local(mass), weight);
                product_destination(target, mass, weight);
            });
        if (route.outlet != OverlapOutlet::None)
            terminal(route.outlet == OverlapOutlet::Lower ? Terminal::Lower : Terminal::Upper, mass, count, donor,
                reserve_family);
    }
    else if (const auto r = schema.owning_segment(mass))
        produce(*r, EqmomSegmentCoordinate{schema, *r}.physical_mass_kg_to_local(mass), count);
    else
        terminal(mass < schema.segments().front().lower_mass_kg ? Terminal::Lower : Terminal::Upper, mass, count, donor,
            reserve_family);
}

Characteristic SourceWork::trace(std::size_t r, double mass) const
{
    return EqmomCharacteristicDetail::trace(schema, *batch.growth, r, mass, batch.start_time_s, batch.duration_s,
        controls.integration_relative_tolerance / 16);
}

EqmomPopulationAdvance rejected(
    EqmomEventStatus status, std::string message, std::optional<EqmomDonorShortfall> shortfall)
{
    EqmomPopulationAdvance result;
    result.status = status;
    result.diagnostic = std::move(message);
    result.shortfall = std::move(shortfall);
    return result;
}

namespace
{
// Write one secondary Euler endpoint as s*pre + excess, where s is
// the smallest stationary fraction in each segment. Accumulate the
// nonnegative excess directly, even when the entire base was vacant.
struct CollisionRemainder
{
    std::vector<double> survival;
    MomentSums excess;

    explicit CollisionRemainder(const SourceWork& work)
        : survival(work.schema.segments().size(), 1.), excess(work.created)
    {
        const auto& points = work.pre.rule.points;
        const auto& fractions = *work.stationary_fractions;
        require(fractions.size() == points.size(), IntegrationFailure, "Missing EQMOM collision survival fractions.");
        for (std::size_t i = 0; i < points.size(); ++i)
        {
            auto& s = survival[points[i].segment_index];
            s = std::min(s, fractions[i]);
        }
        for (std::size_t i = 0; i < points.size(); ++i)
        {
            const auto& point = points[i];
            const auto r = point.segment_index;
            const double extra = fractions[i] - survival[r];
            if (extra > 0.)
                add_atom(work.schema, excess, r, point.local_coordinate, point.weight * extra);
        }
    }
};

// SSPRK2 gives 1/2*(pre + s2*(s1*pre + excess1) + excess2).
// Apply the common retained part to each cohort exactly once. The base
// receives both positive remainders, including every routed product.
void redistribute_cohorts(SourceWork& work, const SourceWork& next, const TrialMeasure& measure)
{
    const CollisionRemainder first(work), second(next);
    auto& result = *measure.end;
    result = *measure.start;
    const auto retained = [&](std::size_t r) { return .5 * std::fma(first.survival[r], second.survival[r], 1.); };
    for (auto& atom : result.atoms)
    {
        atom.weight *= retained(atom.segment);
        require(atom.weight > 0., IntegrationFailure, "Unrepresentable EQMOM collision survivor.");
    }
    for (auto& band : result.bands)
        band.component.weight *= retained(result.atoms[band.first].segment);
    for (std::size_t r = 0; r < first.survival.size(); ++r)
    {
        auto block = result.base.segment(work.schema, r);
        for (std::size_t k = 0; k < block.size(); ++k)
        {
            const auto slot = work.schema.moment_offset(r) + k;
            Sum total;
            add_product(total, retained(r), block[k]);
            for (double part : first.excess[slot].components())
                add_product(total, .5 * second.survival[r], part);
            for (double part : second.excess[slot].components())
                total += .5 * part;
            block[k] = total.value();
        }
    }
    // The ordinary constructive shadow certificate runs on the final
    // endpoint only. Never attach the history to the Euler predictor.
    work.measure = measure;
}

// SSPRK(2,2) uses two independently certified forward Euler withdrawals.
// Only half of each positive allocation belongs to the accepted ledger.
void correct_collisions(SourceWork& work, const CellSpeciesState& species, const EqmomPopulationState& population,
    const TrialMeasure& measure)
{
    const bool replay = work.retain_replay;
    work.retain_replay = false;
    ClosureProof proof;
    auto predictor = finish(work, species, population, nullptr, false, &proof, {});
    work.retain_replay = replay;
    if (!predictor.accepted())
        throw Failure{predictor.status, predictor.diagnostic, predictor.shortfall};
    const auto& state = *predictor.endpoint;
    const auto frozen = ClosureView{&proof, &state.moments, &state.quadrature}.frozen();
    SourceWork next(work.schema, work.batch, work.controls, frozen, replay, nullptr, {});
    next.record.stage = work.record.stage;
    next.panel_stats = work.panel_stats;
    if (work.stationary_fractions)
        next.stationary_fractions.emplace().reserve(next.pre.rule.points.size());
    certify_support(next);
    integrate_donors(next);
    integrate_pairs(next);
    if (work.stationary_fractions)
        redistribute_cohorts(work, next, measure);

    const auto average = [](const Sum& a, const Sum& b)
    {
        Sum result;
        for (const auto* term : {&a, &b})
            for (const auto part : term->components())
                result += .5 * part;
        return result;
    };
    for (std::size_t i = 0; i < work.endpoint.size(); ++i)
    {
        Sum original;
        original += work.pre.moments.moments[i];
        work.endpoint[i] = average(original, next.endpoint[i]);
        work.consumed[i] = average(work.consumed[i], next.consumed[i]);
        work.created[i] = average(work.created[i], next.created[i]);
    }
    work.coalesced = average(work.coalesced, next.coalesced);
    work.broken = average(work.broken, next.broken);
    if (replay)
    {
        work.record.donor_panels += next.record.donor_panels;
        work.record.donor_evaluations += next.record.donor_evaluations;
        auto& events = work.record.allocations;
        auto& more = next.record.allocations;
        events.insert(events.end(), std::make_move_iterator(more.begin()), std::make_move_iterator(more.end()));
    }
}

EqmomPopulationAdvance advance_stage(const EqmomPopulationSchema& schema, const CellSpeciesState& species,
    const EqmomPopulationState& population, const EqmomEventBatch& batch, const EqmomSourceControls& controls,
    const EqmomBetaReductionPolicy* beta_reduction, bool reduce_resolved, const TrialStorage& trial,
    EqmomReplayStage stage)
{
    EqmomEventStatus exception_status = InvalidState;
    try
    {
        std::optional<ClosureStorage> local;
        auto& storage = trial.shared ? *trial.shared : local;
        auto closure = storage ? storage->view() : trial.borrowed;
        auto stocks = native_stock(schema, species);
        if (!closure.proof || !closure.proof->matches(schema, population, stocks))
        {
            storage = freeze(schema, population, std::move(stocks));
            closure = storage->view();
        }
        const auto frozen = closure.frozen();
        exception_status = InvalidInput;
        SourceWork work(schema, batch, controls, frozen, trial.replay, trial.compact, closure.proof->thermal_anchor);
        work.record.stage = stage;
        work.routed_policy = trial.routed_policy;
        work.panel_stats = trial.panel_stats;
        if (storage)
            work.predecessor_rules = &storage->film_rules;
        // Only the aggregate proof owns inventories and the thermal anchor.
        // A shared base belongs to one immutable full/first-half predecessor.
        std::optional<BaseClosure> local_base;
        WindowMeasure candidate;
        const auto& measure = trial.measure;
        const bool occupied = measure.start && !measure.start->atoms.empty();
        // The first refined film exposure can create a donor history even
        // without a birth law. Only actual prior atoms have a separate base.
        const bool fixed_refinement = measure.subdivided && measure.fixed_law && batch.film &&
                                      batch.film->values.target<eqmom_source_detail::FrozenMassFilmLaw>();
        if (measure.end && cohort_stage(schema, batch, occupied || fixed_refinement))
        {
            require(measure.cache && measure.end != measure.start, InvalidInput, "Invalid EQMOM window workspace.");
            work.measure = measure;
            work.measure.end = &candidate;
            candidate.base.moments.resize(schema.total_moment_width());
            if (occupied)
            {
                auto& base = storage ? storage->base : local_base;
                if (!base || base->owner != measure.start)
                {
                    const auto& moments = measure.start->base;
                    auto inversion = invert_eqmom_moments(schema, moments);
                    require(inversion.valid(), UnrepresentableEndpoint, "Invalid EQMOM base closure.");
                    auto rule = build_eqmom_quadrature(schema, moments, inversion);
                    base.emplace(measure.start, std::move(inversion), std::move(rule));
                }
                work.base = &*base;
                work.predecessor_rules = &base->rules;
            }
        }
        certify_support(work);
        if (batch.film)
            film(work, species, trial.film_reuse);
        else
        {
            if (stage != EqmomReplayStage::Unsplit && occupied && measure.end)
                work.stationary_fractions.emplace().reserve(frozen.rule.points.size());
            integrate_donors(work);
            integrate_pairs(work);
            if (stage != EqmomReplayStage::Unsplit)
                correct_collisions(work, species, population,
                    {measure.start, &candidate, measure.cache, measure.fixed_law, measure.subdivided});
        }
        const auto newborn = births(work, trial.successor != nullptr);
        auto result = finish(work, species, population, beta_reduction, reduce_resolved, trial.successor, newborn);
        if (result.accepted() && measure.end)
        {
            const bool noop = occupied && !batch.film && !batch.growth && !batch.breakup && !batch.disappearance &&
                              !has_coalescence(batch.coalescence) && batch.birth_atoms.empty() &&
                              batch.birth_kernels.empty();
            if (noop && !work.reduced)
                *measure.end = *measure.start;
            else if (work.reduced || (work.measure.end && candidate.atoms.empty()) || (occupied && !work.measure.end))
                *measure.end = {result.endpoint->moments, {}};
            else
                *measure.end = std::move(candidate);
        }
        if (result.accepted() && trial.material)
            trial.material->push_back(material_step(work));
        result.attempted_steps = 1;
        return result;
    }
    catch (const Failure& failure)
    {
        return rejected(failure.status, failure.message, failure.shortfall);
    }
    catch (const EqmomCharacteristicDetail::Rejection& failure)
    {
        return rejected(failure.status, failure.message);
    }
    catch (const std::invalid_argument& error)
    {
        return rejected(exception_status, error.what());
    }
    catch (const std::out_of_range& error)
    {
        return rejected(exception_status, error.what());
    }
}
// Predict the mass for the rate law only. The implicit stock balance and
// every allocation still start at the actual post-collision donor. The
// transformed law is duration- and stock-dependent, so it must never enter
// a FrozenMassFilmLaw table or reuse the original enclosure.
void center_film_law(const EqmomPopulationSchema& schema, const CellSpeciesState& species, EqmomEventBatch& batch)
{
    auto& film = *batch.film;
    const auto& catalog = schema.catalog();
    const double dissolved = species.amount(catalog, film.species, SpeciesPhase::Dissolved);
    const double molar = catalog.species()[catalog.index(film.species)].molarMass;
    const double volume = film.liquid_volume_m3;
    const double half = .5 * batch.duration_s;
    film.values = [&, law = std::move(film.values), dissolved, molar, volume, half](
                      const EqmomSecondaryPoint& donor, std::uint32_t regime)
    {
        const auto initial = law(donor, regime);
        require(nonnegative(initial.coefficient_m_per_s) && nonnegative(initial.transfer_area_m2) &&
                    nonnegative(initial.equilibrium_mol_per_m3),
            InvalidInput, "Invalid EQMOM film predictor properties.");
        const double drive = std::fma(-volume, initial.equilibrium_mol_per_m3, dissolved);
        const double delta = (half / volume) * initial.coefficient_m_per_s * initial.transfer_area_m2 * drive;
        const double mass = std::fma(delta, molar, donor.physical_mass_kg);
        require(std::isfinite(mass), IntegrationFailure, "Unrepresentable EQMOM film predictor.");
        // Do not evaluate an out-of-domain law beyond an outlet or a regime switch.
        if (mass == donor.physical_mass_kg || !schema.segment_supports_mass(donor.segment_index, mass))
            return initial;
        auto sample = donor;
        sample.physical_mass_kg = mass;
        sample.local_coordinate = EqmomSegmentCoordinate{schema, donor.segment_index}.physical_mass_kg_to_local(mass);
        return law(sample, regime);
    };
}

// Collisions always use the aggregate closure. Only a refined, fixed
// secondary path can reconstruct collision-adjusted film and birth
// packets. Check the original callback before centering it.
EqmomPopulationAdvance advance_split(const EqmomPopulationSchema& schema, const CellSpeciesState& species,
    const EqmomPopulationState& population, const EqmomEventBatch& batch, const EqmomSourceControls& controls,
    const EqmomBetaReductionPolicy* reduction, bool reduce_resolved, const TrialStorage& trial)
{
    using enum EqmomReplayStage;
    const double half = .5 * batch.duration_s;
    const double mid = batch.start_time_s + half;
    require(mid > batch.start_time_s && mid + half > mid && std::isfinite(mid + half), StepSizeExhausted,
        "EQMOM cannot represent the collision half-steps.");
    EqmomEventBatch collision;
    collision.family_fingerprint = batch.family_fingerprint;
    collision.step_id = batch.step_id;
    collision.substep_id = batch.substep_id;
    collision.start_time_s = batch.start_time_s;
    collision.duration_s = half;
    collision.bulk_volume_m3 = batch.bulk_volume_m3;
    collision.coalescence = batch.coalescence;
    collision.breakup = batch.breakup;
    collision.collision_measure = batch.collision_measure;
    auto transfer = batch;
    transfer.coalescence = {};
    transfer.breakup.reset();

    const bool track_births = trial.measure.end && trial.measure.fixed_law && trial.measure.subdivided &&
                              batch.collision_measure == EqmomCollisionMeasure::Secondary &&
                              batch.film->values.target<eqmom_source_detail::FrozenMassFilmLaw>() &&
                              cohort_stage(schema, transfer, false);
    WindowMeasure history;
    const WindowMeasure* current = trial.measure.start;
    EqmomPopulationAdvance path;
    CompactStepReceipts compact;
    eqmom_source_detail::NativeMaterialSteps material;
    ClosureProof proof;
    auto run = [&](const EqmomEventBatch& events, EqmomReplayStage stage)
    {
        const auto& stocks = path.endpoint ? path.endpoint->species : species;
        const auto& state = path.endpoint ? path.endpoint->population : population;
        if (stage != FilmAndBirths && state.number == 0)
            return true;
        TrialStorage storage = trial;
        WindowMeasure updated;
        storage.measure = {};
        if (track_births)
        {
            storage.measure = trial.measure;
            storage.measure.start = current;
            storage.measure.end = &updated;
        }
        if (path.endpoint)
        {
            storage.shared = nullptr;
            storage.borrowed = {&proof, &path.endpoint->moments, &path.endpoint->quadrature};
        }
        ClosureProof successor;
        storage.successor = &successor;
        CompactStepReceipts redistribution;
        if (trial.compact)
            storage.compact = stage == FilmAndBirths ? &compact : &redistribution;
        if (trial.material)
            storage.material = &material;
        auto result =
            advance_stage(schema, stocks, state, events, controls, reduction, reduce_resolved, storage, stage);
        if (!result.accepted())
        {
            path = std::move(result);
            path.diagnostic.insert(0, stage == FirstCollision  ? "First collision half-step: "
                                      : stage == LastCollision ? "Last collision half-step: "
                                                               : "Film and births: ");
            return false;
        }
        if (stage == FilmAndBirths)
            path.crossings = std::move(result.crossings);
        else
        {
            ++compact.collision_steps;
            compact.reduced_collisions += redistribution.reduced;
        }
        if (track_births)
        {
            history = std::move(updated);
            current = &history;
        }
        path.endpoint = std::move(result.endpoint);
        path.replay.insert(path.replay.end(), std::make_move_iterator(result.replay.begin()),
            std::make_move_iterator(result.replay.end()));
        proof = std::move(successor);
        return true;
    };
    if (!run(collision, FirstCollision))
        return path;
    center_film_law(schema, path.endpoint ? path.endpoint->species : species, transfer);
    if (!run(transfer, FilmAndBirths))
        return path;
    collision.start_time_s = mid;
    if (!run(collision, LastCollision))
        return path;
    if (trial.measure.end)
        *trial.measure.end =
            track_births && !history.atoms.empty() ? std::move(history) : WindowMeasure{path.endpoint->moments, {}};
    if (trial.successor)
        *trial.successor = std::move(proof);
    if (trial.compact)
        *trial.compact = std::move(compact);
    if (trial.material)
        trial.material->insert(
            trial.material->end(), std::make_move_iterator(material.begin()), std::make_move_iterator(material.end()));
    path.status = Accepted;
    path.attempted_steps = 1;
    return path;
}
} // namespace

EqmomPopulationAdvance advance_trial(const EqmomPopulationSchema& schema, const CellSpeciesState& species,
    const EqmomPopulationState& population, const EqmomEventBatch& batch, const EqmomSourceControls& controls,
    const EqmomBetaReductionPolicy* beta_reduction, bool reduce_resolved, const TrialStorage& trial)
try
{
    validate_batch(schema, batch, controls);
    if (batch.film && (has_coalescence(batch.coalescence) || batch.breakup))
        return advance_split(schema, species, population, batch, controls, beta_reduction, reduce_resolved, trial);
    return advance_stage(schema, species, population, batch, controls, beta_reduction, reduce_resolved, trial,
        EqmomReplayStage::Unsplit);
}
catch (const Failure& failure)
{
    return rejected(failure.status, failure.message, failure.shortfall);
}
catch (const std::invalid_argument& error)
{
    return rejected(InvalidInput, error.what());
}
catch (const std::out_of_range& error)
{
    return rejected(InvalidInput, error.what());
}
} // namespace SimpleFluid::Reacting::eqmom_event_detail

namespace SimpleFluid::Reacting
{
EqmomPopulationAdvance eqmom_source_detail::advance_once(const EqmomPopulationSchema& schema,
    const CellSpeciesState& species, const EqmomPopulationState& population, const EqmomEventBatch& batch,
    const EqmomSourceControls& controls, const EqmomBetaReductionPolicy* beta_reduction, bool reduce_resolved,
    BoussinesqSourceReceipts* receipts, NativeMaterialSteps* material, PositiveRulePolicy routed_policy,
    PanelStatistics* panel_stats)
{
    using eqmom_event_detail::advance_trial;
    using eqmom_event_detail::CompactStepReceipts;
    using eqmom_event_detail::Sum;

    CompactStepReceipts compact;
    NativeMaterialSteps native;
    auto result = advance_trial(schema, species, population, batch, controls, beta_reduction, reduce_resolved,
        {.replay = !receipts,
            .compact = receipts ? &compact : nullptr,
            .material = material ? &native : nullptr,
            .routed_policy = routed_policy,
            .panel_stats = panel_stats});
    if (result.accepted() && receipts)
    {
        BoussinesqSourceReceipts accepted;
        Sum lower_exits;
        compact.append_to(accepted, lower_exits);
        accepted.lower_exit_count = lower_exits.value();
        *receipts = std::move(accepted);
    }
    if (result.accepted() && material)
        *material = std::move(native);
    return result;
}

EqmomPopulationAdvance advance_eqmom_population(const EqmomPopulationSchema& schema, const CellSpeciesState& species,
    const EqmomPopulationState& population, const EqmomEventBatch& batch, const EqmomSourceControls& controls)
{
    return eqmom_source_detail::advance_once(schema, species, population, batch, controls);
}
} // namespace SimpleFluid::Reacting
