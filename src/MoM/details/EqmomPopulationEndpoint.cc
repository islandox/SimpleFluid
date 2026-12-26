/** @file EqmomPopulationEndpoint.cc
 * @brief Species and moment reconciliation, admissible closure, and accepted replay.
 */
#include "MoM/details/EqmomPopulationEventWork.hh"

#include "MoM/details/EqmomSourceReceipts.hh"
#include "MoM/quadratures/details/EqmomBetaReductionApply.hh"
#include "MoM/quadratures/details/EqmomCenteredInversion.hh"
#include "MoM/quadratures/details/EqmomPopulationPacking.hh"

#include <algorithm>
#include <cmath>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace SimpleFluid::Reacting::eqmom_event_detail
{
using enum EqmomEventStatus;

EqmomInterfaceReceipt crossing(const EqmomPopulationSchema& schema, std::size_t index, const Sum& f, const Sum& b)
{
    EqmomInterfaceReceipt receipt;
    const auto r = index + 1;
    receipt.right_segment = r;
    receipt.boundary_mass_kg = schema.segments()[r].lower_mass_kg;
    receipt.forward_count = f.value();
    receipt.backward_count = b.value();
    Sum net = f;
    for (const double part : b.components())
        net += -part;
    receipt.net_count = net.value();
    const double y = receipt.boundary_mass_kg / schema.mass_scale_kg();
    double moment = receipt.net_count;
    for (double& value : receipt.scaled_moments)
    {
        require(std::isfinite(moment), IntegrationFailure, "Unrepresentable EQMOM crossing moment.");
        value = moment;
        moment *= y;
    }
    receipt.left_incidence.assign(schema.moment_width(r - 1), -receipt.net_count);
    receipt.right_incidence.assign(schema.moment_width(r), 0);
    receipt.right_incidence.front() = receipt.net_count;
    require(eqmom_source_detail::crossing_mass_balances(schema, receipt), InconsistentEndpoint,
        "EQMOM crossing local incidences do not cancel in physical kg.");
    return receipt;
}

EqmomInterfaceReceipt overlap_crossing(std::size_t index, double forward, double backward, double net,
    double forward_kg, double backward_kg, double net_scaled_kg)
{
    EqmomInterfaceReceipt receipt;
    receipt.right_segment = index + 1;
    receipt.forward_count = forward;
    receipt.backward_count = backward;
    receipt.net_count = net;
    receipt.left_incidence = {forward_kg};
    receipt.right_incidence = {backward_kg};
    receipt.scaled_moments = {net, net_scaled_kg};
    require(nonnegative(forward) && nonnegative(backward) && nonnegative(forward_kg) && nonnegative(backward_kg) &&
                std::isfinite(net) && std::isfinite(net_scaled_kg),
        IntegrationFailure, "Unrepresentable EQMOM overlap join traffic.");
    return receipt;
}

namespace
{
double finish_stock(const Stocks& stocks, std::size_t i, double original, SpeciesId species, SpeciesPhase phase)
{
    Sum available;
    available += original;
    for (const double part : stocks.reserved_debit[i].components())
        available += -part;
    if (available.value() < 0)
        throw Failure{SpeciesDonorOverdraw, "Joint EQMOM material debits exceed the original species stock.",
            EqmomDonorShortfall{{}, {}, species, phase, stocks.reserved_debit[i].value(), original}};

    Sum remaining;
    remaining += original;
    remaining.append(stocks.credit[i]);
    for (const double part : stocks.debit[i].components())
        remaining += -part;
    require(nonnegative(remaining.value()), InconsistentEndpoint, "Unrepresentable EQMOM endpoint species stock.");
    return remaining.value();
}

std::string endpoint_witness(
    const SourceWork& work, const EqmomPopulationEndpoint& endpoint, std::span<const double> moles)
{
    std::ostringstream diagnostic;
    diagnostic.precision(std::numeric_limits<double>::max_digits10);
    Sum mass;
    for (std::size_t s = 0; s < moles.size(); ++s)
        mass += moles[s] * work.schema.catalog().species()[s].molarMass;
    diagnostic << " start_s=" << work.batch.start_time_s << " duration_s=" << work.batch.duration_s
               << " before_count=" << work.pre.number << " after_count=" << endpoint.population.number
               << " after_mass_kg=" << mass.value() << " born=" << work.born.value()
               << " terminal_count=" << work.outlet.value() << " after_moments=";
    for (const auto value : endpoint.moments.moments)
        diagnostic << value << ',';
    return std::move(diagnostic).str();
}

bool certify_newborn(const EqmomPopulationSchema& schema, const EqmomExpandedMoments& moments,
    const EqmomPrimaryComponent& birth, EqmomFamilyInversion& inversion, EqmomQuadratureRule& quadrature)
{
    // Only raw orders admit a centered Hankel certificate. The native triple
    // must use the stateless cubic inversion of the recovered compact stock.
    if (schema.segment_is_cubic_beta1(0))
        return false;
    const auto block = moments.segment(schema, 0);
    if (block[0] != birth.weight ||
        !std::ranges::all_of(std::span{moments.moments}.subspan(block.size()), [](double m) { return m == 0; }))
        return false;
    const auto fit = eqmom_inversion_detail::certify_centered(
        schema, 0, block, {{birth.local_mean}, {1.}, 1, birth.width}, EqmomInversionStatus::OneKernel);
    if (!fit.valid())
        return false;

    EqmomFamilyInversion candidate{std::vector<EqmomSegmentInversion>(schema.segments().size())};
    for (auto& segment : candidate.segments)
        segment.status = EqmomInversionStatus::Empty;
    candidate.segments.front() = fit;
    try
    {
        quadrature = build_eqmom_quadrature(schema, moments, candidate);
    }
    catch (const std::invalid_argument&)
    {
        return false;
    }
    inversion = std::move(candidate);
    return true;
}

// A preferred count encoding must recover each stationary block exactly
// and pass the compact, native inversion and secondary-rule certificates.
std::optional<std::pair<EqmomFamilyInversion, EqmomQuadratureRule>> try_pack_count(const EqmomPopulationSchema& schema,
    double number, std::span<const double> moles, std::span<const std::size_t> stationary,
    EqmomPopulationEndpoint& endpoint)
{
    try
    {
        auto shape =
            eqmom_packing_detail::pack_preserving_segments(schema, number, moles, endpoint.moments, stationary);
        auto expanded = eqmom_unpack_moments(schema, number, moles, shape);
        auto inversion = invert_eqmom_moments(schema, expanded);
        if (!inversion.valid())
            return std::nullopt;
        auto quadrature = build_eqmom_quadrature(schema, expanded, inversion);
        endpoint.population = {number, std::move(shape)};
        endpoint.moments = std::move(expanded);
        return std::pair{std::move(inversion), std::move(quadrature)};
    }
    catch (const std::invalid_argument&)
    {
        return std::nullopt;
    }
}

std::vector<double> reconcile_species(
    const SourceWork& work, const CellSpeciesState& initial, EqmomPopulationEndpoint& endpoint)
{
    const auto& schema = work.schema;
    const auto& catalog = schema.catalog();
    endpoint.species = initial;
    std::vector<double> moles;
    for (std::size_t s = 0; s < work.pre.moles.size(); ++s)
    {
        const auto id = catalog.species()[s].id;
        const auto phase = SpeciesPhase::Dispersed;
        const double m = finish_stock(work.family, s, work.pre.moles[s], id, phase);
        moles.push_back(m);
        endpoint.species.set_amount(catalog, id, phase, m, schema.population());
        Sum balance;
        balance += m;
        balance += -work.pre.moles[s];
        double inventory_scale = std::max(m, work.pre.moles[s]);
        for (const auto& [other, stock] :
            {std::pair{SpeciesPhase::Dissolved, &work.dissolved}, std::pair{SpeciesPhase::Resolved, &work.bulk}})
        {
            const double before = initial.amount(catalog, id, other);
            const double after = finish_stock(*stock, s, before, id, other);
            if (work.budget.maximum > 0 && other == SpeciesPhase::Dissolved && id == work.batch.film->species)
                require(agrees(after, work.budget.endpoint, roundoff, before), InconsistentEndpoint,
                    "EQMOM film and birth exchanges disagree with the coupled dissolved endpoint.");
            endpoint.species.set_amount(catalog, id, other, after);
            balance += after;
            balance += -before;
            inventory_scale = std::max({inventory_scale, before, after});
        }
        for (const double part : work.external[s].components())
            balance += -part;
        require(agrees(balance.value(), 0, roundoff, inventory_scale), InconsistentEndpoint,
            "EQMOM source material counterpart receipts do not balance.");
    }
    return moles;
}

std::pair<std::vector<std::size_t>, double> certify_constructive_endpoint(
    SourceWork& work, EqmomPopulationEndpoint& endpoint, bool identity)
{
    const auto& schema = work.schema;
    if (const auto* successor = work.measure.end)
    {
        // Certify the constructive shadow against the independent analytic
        // birth and transport ledger. Never refit this shadow into the base.
        MomentSums shadow(work.endpoint.size());
        for (std::size_t k = 0; k < shadow.size(); ++k)
            shadow[k] += successor->base.moments[k];
        for (const auto& atom : successor->atoms)
        {
            const auto coordinate = work.overlap->coordinate(atom.segment);
            add_atom(schema, shadow, atom.segment, coordinate.physical_mass_kg_to_local(atom.mass_kg), atom.weight);
        }
        for (std::size_t k = 0; k < shadow.size(); ++k)
            require(agrees(shadow[k].value(), work.endpoint[k].value(), roundoff), IntegrationFailure,
                "EQMOM window shadow disagrees with the constructive source.");
    }
    endpoint.moments.moments = values(work.endpoint);
    std::vector<std::size_t> stationary;
    if (!identity && work.overlap && work.batch.film)
        for (std::size_t r = 0; r < schema.segments().size(); ++r)
        {
            const auto offset = schema.moment_offset(r);
            const auto before = work.pre.moments.segment(schema, r);
            if (!(before[0] > 0) || work.consumed[offset].value() != 0 || work.created[offset].value() != 0)
                continue;
            // An uncertified sampled rule still rejects before copying its exact predecessor.
            auto after = endpoint.moments.segment(schema, r);
            require(std::ranges::equal(after, before, [](double a, double b) { return agrees(a, b, roundoff); }),
                IntegrationFailure, "EQMOM stationary film samples do not reproduce their predecessor.");
            std::ranges::copy(before, after.begin());
            stationary.push_back(r);
        }
    Sum positive_count;
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
        positive_count += endpoint.moments.segment(schema, r)[0];
    endpoint.population.number = positive_count.value();
    Sum stoichiometry;
    stoichiometry += work.pre.number;
    stoichiometry.append(work.born);
    stoichiometry.append(work.broken);
    for (const auto* loss : {&work.coalesced, &work.disappeared, &work.outlet})
        for (const double part : loss->components())
            stoichiometry += -part;
    const double count_scale = std::max({work.pre.number, work.born.value(), work.broken.value()});
    require(agrees(endpoint.population.number, stoichiometry.value(), work.controls.integration_relative_tolerance,
                count_scale),
        InconsistentEndpoint, "EQMOM event counts do not reproduce the constructive endpoint.");

    auto& signed_change = work.record.signed_moment_change.moments;
    if (work.retain_replay)
        signed_change.reserve(work.endpoint.size());
    for (std::size_t k = 0; k < work.endpoint.size(); ++k)
    {
        Sum change = work.created[k];
        for (const double part : work.consumed[k].components())
            change += -part;
        if (work.retain_replay)
            signed_change.push_back(change.value());
        change += work.pre.moments.moments[k];
        const double scale = std::max(work.consumed[k].value(), work.created[k].value());
        require(
            agrees(change.value(), endpoint.moments.moments[k], work.controls.integration_relative_tolerance, scale),
            InconsistentEndpoint, "EQMOM signed local source moments do not balance the positive endpoint.");
    }
    return {std::move(stationary), stoichiometry.value()};
}

void close_endpoint(SourceWork& work, const EqmomPopulationState& original, EqmomPopulationEndpoint& endpoint,
    std::vector<double>& moles, bool identity, std::span<const std::size_t> stationary, double event_count,
    const EqmomBetaReductionPolicy* beta_reduction, bool reduce_resolved, ClosureProof* successor,
    const std::optional<EqmomPrimaryComponent>& newborn)
{
    const auto& schema = work.schema;
    // Each collision predictor and corrector reintegrates the donor. Carry
    // the compensated event count when it certifies, so repeated refits do
    // not accumulate quadrature roundoff as physical births or deaths.
    // Near exhaustion the positive survivor can be more accurate.
    const bool collision =
        work.record.stage == EqmomReplayStage::FirstCollision || work.record.stage == EqmomReplayStage::LastCollision;
    const double positive_count = endpoint.population.number;
    const bool prefer_balance = !identity && (collision || (work.overlap && work.batch.film)) &&
                                event_count != positive_count && agrees(event_count, positive_count, roundoff);
    auto preserved = prefer_balance ? try_pack_count(schema, event_count, moles, stationary, endpoint) : std::nullopt;
    if (!preserved && !stationary.empty())
        preserved = try_pack_count(schema, positive_count, moles, stationary, endpoint);
    if (identity)
    {
        endpoint.population = original;
        endpoint.moments = work.pre.moments;
    }
    else if (!preserved)
    {
        endpoint.population.shape =
            eqmom_pack_moments(work.schema, endpoint.population.number, moles, endpoint.moments);
        endpoint.moments =
            eqmom_unpack_moments(work.schema, endpoint.population.number, moles, endpoint.population.shape);
    }
    auto inversion = identity    ? work.pre.inversion
                     : preserved ? std::move(preserved->first)
                                 : invert_eqmom_moments(schema, endpoint.moments);
    const bool resolved = inversion.valid();
    std::optional<EqmomQuadratureRule> thermal_anchor;
    // Keep the native admissibility decision. The birth proof only
    // chooses among certified closures of the same packed endpoint.
    if (resolved)
    {
        auto canonical = identity    ? work.pre.rule
                         : preserved ? std::move(preserved->second)
                                     : build_eqmom_quadrature(schema, endpoint.moments, inversion);
        if (!newborn || !certify_newborn(schema, endpoint.moments, *newborn, inversion, endpoint.quadrature))
            endpoint.quadrature = std::move(canonical);
        else if (work.retain_replay)
            // Replay anchors capillary equilibrium to the canonical E1 rule.
            thermal_anchor = std::move(canonical);
    }
    if (beta_reduction && endpoint.population.number > 0 && (!resolved || reduce_resolved))
    {
        auto physical_successor = work.retain_replay ? endpoint.moments : EqmomExpandedMoments{};
        if (eqmom_reduction_detail::apply(schema, endpoint.population.number, moles, *beta_reduction, endpoint.moments,
                endpoint.population.shape, resolved ? nullptr : &inversion))
        {
            inversion = invert_eqmom_moments(schema, endpoint.moments);
            endpoint.quadrature = build_eqmom_quadrature(schema, endpoint.moments, inversion);
            work.reduced = true;
            thermal_anchor.reset();
            if (work.retain_replay)
                work.record.beta_reduction =
                    EqmomBetaReductionReplay{*beta_reduction, std::move(physical_successor), moles};
            if (work.compact)
                work.compact->reduced = true;
        }
    }
    for (std::size_t r = 0; r < inversion.segments.size(); ++r)
        if (!inversion.segments[r].valid())
            throw Failure{UnrepresentableEndpoint, "EQMOM endpoint inversion rejected segment " + std::to_string(r) +
                                                       " with status " +
                                                       std::to_string(static_cast<int>(inversion.segments[r].status)) +
                                                       "." + endpoint_witness(work, endpoint, moles)};
    if (successor)
    {
        // This proof describes only the reconciled compact endpoint, including any shape reduction.
        const double scaled_mass = schema.scaled_mass(moles);
        *successor = {schema.fingerprint(), endpoint.population, std::move(moles), scaled_mass, std::move(inversion),
            std::move(thermal_anchor)};
    }
}

EqmomPopulationAdvance accept_endpoint(SourceWork& work, EqmomPopulationEndpoint&& endpoint)
{
    const auto& schema = work.schema;
    EqmomPopulationAdvance result;
    result.status = Accepted;
    for (std::size_t k = 0; k < work.forward.size(); ++k)
    {
        if (work.overlap)
        {
            Sum net = work.forward[k];
            for (const double part : work.backward[k].components())
                net += -part;
            result.crossings.push_back(overlap_crossing(k, work.forward[k].value(), work.backward[k].value(),
                net.value(), work.forward_kg[k].value(), work.backward_kg[k].value(),
                work.net_kg[k].value(1., schema.mass_scale_kg())));
        }
        else
            result.crossings.push_back(crossing(schema, k, work.forward[k], work.backward[k]));
    }
    if (work.retain_replay)
    {
        work.record.successor_moments = endpoint.moments;
        work.record.coalescence_count = work.coalesced.value();
        work.record.breakup_count = work.broken.value();
        work.record.crossings = result.crossings;
        result.replay.push_back(std::make_shared<const EqmomSubstepReplayRecord>(std::move(work.record)));
    }
    result.endpoint = std::move(endpoint);
    return result;
}
} // namespace

EqmomPopulationAdvance finish(SourceWork& work, const CellSpeciesState& initial, const EqmomPopulationState& original,
    const EqmomBetaReductionPolicy* beta_reduction, bool reduce_resolved, ClosureProof* successor,
    const std::optional<EqmomPrimaryComponent>& newborn)
{
    EqmomPopulationEndpoint endpoint;
    auto moles = reconcile_species(work, initial, endpoint);
    const bool identity = work.exact_film_identity && work.born.value() == 0;
    const auto [stationary, event_count] = certify_constructive_endpoint(work, endpoint, identity);
    try
    {
        close_endpoint(work, original, endpoint, moles, identity, stationary, event_count, beta_reduction,
            reduce_resolved, successor, newborn);
    }
    catch (const std::invalid_argument& error)
    {
        EqmomPopulationAdvance failed;
        failed.status = UnrepresentableEndpoint;
        failed.diagnostic = std::string(error.what()) + endpoint_witness(work, endpoint, moles);
        return failed;
    }
    return accept_endpoint(work, std::move(endpoint));
}
} // namespace SimpleFluid::Reacting::eqmom_event_detail
