#include "equations/details/QbmmPopulationEvents.hh"

#include "equations/QbmmBulkGasPool.hh"
#include "equations/details/QbmmArithmetic.hh"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace SimpleFluid::Reacting
{
namespace
{
using Status = QbmmEventStatus;
using qbmm_detail::close;
using qbmm_detail::product;
using qbmm_detail::product_terms;
using qbmm_detail::Sum;
using MomentSums = std::array<Sum, 4>;
using RawSpecies = qbmm_event_detail::RawSpeciesView;
using qbmm_event_detail::RawSpeciesStocks;

struct JointStocks
{
    // Named families are disjoint. Unnamed credits stay separate until every family has reserved its debits.
    RawSpeciesStocks remaining, credits;
    const QbmmBulkGasPoolBinding* pool;
    CellSpeciesState& proposed;
};

struct Rejection
{
    Status status;
    std::string diagnostic;
    std::optional<QbmmDonorShortfall> donor_shortfall;
};

struct StockShortfall
{
    double available, missing;
};

std::optional<StockShortfall> reserve_stock(Sum& stock, double requested)
{
    const auto available = stock.value();
    stock += -requested;
    const auto remaining = stock.value();
    if (!std::isfinite(remaining) || remaining < 0)
        return StockShortfall{available, -remaining};
    return std::nullopt;
}

void require(bool condition, Status status, std::string_view diagnostic)
{
    if (!condition)
        throw Rejection{status, std::string(diagnostic), std::nullopt};
}

bool positive(double value)
{
    return std::isfinite(value) && value > 0;
}

double nonnegative(double value)
{
    require(std::isfinite(value) && value >= 0, Status::UnrepresentableEndpoint,
        "QBMM endpoint or product cannot be represented as a nonnegative stock.");
    return value;
}

double checked_product(std::initializer_list<double> factors)
{
    try
    {
        return product(factors);
    }
    catch (const std::invalid_argument& error)
    {
        throw Rejection{Status::UnrepresentableEndpoint, error.what(), std::nullopt};
    }
}

MomentSums atom_moments(QbmmAtom atom)
{
    require(positive(atom.count) && positive(atom.mass_over_scale), Status::InvalidEvent,
        "QBMM event atoms require finite positive count and mass.");
    try
    {
        return qbmm_detail::atom_terms(atom.count, atom.mass_over_scale);
    }
    catch (const std::invalid_argument& error)
    {
        throw Rejection{Status::UnrepresentableEndpoint, error.what(), std::nullopt};
    }
}

void accumulate(MomentSums& sums, const MomentSums& terms)
{
    for (std::size_t k = 0; k < sums.size(); ++k)
        sums[k].append(terms[k]);
}

void accumulate(MomentSums& sums, const QbmmEventMoments& terms)
{
    // These ABI fields contain the binary64 values just written by this transaction.
    for (std::size_t k = 0; k < sums.size(); ++k)
        sums[k] += static_cast<double>(terms[k]);
}

QbmmMomentBlock finite_values(const MomentSums& sums)
{
    QbmmMomentBlock result{};
    for (std::size_t k = 0; k < sums.size(); ++k)
    {
        result[k] = sums[k].value();
        require(std::isfinite(result[k]), Status::UnrepresentableEndpoint, "QBMM event moment sum is nonfinite.");
    }
    return result;
}

QbmmEventMoments stored_moments(const QbmmMomentBlock& moments)
{
    return {moments[0], moments[1], moments[2], moments[3]};
}

void append_atom_changes(MomentSums& sums, const QbmmEventReceipt& receipt, bool closed_mass = false)
{
    for (const auto& donor : receipt.donors)
    {
        const auto moments = atom_moments(donor.atom);
        for (std::size_t k = 0; k < sums.size(); ++k)
            if (k != 1 || !closed_mass)
                for (const double part : moments[k].components())
                    sums[k] += -part;
    }
    for (const auto product : receipt.products)
    {
        const auto moments = atom_moments(product);
        for (std::size_t k = 0; k < sums.size(); ++k)
            if (k != 1 || !closed_mass)
                sums[k].append(moments[k]);
    }
}

QbmmDonorAtom donor_atom(const QbmmQuadrature& initial, std::size_t index, double count)
{
    require(index < initial.active_atoms && positive(count), Status::InvalidEvent,
        "QBMM event requires a valid pre-substep donor index and positive count.");
    return {index, {count, initial.atoms[index].mass_over_scale}};
}

double validate_transfer(const QbmmPopulationSchema& schema, const QbmmMaterialTransfer& transfer, double signed_mass,
    const JointStocks* joint)
{
    double transfer_mass = 0;
    try
    {
        // Check composition on this allocation before any opposite transfer can cancel it.
        transfer_mass = schema.scaled_mass(transfer.moles);
    }
    catch (const std::invalid_argument& error)
    {
        throw Rejection{Status::InvalidTransfer, error.what(), std::nullopt};
    }
    require(positive(transfer_mass) && positive(std::abs(signed_mass)) && close(transfer_mass, std::abs(signed_mass)),
        Status::InvalidTransfer, "QBMM material transfer does not match the mass of its atom allocation.");
    if (const auto* phase = std::get_if<QbmmPhaseExchange>(&transfer.counterpart))
    {
        require(static_cast<std::size_t>(phase->phase) < static_cast<std::size_t>(SpeciesPhase::Count),
            Status::InvalidTransfer, "QBMM transfer has an invalid counterpart phase.");
        const auto& catalog = schema.catalog();
        for (std::size_t s = 0; s < transfer.moles.size(); ++s)
            require(transfer.moles[s] == 0 || catalog.allows(catalog.species()[s].id, phase->phase),
                Status::InvalidTransfer, "QBMM transfer species is disallowed in the counterpart phase.");
        if (joint && phase->phase == SpeciesPhase::Resolved)
        {
            const auto direction = signed_mass > 0 ? QbmmPoolConversionDirection::PoolToDispersed
                                                   : QbmmPoolConversionDirection::DispersedToPool;
            require(joint->pool && phase->resolved_pool &&
                        phase->resolved_pool->pool_fingerprint == joint->pool->fingerprint() &&
                        phase->resolved_pool->direction == direction,
                Status::InvalidTransfer, "QBMM Resolved conversion requires the bound pool and matching direction.");
            try
            {
                joint->pool->validate_family(schema, direction);
            }
            catch (const std::invalid_argument& error)
            {
                throw Rejection{Status::InvalidTransfer, error.what(), std::nullopt};
            }
        }
        else
            require(!phase->resolved_pool, Status::InvalidTransfer,
                "QBMM pool conversion provenance requires the joint Resolved event path.");
    }
    else
    {
        const auto& reservoir = std::get<QbmmReservoirExchange>(transfer.counterpart);
        require(!reservoir.reservoir.empty() && std::isfinite(reservoir.energy_j) &&
                    std::ranges::all_of(reservoir.momentum, [](double value) { return std::isfinite(value); }),
            Status::InvalidTransfer, "QBMM external transfer requires a reservoir and finite energy and momentum.");
    }
    return transfer_mass;
}

void reserve_transfer(QbmmEventReceipt& receipt, const QbmmPopulationSchema& schema,
    const QbmmMaterialTransfer& transfer, double signed_mass, Sum& material_mass, const JointStocks* joint)
{
    const auto transferred_mass = validate_transfer(schema, transfer, signed_mass, joint);
    const auto* phase = std::get_if<QbmmPhaseExchange>(&transfer.counterpart);
    require(!phase || !phase->resolved_pool || receipt.kind == QbmmEventKind::Birth ||
                receipt.kind == QbmmEventKind::Disappearance,
        Status::InvalidTransfer, "QBMM Resolved conversions require explicit birth or disappearance.");
    const bool into_family = signed_mass > 0;
    material_mass += into_family ? transferred_mass : -transferred_mass;
    receipt.transfers.push_back({transfer, into_family});
}

QbmmMomentBlock resize_change(QbmmAtom donor, QbmmAtom product)
{
    const double left = donor.mass_over_scale, right = product.mass_over_scale;
    const double difference = right - left;
    const double dH1 = checked_product({donor.count, difference});
    double dH2, dH3;
    const double sum = left + right;
    const double square = left * left;
    // Use the original factor terms at ordinary scales, retaining their
    // residuals before summation. Scale when the size polynomials leave range.
    if (std::isnormal(square) && std::isnormal(right * right) && std::isfinite(std::fma(right, sum, square)))
    {
        Sum squares = product_terms({left, left});
        squares.append(product_terms({left, right}));
        squares.append(product_terms({right, right}));
        dH2 = checked_product({donor.count, difference, sum});
        dH3 = checked_product({donor.count, difference, squares.value()});
    }
    else
    {
        const double scale = std::max(left, right);
        const double ratio = std::min(left, right) / scale;
        dH2 = checked_product({donor.count, difference, scale, 1 + ratio});
        dH3 = checked_product({donor.count, difference, scale, scale, std::fma(ratio, ratio, 1 + ratio)});
    }
    require(positive(std::abs(dH1)) && positive(std::abs(dH2)) && positive(std::abs(dH3)),
        Status::UnrepresentableEndpoint, "QBMM growth or shrinkage moment change cannot be represented.");
    return {0, dH1, dH2, dH3};
}

QbmmEventReceipt make_receipt(const QbmmPopulationSchema& schema, const QbmmQuadrature& initial,
    const QbmmEventBatch& batch, const QbmmPopulationEvent& event, bool adaptive, const JointStocks* joint)
{
    require(!event.provider.empty() && event.provider_revision > 0, Status::InvalidProvenance,
        "QBMM event requires a provider identity and positive revision.");
    QbmmEventReceipt receipt;
    receipt.population = schema.population();
    receipt.provider = event.provider;
    receipt.catalog_fingerprint = schema.catalog().fingerprint();
    receipt.family_fingerprint = schema.fingerprint();
    receipt.provider_revision = event.provider_revision;
    receipt.substep = batch.substep;
    receipt.duration = batch.duration;
    QbmmMomentBlock change{};
    Sum material_mass;

    if (const auto* birth = std::get_if<QbmmBirth>(&event.operation))
    {
        require(!birth->atoms.empty(), Status::InvalidEvent, "QBMM birth requires an explicit positive distribution.");
        receipt.kind = QbmmEventKind::Birth;
        for (const auto& allocation : birth->atoms)
        {
            reserve_transfer(
                receipt, schema, allocation.transfer, atom_moments(allocation.atom)[1].value(), material_mass, joint);
            receipt.products.push_back(allocation.atom);
        }
    }
    else if (const auto* resize = std::get_if<QbmmResize>(&event.operation))
    {
        const auto donor = donor_atom(initial, resize->donor, resize->count);
        const QbmmAtom product{resize->count, resize->mass_over_scale};
        if (adaptive && std::isfinite(product.mass_over_scale) && product.mass_over_scale <= 0)
        {
            const double loss =
                checked_product({donor.atom.mass_over_scale - product.mass_over_scale, donor.atom.count});
            (void) validate_transfer(schema, resize->transfer, -loss, joint);
            throw Rejection{Status::UnrepresentableEndpoint,
                "QBMM resize exceeds the donor size at this duration. Use explicit disappearance at zero.",
                std::nullopt};
        }
        require(positive(product.mass_over_scale) && product.mass_over_scale != donor.atom.mass_over_scale,
            Status::InvalidEvent,
            "QBMM resizing requires a distinct positive product mass. Use explicit disappearance at zero.");
        change = resize_change(donor.atom, product);
        receipt.kind = change[1] > 0 ? QbmmEventKind::Growth : QbmmEventKind::Shrinkage;
        reserve_transfer(receipt, schema, resize->transfer, change[1], material_mass, joint);
        receipt.donors.push_back(donor);
        receipt.products.push_back(product);
    }
    else if (const auto* disappearance = std::get_if<QbmmDisappearance>(&event.operation))
    {
        const auto donor = donor_atom(initial, disappearance->donor, disappearance->count);
        receipt.kind = QbmmEventKind::Disappearance;
        reserve_transfer(
            receipt, schema, disappearance->transfer, -atom_moments(donor.atom)[1].value(), material_mass, joint);
        receipt.donors.push_back(donor);
    }
    else if (const auto* coalescence = std::get_if<QbmmCoalescence>(&event.operation))
    {
        const auto first = donor_atom(initial, coalescence->first, coalescence->count);
        const auto second = donor_atom(initial, coalescence->second, coalescence->count);
        const double a = first.atom.mass_over_scale, b = second.atom.mass_over_scale;
        const double mass = nonnegative(a + b);
        require(mass > std::max(a, b), Status::UnrepresentableEndpoint,
            "QBMM coalescence cannot represent a product larger than both of its parents.");
        const double dH2 = checked_product({coalescence->count, a, b, 2});
        const double dH3 = checked_product({coalescence->count, a, b, mass, 3});
        require(positive(dH2) && positive(dH3), Status::UnrepresentableEndpoint,
            "QBMM coalescence moment change cannot be represented.");
        receipt.kind = QbmmEventKind::Coalescence;
        receipt.donors = {first, second};
        receipt.products.push_back({coalescence->count, mass});
        change = {-coalescence->count, 0, dH2, dH3};
    }
    else
    {
        const auto& breakup = std::get<QbmmBreakup>(event.operation);
        const auto donor = donor_atom(initial, breakup.donor, breakup.count);
        MomentSums per_parent;
        for (const auto daughter : breakup.daughters)
        {
            require(daughter.mass_over_scale <= donor.atom.mass_over_scale, Status::InvalidEvent,
                "QBMM breakup daughter cannot be heavier than its parent.");
            accumulate(per_parent, atom_moments(daughter));
            const double count = checked_product({breakup.count, daughter.count});
            require(positive(count), Status::UnrepresentableEndpoint, "QBMM daughter count cannot be represented.");
            receipt.products.push_back({nonnegative(count), daughter.mass_over_scale});
        }
        const auto daughter_moments = finite_values(per_parent);
        require(daughter_moments[0] >= 1 && close(daughter_moments[1], donor.atom.mass_over_scale),
            Status::InvalidEvent,
            "QBMM breakup requires at least one expected daughter and must conserve parent mass.");
        receipt.kind = QbmmEventKind::Breakup;
        receipt.donors.push_back(donor);
        const auto donor_moments = atom_moments({1, donor.atom.mass_over_scale});
        for (std::size_t k : {0u, 2u, 3u})
        {
            for (const double part : donor_moments[k].components())
                per_parent[k] += -part;
            change[k] = checked_product({per_parent[k].value(), breakup.count});
        }
        // Closed topology, checked against the daughter allocation above.
    }

    MomentSums consumed, created;
    for (const auto& donor : receipt.donors)
        accumulate(consumed, atom_moments(donor.atom));
    for (const auto product : receipt.products)
        accumulate(created, atom_moments(product));
    const auto gross_consumed = finite_values(consumed);
    const auto gross_created = finite_values(created);
    if (receipt.kind == QbmmEventKind::Birth)
        change = gross_created;
    if (receipt.kind == QbmmEventKind::Disappearance)
        for (std::size_t k = 0; k < change.size(); ++k)
            change[k] = -gross_consumed[k];
    require(close(change[1], material_mass.value()), Status::InvalidTransfer,
        "QBMM signed material receipt and atom mass change disagree.");
    MomentSums raw_change;
    append_atom_changes(raw_change, receipt);
    for (std::size_t k = 0; k < raw_change.size(); ++k)
    {
        raw_change[k] += -change[k];
        const double error = std::abs(raw_change[k].value());
        const double gross = std::max(gross_consumed[k], gross_created[k]);
        require(error == 0 || (gross > 0 && error / gross <= qbmm_reconstruction_tolerance),
            Status::InconsistentEndpoint, "QBMM signed event algebra disagrees with the supplied atom allocations.");
    }
    receipt.gross_consumed = stored_moments(gross_consumed);
    receipt.gross_created = stored_moments(gross_created);
    receipt.moment_change = stored_moments(change);
    receipt.material_mass_change_over_scale = material_mass.value();
    return receipt;
}

RawSpeciesStocks make_stocks(const CellSpeciesState& initial, std::optional<RawSpecies> raw)
{
    auto size = initial.amounts.size();
    for (const auto& population : initial.dispersedPopulations)
        size += population.amounts.size();
    require(!raw || raw->size() == size, Status::InvalidState, "QBMM raw species predecessor layout differs.");
    RawSpeciesStocks result;
    result.reserve(size);
    const auto seed = [&](double represented)
    {
        const auto index = result.size();
        auto& stock = result.emplace_back();
        if (raw)
        {
            qbmm_event_detail::RawSpeciesRow parts;
            try
            {
                parts = (*raw)[index];
            }
            catch (const std::invalid_argument& error)
            {
                throw Rejection{Status::InvalidState, error.what(), std::nullopt};
            }
            for (const double part : parts)
            {
                require(std::isfinite(part), Status::InvalidState, "QBMM raw species predecessor is nonfinite.");
                stock += part;
            }
            const auto value = stock.value();
            // The caller already checked the raw rows against the represented inventory.
            // Keep the exact split components even when the caller's projection rounded twice.
            require(std::isfinite(value) && value >= 0 && (value == 0) == (represented == 0), Status::InvalidState,
                "QBMM raw species predecessor has invalid stock or disagrees with its represented occupancy.");
        }
        else
            stock += represented;
    };
    for (const double amount : initial.amounts)
        seed(amount);
    for (const auto& population : initial.dispersedPopulations)
        for (const double amount : population.amounts)
            seed(amount);
    return result;
}

std::optional<std::size_t> counterparty_offset(const QbmmMaterialTransferReceipt& raw)
{
    if (const auto* other = std::get_if<QbmmPhaseExchange>(&raw.transfer.counterpart))
        return static_cast<std::size_t>(other->phase) * raw.transfer.moles.size();
    return std::nullopt;
}

QbmmMomentBlock cell_moments(const QbmmPopulationSchema& schema, QbmmCellView cell, Status failure)
{
    try
    {
        return qbmm_cell_moments(schema, cell);
    }
    catch (const std::invalid_argument& error)
    {
        throw Rejection{failure, error.what(), std::nullopt};
    }
}

void check_endpoint_changes(
    const QbmmQuadrature& pre, const QbmmMomentBlock& constructive, const QbmmPopulationEndpoint& endpoint)
{
    MomentSums replay;
    std::array<Sum, 2> retained;
    for (std::size_t i = 0; i < pre.active_atoms; ++i)
        retained[i] += pre.atoms[i].count;
    // Replay debits in count space before weighting them. Weighting two large
    // competing debits separately could obscure exact depletion of an atom.
    for (const auto& receipt : endpoint.receipts)
    {
        for (const auto& donor : receipt.donors)
            retained[donor.index] += -donor.atom.count;
        for (const auto product : receipt.products)
            accumulate(replay, atom_moments(product));
    }
    for (std::size_t i = 0; i < pre.active_atoms; ++i)
        if (const auto count = retained[i].value(); count > 0)
            accumulate(replay, atom_moments({count, pre.atoms[i].mass_over_scale}));
    const auto expected = finite_values(replay);
    for (std::size_t k = 0; k < expected.size(); ++k)
        require(close(expected[k], constructive[k]), Status::InconsistentEndpoint,
            "QBMM signed event moments do not reproduce the constructive endpoint.");
}
QbmmPopulationAdvance advance_population(const QbmmPopulationSchema& schema, const CellSpeciesState& initial,
    QbmmCellView pre_cell, const QbmmEventBatch& batch, std::optional<RawSpecies> raw_species,
    qbmm_event_detail::StageMomentChanges* adaptive_changes, JointStocks* joint = nullptr)
{
    std::optional<std::size_t> failed_event;
    try
    {
        try
        {
            initial.validate(schema.catalog());
        }
        catch (const std::invalid_argument& error)
        {
            throw Rejection{Status::InvalidState, error.what(), std::nullopt};
        }
        const auto family =
            std::ranges::find(initial.dispersedPopulations, schema.population(), &SpeciesPopulationState::id);
        require(family != initial.dispersedPopulations.end(), Status::InvalidState,
            "QBMM species state is missing the schema's named dispersed family.");
        require(pre_cell.species_moles.data() == family->amounts.data() &&
                    pre_cell.species_moles.size() == family->amounts.size(),
            Status::InvalidState, "QBMM initial cell view must alias the named family's authoritative species row.");
        const auto canonical_pre = cell_moments(schema, pre_cell, Status::InvalidState);
        const auto pre = invert_qbmm_moments(canonical_pre);
        if (!pre.valid())
            throw Rejection{Status::InvalidState,
                "QBMM predecessor '" + schema.population() + "' failed inversion (" +
                    qbmm_inversion_status_name(pre.status) + ").",
                std::nullopt};
        require(batch.family_fingerprint == schema.fingerprint() && std::isfinite(batch.duration) &&
                    batch.duration >= 0 && (batch.events.empty() || batch.duration > 0),
            Status::InvalidProvenance,
            "QBMM batch requires the matching family fingerprint and valid substep duration.");

        QbmmPopulationEndpoint next{joint ? CellSpeciesState{} : initial, pre_cell.number, pre_cell.shape, pre, {}, {},
            {}, {}, schema.fingerprint()};
        RawSpeciesStocks local_stocks;
        if (!joint && (raw_species || !batch.events.empty()))
            local_stocks = make_stocks(initial, raw_species);
        if (batch.events.empty())
        {
            if (adaptive_changes)
                *adaptive_changes = {};
            return {Status::Accepted, std::move(next), std::nullopt, {}, std::nullopt};
        }

        const auto family_index = family - initial.dispersedPopulations.begin();
        const auto unnamed_size = initial.amounts.size();
        const auto species_count = family->amounts.size();
        const auto stocks = std::span{joint ? joint->remaining : local_stocks};
        const auto family_stocks = stocks.subspan(unnamed_size + family_index * species_count, species_count);
        const auto unnamed_remaining = stocks.first(unnamed_size);
        const auto unnamed_credits = joint ? std::span{joint->credits} : unnamed_remaining;
        std::array<Sum, 2> remaining_count;
        for (std::size_t i = 0; i < pre.active_atoms; ++i)
            remaining_count[i] += pre.atoms[i].count;
        bool checked_pool_withdrawal = false;
        next.receipts.reserve(batch.events.size());

        for (std::size_t i = 0; i < batch.events.size(); ++i)
        {
            failed_event = i;
            auto receipt = make_receipt(schema, pre, batch, batch.events[i], adaptive_changes != nullptr, joint);
            for (const auto& donor : receipt.donors)
            {
                const auto shortfall = reserve_stock(remaining_count[donor.index], donor.atom.count);
                if (shortfall)
                    throw Rejection{Status::CountDonorOverdraw, "QBMM events exceed an original atom count donor.",
                        QbmmDonorShortfall{donor.index, shortfall->available, donor.atom.count, shortfall->missing}};
            }
            for (const auto& raw : receipt.transfers)
            {
                const auto counterpart = counterparty_offset(raw);
                if (!raw.into_family || counterpart)
                {
                    const auto* phase = std::get_if<QbmmPhaseExchange>(&raw.transfer.counterpart);
                    if (!checked_pool_withdrawal && raw.into_family && phase && phase->resolved_pool)
                    {
                        try
                        {
                            (void) schema.scaled_mass(
                                std::span{initial.amounts}.subspan(*counterpart, raw.transfer.moles.size()));
                        }
                        catch (const std::invalid_argument& error)
                        {
                            throw Rejection{Status::InvalidTransfer, error.what(), std::nullopt};
                        }
                        checked_pool_withdrawal = true;
                    }
                    const auto donors = raw.into_family ? unnamed_remaining.subspan(*counterpart) : family_stocks;
                    for (std::size_t s = 0; s < raw.transfer.moles.size(); ++s)
                    {
                        const auto requested = raw.transfer.moles[s];
                        const auto shortfall = reserve_stock(donors[s], requested);
                        if (shortfall)
                        {
                            const auto donor_phase = raw.into_family ? phase->phase : SpeciesPhase::Dispersed;
                            const QbmmSpeciesDonor species{schema.catalog().species()[s].id, donor_phase,
                                raw.into_family ? std::string{} : schema.population()};
                            throw Rejection{Status::SpeciesDonorOverdraw,
                                "QBMM transfers exceed an original species donor stock.",
                                QbmmDonorShortfall{species, shortfall->available, requested, shortfall->missing}};
                        }
                    }
                }
            }
            next.receipts.push_back(std::move(receipt));
        }
        failed_event.reset();

        MomentSums measure;
        for (std::size_t i = 0; i < pre.active_atoms; ++i)
        {
            const auto count = nonnegative(remaining_count[i].value());
            if (count > 0)
                accumulate(measure, atom_moments({count, pre.atoms[i].mass_over_scale}));
        }
        MomentSums changes, consumed, created;
        Sum next_count;
        next_count += pre_cell.number;
        for (const auto& receipt : next.receipts)
        {
            if (receipt.kind == QbmmEventKind::Birth || receipt.kind == QbmmEventKind::Breakup)
                append_atom_changes(changes, receipt, receipt.kind == QbmmEventKind::Breakup);
            else
                accumulate(changes, receipt.moment_change);
            accumulate(consumed, receipt.gross_consumed);
            accumulate(created, receipt.gross_created);
            for (const auto& donor : receipt.donors)
                next_count += -donor.atom.count;
            for (const auto product : receipt.products)
            {
                next_count += product.count;
                accumulate(measure, atom_moments(product));
            }
            for (const auto& raw : receipt.transfers)
            {
                const auto counterpart = counterparty_offset(raw);
                if (raw.into_family || counterpart)
                {
                    const auto receivers = raw.into_family ? family_stocks : unnamed_credits.subspan(*counterpart);
                    for (std::size_t s = 0; s < raw.transfer.moles.size(); ++s)
                        receivers[s] += raw.transfer.moles[s];
                }
            }
        }
        // Evaluate H0 + delta by its well-conditioned form. If more than half of
        // H0 disappears, sum the surviving donor weights and positive products.
        // Subtracting rounded reconstructed donors from H0 can otherwise leave
        // the initial inversion residual larger than the entire surviving stock.
        // For small changes keep the compensated signed update from canonical H0.
        if (measure[0].value() < pre_cell.number / 2)
            next_count = measure[0];
        // Subtract from the compensated total before rounding the endpoint to double.
        auto count_change = next_count;
        count_change += -pre_cell.number;
        next.moment_change = stored_moments(finite_values(changes));
        next.moment_change[0] = count_change.value();
        next.gross_consumed = stored_moments(finite_values(consumed));
        next.gross_created = stored_moments(finite_values(created));

        const auto constructive_raw = finite_values(measure);
        check_endpoint_changes(pre, constructive_raw, next);
        const auto& constructive = constructive_raw;
        next.count = nonnegative(next_count.value());
        next.shape = {constructive[2], constructive[3]};
        auto& next_species = joint ? joint->proposed : next.species;
        auto& next_family = next_species.dispersedPopulations[family_index].amounts;
        if (!joint)
            for (std::size_t i = 0; i < unnamed_size; ++i)
                next.species.amounts[i] = nonnegative(unnamed_remaining[i].value());
        for (std::size_t s = 0; s < next_family.size(); ++s)
            next_family[s] = nonnegative(family_stocks[s].value());
        const QbmmCellView post_cell{schema.population(), next_species.schemaFingerprint, next_family, next.count,
            next.shape, next.family_fingerprint};
        const auto post = cell_moments(schema, post_cell, Status::InconsistentEndpoint);
        for (std::size_t k = 0; k < post.size(); ++k)
            require((post[k] == 0) == (constructive[k] == 0) && close(post[k], constructive[k]),
                Status::InconsistentEndpoint,
                "QBMM constructive moments disagree with authoritative species or count.");
        next.quadrature = invert_qbmm_moments(post);
        if (!next.quadrature.valid())
            throw Rejection{Status::InconsistentEndpoint,
                "QBMM endpoint '" + schema.population() + "' failed inversion (" +
                    qbmm_inversion_status_name(next.quadrature.status) + ").",
                std::nullopt};
        if (adaptive_changes)
            *adaptive_changes = {count_change, {changes[2], changes[3]}};
        return {Status::Accepted, std::move(next), std::nullopt, {}, std::nullopt};
    }
    catch (const Rejection& error)
    {
        std::optional<QbmmRejectedEventReceipt> rejected;
        if (failed_event)
            rejected =
                QbmmRejectedEventReceipt{schema.population(), batch.family_fingerprint, schema.catalog().fingerprint(),
                    batch.substep, batch.duration, batch.events[*failed_event], error.status, error.donor_shortfall};
        return {error.status, std::nullopt, failed_event, error.diagnostic, std::move(rejected)};
    }
}
} // namespace

QbmmPopulationAdvance advance_qbmm_population(const QbmmPopulationSchema& schema, const CellSpeciesState& initial,
    QbmmCellView pre_cell, const QbmmEventBatch& batch)
{
    return advance_population(schema, initial, pre_cell, batch, std::nullopt, nullptr);
}

namespace
{
QbmmJointPopulationAdvance advance_populations(const CellSpeciesState& initial,
    std::span<const QbmmFamilyEventInput> families, const QbmmBulkGasPoolBinding* resolved_pool,
    std::optional<RawSpecies> raw, RawSpeciesStocks* accepted_stocks,
    std::span<qbmm_event_detail::StageMomentChanges> adaptive_changes, std::span<QbmmEventMoments> moment_changes)
{
    if (families.empty())
        return {Status::InvalidProvenance, std::nullopt, std::nullopt, std::nullopt,
            "QBMM joint advance requires at least one family.", std::nullopt};

    std::vector<std::size_t> order(families.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::ranges::stable_sort(order, {}, [&](std::size_t i) { return families[i].schema.population(); });
    for (std::size_t i = 1; i < order.size(); ++i)
        if (families[order[i - 1]].schema.population() == families[order[i]].schema.population())
            return {Status::InvalidProvenance, std::nullopt, order[i], std::nullopt,
                "QBMM joint advance requires distinct family identities.", std::nullopt};

    try
    {
        if (resolved_pool)
            resolved_pool->validate_inventory(initial);
        else
            initial.validate(families[order.front()].schema.catalog());
    }
    catch (const std::invalid_argument& error)
    {
        return {Status::InvalidState, std::nullopt, std::nullopt, std::nullopt, error.what(), std::nullopt};
    }

    if ((!adaptive_changes.empty() && adaptive_changes.size() != families.size()) ||
        (!moment_changes.empty() && moment_changes.size() != families.size()))
        return {Status::InvalidState, std::nullopt, std::nullopt, std::nullopt, "QBMM joint moment layout differs.",
            std::nullopt};

    RawSpeciesStocks remaining;
    try
    {
        remaining = make_stocks(initial, raw);
    }
    catch (const Rejection& error)
    {
        return {error.status, std::nullopt, std::nullopt, std::nullopt, error.diagnostic, std::nullopt};
    }
    QbmmJointPopulationEndpoint next{initial, std::vector<QbmmFamilyEventEndpoint>(families.size())};
    const auto unnamed_size = initial.amounts.size();
    JointStocks stocks{std::move(remaining), RawSpeciesStocks(unnamed_size), resolved_pool, next.species};
    std::vector<qbmm_event_detail::StageMomentChanges> next_adaptive_changes(adaptive_changes.size());
    std::vector<QbmmEventMoments> next_moment_changes(moment_changes.size());

    const auto& stage = families[order.front()].batch;
    for (const auto i : order)
    {
        const auto& input = families[i];
        if (input.batch.substep != stage.substep || input.batch.duration != stage.duration)
            return {Status::InvalidProvenance, std::nullopt, i, std::nullopt,
                "QBMM joint families must share the same substep and duration.", std::nullopt};
        auto advance = advance_population(input.schema, initial, input.pre_cell, input.batch, std::nullopt,
            next_adaptive_changes.empty() ? nullptr : &next_adaptive_changes[i], &stocks);
        if (!advance.endpoint)
            return {advance.status, std::nullopt, i, advance.failed_event, std::move(advance.diagnostic),
                std::move(advance.rejected_event)};

        auto& family = *advance.endpoint;
        if (!next_moment_changes.empty())
            next_moment_changes[i] = family.moment_change;
        next.families[i] = {
            family.count, family.shape, family.quadrature, std::move(family.receipts), family.family_fingerprint};
    }

    try
    {
        for (std::size_t i = 0; i < unnamed_size; ++i)
        {
            auto& stock = stocks.remaining[i];
            stock.append(stocks.credits[i]);
            next.species.amounts[i] = nonnegative(stock.value());
        }
    }
    catch (const Rejection& error)
    {
        return {error.status, std::nullopt, std::nullopt, std::nullopt, error.diagnostic, std::nullopt};
    }
    if (accepted_stocks)
        *accepted_stocks = std::move(stocks.remaining);
    std::ranges::copy(next_adaptive_changes, adaptive_changes.begin());
    std::ranges::copy(next_moment_changes, moment_changes.begin());
    return {Status::Accepted, std::move(next), std::nullopt, std::nullopt, {}, std::nullopt};
}

} // namespace

QbmmJointPopulationAdvance advance_qbmm_populations(const CellSpeciesState& initial,
    std::span<const QbmmFamilyEventInput> families, const QbmmBulkGasPoolBinding* resolved_pool)
{
    return advance_populations(initial, families, resolved_pool, std::nullopt, nullptr, {}, {});
}

QbmmJointPopulationAdvance qbmm_event_detail::advance_joint_with_raw_species(const CellSpeciesState& initial,
    std::span<const QbmmFamilyEventInput> families, const QbmmBulkGasPoolBinding& pool, RawSpecies raw_species,
    RawSpeciesStocks& accepted_stocks, std::span<StageMomentChanges> adaptive_changes,
    std::span<QbmmEventMoments> moment_changes)
{
    return advance_populations(
        initial, families, &pool, raw_species, &accepted_stocks, adaptive_changes, moment_changes);
}

QbmmPopulationAdvance qbmm_event_detail::advance_with_raw_species(const QbmmPopulationSchema& schema,
    const CellSpeciesState& initial, QbmmCellView pre_cell, const QbmmEventBatch& batch, RawSpecies raw_species,
    StageMomentChanges* adaptive_changes)
{
    return advance_population(schema, initial, pre_cell, batch, raw_species, adaptive_changes);
}

} // namespace SimpleFluid::Reacting
