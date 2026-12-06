/** @file ReferenceVolumeProperties.hh
 * @brief Scalar reference-volume properties for prescribed-density thermal storage.
 */
#pragma once

#include "materials/SpeciesState.hh"
#include "utils/details/Binary64Arithmetic.hh"
#include "utils/export_helper.hh"

#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
/** This is a scalar-volume approximation, not a mixture EOS or phase-U owner.
 * Additive gas molar volumes are supplied in catalog order. Forbidden gas species
 * have zero entries. The liquid reference density and thermal rho_ref/cp are fixed.
 * Carried sensible enthalpy remains a trace; only declared heat below debits cp*T.
 */
struct BoussReferenceVolume
{
    std::string identity;
    std::uint64_t revision = 0, schemaFingerprint = 0;
    double liquidDensity = 0, thermalDensity = 0, heatCapacity = 0;
    std::vector<double> gasMolarVolumes; ///< m3/mol, independent of temperature and pressure.
};

namespace reference_volume_detail
{
using namespace detail::binary64;
using RawAmount = std::array<long double, 2>;

SIMPLEFLUID_EQUATIONS_LOCAL inline void require(bool value, const char* message)
{
    if (!value)
        throw std::invalid_argument(message);
}

SIMPLEFLUID_EQUATIONS_LOCAL inline bool positive(double value)
{
    return std::isfinite(value) && value > 0;
}

SIMPLEFLUID_EQUATIONS_LOCAL inline double narrow(double value)
{
    require(std::isfinite(value), "Bouss material/energy receipt cannot be represented.");
    return value;
}

SIMPLEFLUID_EQUATIONS_LOCAL inline void validate_binding(
    const SpeciesCatalog& catalog, const BoussReferenceVolume& volumes)
{
    require(!volumes.identity.empty() && volumes.revision > 0 && volumes.schemaFingerprint == catalog.fingerprint() &&
                positive(volumes.liquidDensity) && positive(volumes.thermalDensity) && positive(volumes.heatCapacity) &&
                volumes.gasMolarVolumes.size() == catalog.species().size(),
        "Bouss reference-volume/scalar-energy binding is invalid.");
    for (std::size_t s = 0; s < catalog.species().size(); ++s)
    {
        const auto id = catalog.species()[s].id;
        const bool allowed = catalog.allows(id, SpeciesPhase::Resolved) || catalog.allows(id, SpeciesPhase::Dispersed);
        require(allowed ? positive(volumes.gasMolarVolumes[s]) : volumes.gasMolarVolumes[s] == 0,
            "Supply an explicit positive molar volume exactly for gas-capable catalog species.");
    }
}

SIMPLEFLUID_EQUATIONS_LOCAL inline void validate_query(
    const SpeciesCatalog& catalog, const BoussReferenceVolume& volumes, const CellSpeciesState& state)
{
    state.validate(catalog);
    require(volumes.schemaFingerprint == catalog.fingerprint() &&
                volumes.gasMolarVolumes.size() == catalog.species().size() && positive(volumes.liquidDensity),
        "Bouss volume query uses a foreign or malformed reference binding.");
}

SIMPLEFLUID_EQUATIONS_LOCAL inline int capacity_shift(double volume, double fraction)
{
    if (fraction == 0 || volume * fraction >= 0x1p-968)
        return 0;
    // Preserve both terms of a small product before testing its strict sign.
    return -(std::ilogb(volume) + std::ilogb(fraction));
}

SIMPLEFLUID_EQUATIONS_LOCAL inline Sum volume_margin(const SpeciesCatalog& catalog, const BoussReferenceVolume& volumes,
    const CellSpeciesState& state, const Sum& capacity, int shift, const std::vector<RawAmount>* raw = nullptr)
{
    Sum margin = capacity;
    // A full normal-range capacity can still be crossed by a separate
    // represented species stock whose occupied-volume product loses its
    // residual below binary64. Lift such products before testing the sign.
    constexpr int subnormal_shift = std::numeric_limits<double>::max_exponent - 2;
    Sum subnormal_balance;
    bool unresolved_debit = false;
    const auto append = [&](double amount, double molarVolume)
    {
        if (shift == 0 && amount != 0 && molarVolume > 0 && std::abs(amount * molarVolume) < 0x1p-968)
        {
            Sum term;
            append_scaled_product(term, -amount, molarVolume, subnormal_shift);
            unresolved_debit |= amount > 0 && term.value() == 0;
            subnormal_balance.append(term);
        }
        else
            append_scaled_product(margin, -amount, molarVolume, shift);
    };
    const std::size_t count = catalog.species().size();
    const auto withdraw = [&](std::size_t species, std::size_t slot, double amount)
    {
        const double molarVolume = volumes.gasMolarVolumes[species];
        if (raw)
        {
            const auto stock = storage_sum(raw->at(slot));
            // Recenter before scaling so a canceled high part cannot overflow.
            const double center = stock.value();
            auto low = stock;
            low += -center;
            append(center, molarVolume);
            append(low.value(), molarVolume);
            return center > 0 && molarVolume > 0;
        }
        append(amount, molarVolume);
        return amount > 0 && molarVolume > 0;
    };
    bool occupied = false;
    for (std::size_t s = 0; s < count; ++s)
    {
        const auto id = catalog.species()[s].id;
        for (const auto phase : {SpeciesPhase::Resolved, SpeciesPhase::Dispersed})
            occupied |= withdraw(s, static_cast<std::size_t>(phase) * count + s, state.amount(catalog, id, phase));
        for (std::size_t p = 0; p < state.dispersedPopulations.size(); ++p)
            occupied |= withdraw(s, state.amounts.size() + p * count + s, state.dispersedPopulations[p].amounts[s]);
    }
    if (subnormal_balance.value() != 0 || unresolved_debit)
    {
        const double center = margin.value();
        const double scaled = std::scalbn(center, subnormal_shift);
        if (std::isfinite(scaled))
        {
            margin += -center;
            subnormal_balance += scaled;
            subnormal_balance += std::scalbn(margin.value(), subnormal_shift);
            const double checked = subnormal_balance.value();
            double amount = std::scalbn(checked, -subnormal_shift);
            if (amount == 0 && (checked < 0 || (checked == 0 && unresolved_debit)))
                amount = -std::numeric_limits<double>::denorm_min();
            else if (amount > 0 && std::scalbn(amount, subnormal_shift) > checked)
                amount = std::nextafter(amount, 0.);
            margin = {};
            if (std::isnormal(amount))
                for (const double part : subnormal_balance.components())
                    margin += std::scalbn(part, -subnormal_shift);
            else
                margin += amount;
        }
        else
            for (const double part : subnormal_balance.components())
                margin += std::scalbn(part, -subnormal_shift);
    }
    if (capacity.value() == 0 && occupied && margin.value() == 0)
        margin += -std::numeric_limits<double>::denorm_min();
    return margin;
}

SIMPLEFLUID_EQUATIONS_LOCAL inline double gas_volume(
    const SpeciesCatalog& catalog, const BoussReferenceVolume& volumes, const CellSpeciesState& state)
{
    validate_query(catalog, volumes, state);
    Sum value;
    for (std::size_t s = 0; s < catalog.species().size(); ++s)
    {
        const auto id = catalog.species()[s].id;
        const double molarVolume = volumes.gasMolarVolumes[s];
        append_product(value, state.amount(catalog, id, SpeciesPhase::Resolved), molarVolume);
        // Avoid aggregating a rounded total across independently retained named bins.
        append_product(value, state.amount(catalog, id, SpeciesPhase::Dispersed), molarVolume);
        for (const auto& p : state.dispersedPopulations)
            append_product(value, p.amounts[s], molarVolume);
    }
    return narrow(value.value());
}

SIMPLEFLUID_EQUATIONS_LOCAL inline double liquid_volume(
    const SpeciesCatalog& catalog, const BoussReferenceVolume& volumes, const CellSpeciesState& state)
{
    validate_query(catalog, volumes, state);
    Sum value;
    for (const auto& species : catalog.species())
        for (const auto phase : {SpeciesPhase::Liquid, SpeciesPhase::Dissolved})
            value.append(
                product_terms({state.amount(catalog, species.id, phase), species.molarMass}, volumes.liquidDensity));
    return narrow(value.value());
}

} // namespace reference_volume_detail
} // namespace SimpleFluid::Reacting
