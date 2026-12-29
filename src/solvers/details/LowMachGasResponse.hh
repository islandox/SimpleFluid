/** @file LowMachGasResponse.hh
 * @brief Local gas source response in one coupled vented preview.
 */
#pragma once

#include "materials/SpeciesState.hh"
#include "solvers/details/LowMachFilmResponse.hh"
#include "solvers/details/LowMachGasInventory.hh"
#include "utils/export_helper.hh"
#include <span>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace eqmom_native_detail
{
struct SourceReceipt;
}

namespace vented_detail
{
/** Pressure increments are relative to the current source sample. Compliance
 * is positive for compression. At the kink retain the sampled branch.
 */
struct SIMPLEFLUID_SOLVERS_LOCAL GasHinge
{
    double c_on = 0., c_off = 0.; ///< Source compliance below and above onset, m^3/Pa.
    double switch_delta = 0.;     ///< Pressure increment to onset, Pa.
    bool forming = false;

    [[nodiscard]] double slope(double dp) const;
    [[nodiscard]] double change(double dp) const; ///< Signed compression from zero to dp, m^3.
};

/** History of actual source sweeps for one owned gas phase. */
struct SIMPLEFLUID_SOLVERS_LOCAL GasHistory
{
    GasHinge hinge;
    double source_mass = 0.;
    bool occupied = false, forming = false, repartitioned = false;

    double update(double p, double source, double mass, double volume, double fixed_compliance, bool producing,
        const eqmom_native_detail::SourceReceipt* receipt = nullptr);
    double update_forming(double p, double source, double mass, double volume, double fixed_compliance,
        const eqmom_native_detail::SourceReceipt& receipt, const SpeciesCatalog& catalog);

    void observe_partition(const eqmom_native_detail::SourceReceipt* receipt);

private:
    friend struct GasResponse;
    struct Sample
    {
        double pressure = 0., source = 0., specific_volume = 0.;
    };
    Sample on, off;
    double active = 0., film = 0.;
    std::vector<double> partition;

    double sample(double p, double source, double mass, double volume, double fixed_compliance, bool producing,
        const eqmom_native_detail::SourceReceipt* receipt, const SpeciesCatalog* catalog, double donor_share = 1.);
    void fit(double p);
};

/** The sectional fit is in kilograms. Its volume conversion follows the
 * current segment EOS, independently of the mass already in the stock.
 */
struct SIMPLEFLUID_SOLVERS_LOCAL SegmentResponse
{
    GasHistory births;
    double previous_pressure = 0., previous_film = 0.;
    double film_compliance = 0., representative_mass = 0.;
};

struct SIMPLEFLUID_SOLVERS_LOCAL GasResponse : GasHistory
{
    GasInventory inventory;
    std::vector<SegmentResponse> segments;
    double isothermal = 0.;
    double sampled_pressure = 0.; ///< Rate-law input, which can differ from the caloric anchor.

    void sample_segments(GasInventory anchor, std::span<const SegmentTransfer> transfers, double pressure, double fixed,
        const eqmom_native_detail::SourceReceipt* receipt, const SpeciesCatalog& catalog, bool track_births);
    [[nodiscard]] bool crossed(double previous, double current) const;
};

struct SIMPLEFLUID_SOLVERS_LOCAL PressureInterval
{
    double volume, lower, upper; ///< Trial cell volume and open pressure increment bounds.
};

struct SIMPLEFLUID_SOLVERS_LOCAL Compression
{
    double change = 0., tangent = 0.;
    bool valid = true;
};

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL Compression gas_response(
    std::span<const GasResponse> phases, double fixed, double dp);

/** Include the cell's fixed-stock EOS compliance exactly once. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL double gas_slope(std::span<const GasResponse> phases, double fixed, double dp);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL double gas_change(std::span<const GasResponse> phases, double fixed, double dp);
} // namespace vented_detail
} // namespace SimpleFluid::Reacting
