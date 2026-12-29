/** @file LowMachFilmResponse.hh
 * @brief Segment source packets and optional frozen-film pressure derivatives.
 */
#pragma once

#include "MoM/details/EqmomPopulationStepper.hh"
#include "utils/CompensatedSum.hh"
#include <optional>
#include <vector>

namespace SimpleFluid::Reacting::vented_detail
{
// At fixed temperature, R is proportional to p_b^(-1/3) and
// p_b = p + 2 sigma / R. This includes the Laplace amplification.
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL inline double ideal_henry_derivative(
    double henry, double pressure, double internal_pressure)
{
    return henry / (1. - (1. - pressure / internal_pressure) / 3.);
}

struct SegmentTransfer
{
    double birth_kg = 0., film_kg = 0., birth_count = 0., film_count = 0., film_donor_kg = 0.;
    std::optional<double> film_kg_per_pa; ///< Signed dM/dp, including the shared dissolved response.
};

/** Accepted source stages only, before a thermal replay can compact the
 * per-donor allocations. Retain no callbacks in the published receipt.
 */
class SIMPLEFLUID_SOLVERS_LOCAL FilmResponse
{
public:
    FilmResponse(const EqmomPopulationSchema& family, const EqmomEventBatch& events, bool enabled = true,
        const CellSpeciesState* donor = nullptr);
    void accept(const EqmomSubstepReplayRecord& record);
    [[nodiscard]] std::vector<SegmentTransfer> finish() const;

private:
    using Sum = detail::CompensatedSum<double>;
    struct Totals
    {
        Sum births, birth_mass, films, donor_mass, film_mass, derivative;
        Sum exposure, shifted;
    };
    const EqmomPopulationSchema& family;
    std::vector<Totals> totals;
    const eqmom_source_detail::FrozenMassFilmLaw::PressureProvider* partial = nullptr;
    double liquid_volume = 0., pool_derivative = 0.;
    bool film = false;
    std::optional<double> dissolved;
    std::size_t species = 0;
};

} // namespace SimpleFluid::Reacting::vented_detail
