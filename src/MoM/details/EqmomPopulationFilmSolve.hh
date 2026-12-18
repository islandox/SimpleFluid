/** @file EqmomPopulationFilmSolve.hh
 * @brief Private film sample, reuse table, and continuous solve interface.
 */
#pragma once

#include "MoM/details/EqmomPopulationEventWork.hh"

#include <memory>

namespace SimpleFluid::Reacting::eqmom_event_detail
{
struct FilmSample
{
    double alpha, equilibrium;
    double amount = 0., mass = 0.;
    bool exhausted = false;
    double per_bubble_amount = 0.;
};

// A table belongs to one cell and never outlives its local advance.
// Only an explicitly frozen law can reuse coefficients across comparisons.
// Stage-dependent film alpha, root and terminal decisions stay in each attempt.
class SIMPLEFLUID_EQUATIONS_LOCAL FilmCoefficientReuse
{
public:
    explicit FilmCoefficientReuse(bool window = false) : window_(window) {}
    bool begin(const EqmomImplicitFilm& film);
    EqmomFilmValues values(const EqmomImplicitFilm& law, const EqmomSecondaryPoint& point, std::uint32_t regime);

private:
    static constexpr std::size_t ways = 4, window_buckets = 4096, comparison_buckets = 512;
    struct Entry
    {
        std::uint64_t mass_bits;
        std::uint32_t regime;
        EqmomFilmValues values;
    };
    struct Bucket
    {
        std::array<Entry, ways> entries;
        std::uint8_t size = 0, next = 0;
    };
    std::unique_ptr<Bucket[]> table_;
    std::optional<eqmom_source_detail::FrozenMassFilmLaw> law_;
    SpeciesId species_{};
    int rounding_ = 0;
    bool window_, collect_ = true;
};

SIMPLEFLUID_EQUATIONS_LOCAL EqmomFilmValues film_values(
    const SourceWork& work, const EqmomSecondaryPoint& point, FilmCoefficientReuse* reuse);
SIMPLEFLUID_EQUATIONS_LOCAL void add_film_signature(const EqmomPopulationSchema& schema,
    const eqmom_source_detail::EqmomOverlap& overlap, MomentSums& sums, std::size_t donor, double local, double before,
    double after, double original_weight, int shift);
SIMPLEFLUID_EQUATIONS_LOCAL bool solve_continuous_film(SourceWork& work, std::size_t species, double available,
    bool complete_dissolution, FilmCoefficientReuse* reuse, double& solved, std::vector<EqmomSecondaryPoint>& points,
    std::vector<FilmSample>& samples, BirthBudget* budget = nullptr);
} // namespace SimpleFluid::Reacting::eqmom_event_detail
