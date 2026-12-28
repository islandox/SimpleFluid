/** @file EqmomPopulationFilmSolve.hh
 * @brief Private film sample, reuse table, and continuous solve interface.
 */
#pragma once

#include "MoM/details/EqmomPopulationEventWork.hh"

#include <memory>

namespace SimpleFluid::Reacting::eqmom_event_detail
{
// A distinct callable keeps the existing frozen-law ABI intact. The provider
// must be pure and bound every returned binary64 value on the closed kg interval.
struct SIMPLEFLUID_EQUATIONS_LOCAL EnclosedFilmLaw
{
    using Bounds = eqmom_source_detail::FrozenMassFilmLaw::Bounds;
    std::function<EqmomFilmValues(double, std::uint32_t)> evaluate;
    eqmom_source_detail::FrozenMassFilmLaw::Enclosure enclose;
    EqmomFilmValues operator()(const EqmomSecondaryPoint& p, std::uint32_t regime) const
    {
        return evaluate(p.physical_mass_kg, regime);
    }
};

// The centered rate reverts to the original donor law if its explicit
// predictor leaves the donor segment. That switch can precede or follow
// the implicit endpoint's crossing and needs its own quadrature cut.
struct SIMPLEFLUID_EQUATIONS_LOCAL CenteredFilmLaw
{
    const EqmomPopulationSchema& schema;
    decltype(EqmomImplicitFilm::values) law;
    double dissolved, molar, volume, half;

    [[nodiscard]] double predict(const EqmomSecondaryPoint& donor, const EqmomFilmValues& initial) const;
    EqmomFilmValues operator()(const EqmomSecondaryPoint& donor, std::uint32_t regime) const;
};

struct FilmSample
{
    double alpha, equilibrium;
    double amount = 0., mass = 0.;
    bool exhausted = false;
    double per_bubble_amount = 0.;
    eqmom_source_detail::FilmReceiver receiver{};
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

SIMPLEFLUID_EQUATIONS_LOCAL void match_film_base(const eqmom_coordinate_detail::EqmomSegmentCoordinate& coordinate,
    std::span<const double> target, std::span<EqmomSecondaryPoint> points, double tolerance,
    const SourceWork* work = nullptr, std::span<const FilmSample> samples = {});
SIMPLEFLUID_EQUATIONS_LOCAL EqmomFilmValues film_values(
    const SourceWork& work, const EqmomSecondaryPoint& point, FilmCoefficientReuse* reuse);
SIMPLEFLUID_EQUATIONS_LOCAL void add_film_signature(const EqmomPopulationSchema& schema,
    const eqmom_source_detail::EqmomOverlap& overlap, MomentSums& sums, std::size_t donor, double local, double before,
    double after, double original_weight, int shift);
SIMPLEFLUID_EQUATIONS_LOCAL bool solve_continuous_film(SourceWork& work, std::size_t species, double available,
    bool complete_dissolution, FilmCoefficientReuse* reuse, double& solved, std::vector<EqmomSecondaryPoint>& points,
    std::vector<FilmSample>& samples, BirthBudget* budget = nullptr);
} // namespace SimpleFluid::Reacting::eqmom_event_detail
