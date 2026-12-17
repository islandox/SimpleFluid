/** @file EqmomFilmCoefficientReuseTests.cc
 * @brief Exact frozen-law identity and bounded lookup tests.
 */
#include "MoM/details/EqmomPopulationFilmSolve.hh"

#include <gtest/gtest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace SimpleFluid::Reacting
{
namespace
{
thread_local std::size_t film_calls = 0;

EqmomFilmValues sample_coefficients(double mass, std::uint32_t regime, double equilibrium)
{
    ++film_calls;
    return {mass, 1. + regime, equilibrium};
}

TEST(EqmomFilmCoefficientReuseTest, KeepsExactKeysWhenTheTableSpills)
{
    using eqmom_event_detail::FilmCoefficientReuse;
    using eqmom_source_detail::FrozenMassFilmLaw;
    const EqmomImplicitFilm full{7, 1., FrozenMassFilmLaw(sample_coefficients, 1.)};
    const EqmomImplicitFilm half{7, .75, FrozenMassFilmLaw(sample_coefficients, 1.)};
    FilmCoefficientReuse reuse;
    ASSERT_TRUE(reuse.begin(full));

    film_calls = 0;
    EqmomSecondaryPoint sample{};
    sample.physical_mass_kg = 1.;
    constexpr std::size_t filled = 2048;
    for (std::size_t i = 0; i < filled; ++i)
    {
        EXPECT_EQ(reuse.values(full, sample, 0).coefficient_m_per_s, sample.physical_mass_kg);
        sample.physical_mass_kg = std::nextafter(sample.physical_mass_kg, 2.);
    }
    const double adjacent_mass = sample.physical_mass_kg;
    const double last_mass = std::nextafter(adjacent_mass, 1.);
    EXPECT_EQ(reuse.values(full, sample, 0).coefficient_m_per_s, adjacent_mass);
    EXPECT_EQ(film_calls, filled + 1);

    ASSERT_TRUE(reuse.begin(half));
    sample.physical_mass_kg = last_mass;
    EXPECT_EQ(reuse.values(half, sample, 0).coefficient_m_per_s, last_mass);
    EXPECT_EQ(film_calls, filled + 1);
    EXPECT_EQ(reuse.values(half, sample, 1).transfer_area_m2, 2.);
    EXPECT_EQ(film_calls, filled + 2);
    sample.physical_mass_kg = adjacent_mass;
    EXPECT_EQ(reuse.values(half, sample, 0).coefficient_m_per_s, adjacent_mass);
    EXPECT_EQ(film_calls, filled + 3);
}

TEST(EqmomFilmCoefficientReuseTest, RequiresMatchingFrozenEnvironmentAndSpecies)
{
    using eqmom_event_detail::FilmCoefficientReuse;
    using eqmom_source_detail::FrozenMassFilmLaw;
    const EqmomImplicitFilm full{7, 1., FrozenMassFilmLaw(sample_coefficients, 0.)};
    const EqmomImplicitFilm new_law{7, 1., FrozenMassFilmLaw(sample_coefficients, -0.)};
    const EqmomImplicitFilm new_species{8, 1., FrozenMassFilmLaw(sample_coefficients, 0.)};
    for (const auto& half : {new_law, new_species})
    {
        FilmCoefficientReuse reuse;
        ASSERT_TRUE(reuse.begin(full));
        EqmomSecondaryPoint sample{};
        sample.physical_mass_kg = 1.;
        EXPECT_EQ(reuse.values(full, sample, 0).coefficient_m_per_s, 1.);
        EXPECT_FALSE(reuse.begin(half));
    }
}
} // namespace
} // namespace SimpleFluid::Reacting
