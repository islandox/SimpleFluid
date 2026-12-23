/** @file EqmomFilmCoefficientReuseTests.cc
 * @brief Exact frozen-law identity and bounded lookup tests.
 */
#include "MoM/details/EqmomPopulationFilmSolve.hh"

#include <gtest/gtest.h>

#include <array>
#include <bit>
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

TEST(EqmomFilmCoefficientReuseTest, EnclosureDoesNotChangeExactMassCacheIdentity)
{
    using eqmom_source_detail::FrozenMassFilmLaw;
    static_assert(sizeof(FrozenMassFilmLaw) == sizeof(std::shared_ptr<const void>));
    const FrozenMassFilmLaw plain(sample_coefficients, .25);
    const auto bounded = plain.with_enclosure([](double lo, double hi, std::uint32_t tag)
        { return FrozenMassFilmLaw::Bounds{sample_coefficients(lo, tag, .25), sample_coefficients(hi, tag, .25)}; });
    const EqmomImplicitFilm first{7, 1., bounded}, second{7, .75, plain};
    eqmom_event_detail::FilmCoefficientReuse cache;
    ASSERT_TRUE(cache.begin(first));
    EqmomSecondaryPoint p{};
    p.physical_mass_kg = 1.;
    film_calls = 0;
    EXPECT_EQ(cache.values(first, p, 0).coefficient_m_per_s, 1.);
    ASSERT_TRUE(cache.begin(second));
    EXPECT_EQ(cache.values(second, p, 0).coefficient_m_per_s, 1.);
    EXPECT_EQ(film_calls, 1u);
    EXPECT_FALSE(bounded.matches(FrozenMassFilmLaw(sample_coefficients, .5)));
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
    // The newest full-trial key survives even if its bucket was already full.
    EXPECT_EQ(film_calls, filled + 2);
    sample.physical_mass_kg = std::nextafter(adjacent_mass, 2.);
    EXPECT_EQ(reuse.values(half, sample, 0).coefficient_m_per_s, sample.physical_mass_kg);
    EXPECT_EQ(film_calls, filled + 3);
    // Comparison-only lookups never insert misses from the second trial.
    EXPECT_EQ(reuse.values(half, sample, 0).coefficient_m_per_s, sample.physical_mass_kg);
    EXPECT_EQ(film_calls, filled + 4);
}

TEST(EqmomFilmCoefficientReuseTest, WindowReuseSurvivesThreeTrialsAndReplacesOnlyTheOldestCollidingKey)
{
    using eqmom_source_detail::FrozenMassFilmLaw;
    const EqmomImplicitFilm law{7, 1., FrozenMassFilmLaw(sample_coefficients, .25)};
    eqmom_event_detail::FilmCoefficientReuse reuse(true);
    ASSERT_TRUE(reuse.begin(law));

    // Exercise a four-way bucket with distinct representable masses. Their
    // identical low hash bits must never substitute one coefficient for another.
    std::array<double, 5> masses{};
    std::size_t n = 0;
    const auto first = std::bit_cast<std::uint64_t>(1.);
    for (auto bits = first; bits < first + 100000 && n < masses.size(); ++bits)
    {
        auto hash = bits ^ (bits >> 33);
        hash *= 0xff51afd7ed558ccdULL;
        if (((hash ^ (hash >> 33)) & 4095) == 0)
            masses[n++] = std::bit_cast<double>(bits);
    }
    ASSERT_EQ(n, masses.size());
    film_calls = 0;
    const auto sample = [&](std::size_t i)
    {
        EqmomSecondaryPoint point{};
        point.physical_mass_kg = masses[i];
        EXPECT_EQ(reuse.values(law, point, 0).coefficient_m_per_s, masses[i]);
    };
    for (std::size_t i = 0; i < 4; ++i)
        sample(i);
    EXPECT_EQ(film_calls, 4u);
    ASSERT_TRUE(reuse.begin(law));
    sample(0);
    EXPECT_EQ(film_calls, 4u);
    sample(4);
    EXPECT_EQ(film_calls, 5u);
    ASSERT_TRUE(reuse.begin(law));
    for (std::size_t i = 1; i < 5; ++i)
        sample(i);
    EXPECT_EQ(film_calls, 5u);
    sample(0);
    EXPECT_EQ(film_calls, 6u);

    const EqmomImplicitFilm changed{7, 1., FrozenMassFilmLaw(sample_coefficients, .5)};
    EXPECT_FALSE(reuse.begin(changed));
    ASSERT_TRUE(reuse.begin(law));
    sample(0);
    EXPECT_EQ(film_calls, 7u);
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
