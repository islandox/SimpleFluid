#include "equations/EqmomPopulationEvents.hh"

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
struct ScalingPhase
{
    enum class Role
    {
        DispersedGas
    } role = Role::DispersedGas;
    std::string identity = "scaling";
};

constexpr SpeciesId film_species = 7;

EqmomPopulationSchema scaling_family(double lower_root_fraction)
{
    const auto catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
        {film_species, "A", 1., {{"A", 1}}, {SpeciesPhase::Dispersed, SpeciesPhase::Dissolved}}});
    constexpr auto cubic = EqmomCoordinateKind::CubeRootPhysicalMass;
    constexpr EqmomSegmentSpec beta{0., 1., EqmomKernelKind::Beta, 2, 4, 0, cubic};
    constexpr EqmomSegmentSpec gamma{
        1., std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 2, 4, 1, cubic};
    return {catalog, catalog->fingerprint(), "scaling", ScalingPhase{}, 1., {{film_species, 1.}},
        make_eqmom_overlapping_segments(beta, gamma, lower_root_fraction)};
}

struct ScalingState
{
    CellSpeciesState species;
    EqmomPopulationState population;
};

ScalingState beta_donor(const EqmomPopulationSchema& schema)
{
    // Beta(1,2) in root mass has density 2(1-u), so each raw moment is 2/[(k+1)(k+2)].
    EqmomExpandedMoments moments{std::vector<double>(schema.total_moment_width())};
    auto beta = moments.segment(schema, 0);
    for (std::size_t k = 0; k < beta.size(); ++k)
        beta[k] = 2. / static_cast<double>((k + 1) * (k + 2));
    const std::array native{beta[3]};
    CellSpeciesState species(schema.catalog());
    species.dispersedPopulations = {{schema.population(), {native.front()}}};
    species.set_amount(schema.catalog(), film_species, SpeciesPhase::Dissolved, 64.);
    return {std::move(species), {1., eqmom_pack_moments(schema, 1., native, moments)}};
}

EqmomPopulationAdvance constant_kg_growth(
    const EqmomPopulationSchema& schema, const ScalingState& state, double delta_kg, double dt)
{
    const double dissolved = state.species.amount(schema.catalog(), film_species, SpeciesPhase::Dissolved);
    EqmomEventBatch batch;
    batch.family_fingerprint = schema.fingerprint();
    batch.duration_s = dt;
    // Total count, molar mass, and liquid volume are one. The final dissolved stock is dissolved - delta_kg.
    batch.film = EqmomImplicitFilm{film_species, 1., [=](const EqmomSecondaryPoint&, std::uint32_t)
        { return EqmomFilmValues{1. / dt, 1., dissolved - 2 * delta_kg}; }};
    return advance_eqmom_population(schema, state.species, state.population, batch);
}

TEST(EqmomOverlapTest, HardCutSecondaryRuleMissesAnalyticBetaTail)
{
    const auto hard_cut = scaling_family(1.);
    const auto overlap = scaling_family(.75);
    constexpr std::array tail_widths{0x1p-6, 0x1p-7};
    std::array<double, tail_widths.size()> deltas{}, hard_reference_count{}, overlap_count{};
    for (std::size_t scale = 0; scale < tail_widths.size(); ++scale)
    {
        const double width = tail_widths[scale], preimage = 1. - width;
        const double delta = 1. - preimage * preimage * preimage;
        // In t=1-u, the final kg integral is the integral of 2t[(1-t)^3+delta] on [0,width].
        const double reference_count = width * width;
        const double reference_kg = reference_count * ((1. + delta) + width * (-2. + width * (1.5 - .4 * width)));
        EXPECT_GT(reference_kg, reference_count);
        EXPECT_LT(reference_kg, (1. + delta) * reference_count);
        deltas[scale] = delta;
        hard_reference_count[scale] = reference_count;
        RecordProperty("hard_reference_count_" + std::to_string(scale), ::testing::PrintToString(reference_count));
        RecordProperty("hard_reference_kg_" + std::to_string(scale), ::testing::PrintToString(reference_kg));

        for (const unsigned substeps : {1, 2, 4, 8, 16})
        {
            SCOPED_TRACE(width);
            SCOPED_TRACE(substeps);
            auto state = beta_donor(hard_cut);
            const double increment = delta / substeps;
            for (unsigned step = 0; step < substeps; ++step)
            {
                SCOPED_TRACE(step);
                const auto& native = state.species.dispersedPopulations.front().amounts;
                const auto moments =
                    eqmom_unpack_moments(hard_cut, state.population.number, native, state.population.shape);
                const auto inversion = invert_eqmom_moments(hard_cut, moments);
                ASSERT_TRUE(inversion.valid());
                const auto rule = build_eqmom_quadrature(hard_cut, moments, inversion);
                ASSERT_FALSE(rule.segment(0).empty());
                for (const auto& point : rule.segment(0))
                    EXPECT_LT(point.physical_mass_kg + increment, 1.);
                const auto trial = constant_kg_growth(hard_cut, state, increment, 1. / substeps);
                ASSERT_TRUE(trial.accepted()) << trial.diagnostic;
                ASSERT_EQ(trial.crossings.size(), 1u);
                EXPECT_EQ(trial.crossings.front().forward_count, 0.);
                EXPECT_EQ(trial.crossings.front().scaled_moments[1], 0.);
                EXPECT_TRUE(trial.endpoint->quadrature.segment(1).empty());
                state = {trial.endpoint->species, trial.endpoint->population};
            }
            EXPECT_NEAR(state.species.dispersedPopulations.front().amounts.front(), .1 + delta, 5e-12 * delta);
        }

        const auto smooth = constant_kg_growth(overlap, beta_donor(overlap), delta, 1.);
        ASSERT_TRUE(smooth.accepted()) << smooth.diagnostic;
        ASSERT_EQ(smooth.crossings.size(), 1u);
        const auto& join = smooth.crossings.front();
        ASSERT_EQ(join.left_incidence.size(), 1u);
        // The initial interval [13/16,7/8] contains 5/256 bubbles. Its Hermite-weight derivative is
        // at least 9/8 in the normalized overlap coordinate along these trajectories, and the root
        // shift is at least delta/3. The band width is 1/4 and dividing by survival increases the transfer.
        const double overlap_lower_bound = (5. / 256.) * 1.5 * delta;
        EXPECT_GT(join.forward_count, overlap_lower_bound);
        EXPECT_GT(join.left_incidence.front(), join.forward_count * .421875);
        EXPECT_NEAR(
            smooth.endpoint->moments.segment(overlap, 1).front(), join.forward_count, 2e-9 * join.forward_count);
        overlap_count[scale] = join.forward_count;
        RecordProperty("overlap_transfer_count_" + std::to_string(scale), ::testing::PrintToString(join.forward_count));
        RecordProperty(
            "overlap_transfer_kg_" + std::to_string(scale), ::testing::PrintToString(join.left_incidence[0]));
    }
    const double shift_ratio = deltas[0] / deltas[1];
    const double analytic_exponent =
        std::log(hard_reference_count[0] / hard_reference_count[1]) / std::log(shift_ratio);
    const double overlap_exponent = std::log(overlap_count[0] / overlap_count[1]) / std::log(shift_ratio);
    EXPECT_NEAR(analytic_exponent, 2., .03);
    EXPECT_NEAR(overlap_exponent, 1., .15);
    RecordProperty("analytic_hard_cut_count_exponent", ::testing::PrintToString(analytic_exponent));
    RecordProperty("overlap_count_exponent", ::testing::PrintToString(overlap_exponent));
}
} // namespace
} // namespace SimpleFluid::Reacting
