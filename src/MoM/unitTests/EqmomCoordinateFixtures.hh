#pragma once

#include "MoM/EqmomPopulationEvents.hh"
#include "equations/ReactingGasProperties.hh"
#include "equations/details/EqmomRigidFilmBounds.hh"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace SimpleFluid::Reacting::eqmom_test
{
inline EqmomPopulationSchema with_coordinates(const EqmomPopulationSchema& base,
    std::span<const EqmomCoordinateKind> coordinates, std::optional<EqmomClosureVersions> versions = std::nullopt)
{
    struct Phase
    {
        enum class Role
        {
            DispersedGas
        };
        Role role = Role::DispersedGas;
        std::string_view identity;
    };
    std::vector<EqmomSegmentSpec> specs(base.segments().begin(), base.segments().end());
    if (coordinates.size() != specs.size())
        throw std::invalid_argument("Fixture coordinate count differs from the segment count.");
    for (std::size_t r = 0; r < specs.size(); ++r)
        specs[r].coordinate = coordinates[r];
    std::vector<EqmomMassFraction> fractions;
    for (std::size_t s = 0; s < base.mass_fractions().size(); ++s)
        fractions.push_back({base.catalog().species()[s].id, base.mass_fractions()[s]});
    return {std::make_shared<const SpeciesCatalog>(base.catalog()), base.catalog_fingerprint(), base.population(),
        Phase{Phase::Role::DispersedGas, base.population()}, base.mass_scale_kg(), std::move(fractions),
        std::move(specs), base.lower_boundary_policy(), base.upper_boundary_policy(),
        versions.value_or(base.closure_versions())};
}

inline EqmomPopulationSchema annular_source_schema()
{
    struct GasRole
    {
        enum class Role
        {
            DispersedGas
        } role = Role::DispersedGas;
        std::string identity = "bubbles";
    };

    const auto catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
        {7, "H2", .002, {{"H", 2}}, {SpeciesPhase::Dissolved, SpeciesPhase::Dispersed}}});
    constexpr double lower = 1.8667888253607224e-22, split = 4.4078864244546934e-14;
    constexpr auto cube = EqmomCoordinateKind::CubeRootPhysicalMass;
    return {catalog, catalog->fingerprint(), "bubbles", GasRole{}, 2.1411969704311708e-21, {{7, 1.}},
        {{lower, split, EqmomKernelKind::Beta, 2, 4, 0, cube},
            {split, std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 2, 4, 0, cube}},
        EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::Unbounded,
        {.inversion = EqmomInversionVersion::StrictCentered}};
}

// Keep the singular two-kernel donor used by the frozen cell 24421 film and thermal oracles.
// StrictCentered now selects a smooth three-kernel density for the same five raw orders.
inline EqmomPopulationSchema annular_frozen_source_schema()
{
    constexpr auto cube = EqmomCoordinateKind::CubeRootPhysicalMass;
    return with_coordinates(annular_source_schema(), std::array{cube, cube},
        EqmomClosureVersions{.inversion = EqmomInversionVersion::LegacyContinuation});
}

struct CaseFilmCell
{
    std::array<double, 5> moments;
    double gas_moles, dissolved_moles, start_s, liquid_volume, bulk_volume;
    double temperature, tension, diffusivity;
};

constexpr CaseFilmCell step10_cell24420{
    {16925095150.219479, 35562916.611163676, 86168.876583120276, 236.97773400716682, .7411198845625353},
    2.2110369169724574e-08, 1.1672479627067517e-05, .022343750000000002, 5.5413411358366795e-7, 5.5416976649784165e-7,
    328.23021853481566, .071568475338998974, 9.2772623651617402e-09};
constexpr CaseFilmCell step11_cell24421{
    {11988217459.369318, 80708572.975836486, 585165.236212736, 4476.0607363849058, 36.018157837789573},
    1.7563154854486969e-07, 1.1548680896268904e-05, .022409375000000002, 5.5307086739056725e-7, 5.5420367348708313e-7,
    328.3656068667305, .071551505327311249, 9.2998997452267982e-09};

struct CaseFilmTrial
{
    const char* name;
    const CaseFilmCell& cell;
    double duration_s, coefficient_factor;
};

// The captures contain stocks, moments, volumes and times. Reconstruct the local law
// at the step-mean temperature and 105 kPa, scaling transfer to match the recorded exit cut.
constexpr std::array annular_film_trials{
    CaseFilmTrial{"step 10 cell 24420", step10_cell24420, 3.9062499999908962e-7, 1.0595501417125763},
    CaseFilmTrial{"step 11 cell 24421 thin", step11_cell24421, 2.4414062500810463e-8, 1.0625239831050444},
    CaseFilmTrial{"step 11 cell 24421 wide", step11_cell24421, 3.1249999999996558e-6, 1.0459106726161658}};

inline EqmomFilmValues rigid_sample(double kg, std::uint32_t, double diffusivity, double density, double viscosity,
    double temperature, double pressure, double tension, double factor)
{
    constexpr double gas_constant = 8.31446261815324, molar_mass = .002, pi = std::numbers::pi;
    const double moles = kg / molar_mass;
    const double rhs = moles * gas_constant * temperature / (4 * pi / 3);
    const double upper = std::min(std::cbrt(rhs / pressure), std::sqrt(rhs / (2 * tension)));
    const auto radius = BubbleGasPhysics::solve_bubble_radius(
        moles, pressure, tension, gas_constant, temperature, .5 * upper, 2 * upper);
    if (!radius.converged)
        throw std::runtime_error("Captured film fixture capillary solve failed.");
    const double r = radius.radius, q = pressure + 2 * tension / r;
    const auto slip = BubbleGasPhysics::celata2007_bubble_rise_velocity(
        r, density, q * molar_mass / (gas_constant * temperature), viscosity, tension, 9.81);
    if (!slip.converged)
        throw std::runtime_error("Captured film fixture Celata solve failed.");
    const auto transfer = BubbleGasPhysics::bubble_mass_transfer(
        BubbleMassTransferMode::FengMichaelidesRigid, diffusivity, r, density, viscosity, slip.velocity);
    return {factor * transfer.coefficient, 4 * pi * r * r, 1e-5 * q};
}

inline eqmom_source_detail::FrozenMassFilmLaw rigid_law(double diffusivity, double density, double viscosity,
    double temperature, double pressure, double tension, double factor = 1.)
{
    using namespace eqmom_source_detail;
    return FrozenMassFilmLaw(rigid_sample, diffusivity, density, viscosity, temperature, pressure, tension, factor)
        .with_enclosure(RigidFilmBounds{diffusivity, density, viscosity, .002, temperature, pressure, tension, 1e-5,
            density, viscosity, 9.81, 1e-10, factor});
}

inline EqmomPopulationAdvance advance_annular_film(const EqmomPopulationSchema& schema, const CaseFilmTrial& trial)
{
    const auto& cell = trial.cell;
    EqmomExpandedMoments moments;
    moments.moments.resize(schema.total_moment_width());
    std::ranges::copy(cell.moments, moments.moments.begin());
    const double number = cell.moments.front();
    const EqmomPopulationState state{number, eqmom_pack_moments(schema, number, std::array{cell.gas_moles}, moments)};
    CellSpeciesState stocks(schema.catalog());
    stocks.dispersedPopulations = {{schema.population(), {cell.gas_moles}}};
    stocks.set_amount(schema.catalog(), 7, SpeciesPhase::Dissolved, cell.dissolved_moles);

    EqmomEventBatch batch;
    batch.family_fingerprint = schema.fingerprint();
    batch.start_time_s = cell.start_s;
    batch.duration_s = trial.duration_s;
    batch.bulk_volume_m3 = cell.bulk_volume;
    batch.lower_outlet = EqmomPhaseExchange::Dissolved;
    const double rho = 1534.3103152825379 * (1 - 2.1e-4 * (cell.temperature - 298.15));
    batch.film = EqmomImplicitFilm{7, cell.liquid_volume,
        rigid_law(cell.diffusivity, rho, 1e-3, cell.temperature, 105000., cell.tension, trial.coefficient_factor)};
    return advance_eqmom_population(schema, stocks, state, batch);
}
} // namespace SimpleFluid::Reacting::eqmom_test
