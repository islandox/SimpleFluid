#include "equations/BoussinesqEqmomOptions.hh"
#include "equations/BubblePopulationKinetics.hh"
#include "equations/ReactingGasModel.hh"
#include "equations/SpeciesBubbleProcesses.hh"
#include "solvers/LowMachMixtureSolver.hh"
#include "geometry/MeshHandle.hh"
#include "geometry/MeshReorderingFactory.hh"
#include "geometry/PlanarALEMeshMotion.hh"
#include "geometry/unitTests/test_mesh_helpers.hh"
#include "solvers/ReactingGasTransportDriver.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_CommHelpers.hpp>
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <numbers>

namespace
{
namespace S = SimpleFluid;
namespace R = S::Reacting;
namespace B = S::BubbleGasPhysics;
using Pack = S::DefaultTpetraTypes;
using Mesh = S::MeshHandle<Pack>;
using Model = S::ReactingGasModel<Pack, Mesh>;
using Field = Model::field_type;
using Velocity = Model::velocity_field_type;
using Flux = Model::face_flux_field_type;
constexpr R::SpeciesId donor = 11, liquidProduct = 22, gasOne = 51, gasTwo = 73;
constexpr double gasConstant = 8.31446261815324;
testing::Environment* const environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);

std::shared_ptr<const R::SpeciesCatalog> schema()
{
    using P = R::SpeciesPhase;
    return std::make_shared<const R::SpeciesCatalog>(
        std::vector<R::SpeciesDefinition>{{donor, "manufactured donor", .010, {{"X", 5}}, {P::Liquid}},
            {liquidProduct, "manufactured liquid product", .004, {{"X", 2}}, {P::Liquid}},
            {gasOne, "ordinary gas one", .002, {{"X", 1}}, {P::Dissolved, P::Dispersed, P::Resolved}},
            {gasTwo, "ordinary gas two", .004, {{"X", 2}}, {P::Dissolved, P::Dispersed, P::Resolved}}},
        5);
}

S::ReactingGasOptions options()
{
    using P = R::SpeciesPhase;
    auto catalog = schema();
    S::ReactingGasOptions result;
    result.mode = S::ReactingGasMode::Species;
    result.reference_pressure = 100000.;
    result.surface_tension = 0.;
    result.min_radius = 1e-9;
    result.max_radius = .1;
    result.solution_transport = S::ReactingTransportMode::Advective;
    result.mass_transfer_mode = S::BubbleMassTransferMode::SphericalDiffusion;
    result.reaction_mechanism = std::make_shared<const R::ReactionMechanism>(
        catalog, std::vector<R::ReactionDefinition>{{8, "A to B plus G1 plus G2",
                     {{donor, P::Liquid, -1}, {liquidProduct, P::Liquid, 1}, {gasOne, P::Dissolved, 1},
                         {gasTwo, P::Dissolved, 1}},
                     100.}});
    const R::ThermodynamicBounds bounds{250., 600., 10000., 2000000.};
    result.gas_thermodynamics =
        R::make_ideal_gas_mixture(catalog, {{20., 300., 0.}, {20., 300., 0.}, {20., 300., 0.}, {25., 300., 0.}}, bounds,
            R::EnergyConvention::SensibleEnergy);
    result.liquid_thermodynamics = R::make_linear_compressible_mixture_liquid(
        catalog, bounds, [](std::span<const double>)
        { return R::LinearCompressibleMixtureLiquid{300., 100000., 1000., 4200., 0., 1e-9, 0., .001, .6}; },
        R::EnergyConvention::SensibleEnergy);
    for (const auto id : {gasOne, gasTwo})
    {
        S::ReactingSpeciesProperties property;
        property.species = id;
        property.carried_molar_enthalpy = [id](const auto&, auto, auto) { return id == gasOne ? 100. : 200.; };
        result.species_properties.push_back(std::move(property));
    }
    return result;
}

std::shared_ptr<Mesh> mesh(std::size_t cells = 4)
{
    std::vector<double> edges(cells + 1);
    for (std::size_t i = 0; i <= cells; ++i)
        edges[i] = static_cast<double>(i) / cells;
    auto geometry = std::make_shared<Mesh::Cartesian>(S::Vec3D<S::ArrReal>{{{0., 1.}, {0., 1.}, edges}});
    Mesh::DistributionOptions distribution;
    distribution.allow_empty_partitions = true;
    return std::make_shared<Mesh>(std::move(geometry), distribution);
}

S::BoussinesqModelOptions material_options()
{
    S::BoussinesqModelOptions result;
    result.reference_density = result.density = 1000.;
    result.specific_heat_capacity = 4200.;
    result.dynamic_viscosity = .001;
    result.thermal_conductivity = .6;
    return result;
}

struct Fixture
{
    std::shared_ptr<Mesh> grid;
    S::ReactingGasOptions settings;
    Model model;
    S::ReactingGasTransportDriver<Pack, Mesh> driver{model};
    Field temperature, pressure;
    Velocity velocity;
    Flux flux;
    S::MaterialPropertyFields<Pack, Mesh> material;
    explicit Fixture(S::ReactingGasOptions selected = options(), std::size_t cells = 4)
        : grid(mesh(cells)), settings(std::move(selected)), model(grid, settings), temperature(grid, 300., "T"),
          pressure(grid, 0., "p"), velocity(grid, S::vec3<double>{}, "U"), flux(grid, 0., "phi"),
          material(grid, material_options(), S::TimeStepperOptions{})
    {
    }
    std::vector<R::CellSpeciesState> initial(double g1 = 0., double g2 = 0., bool gas = false) const
    {
        const auto& catalog = settings.reaction_mechanism->catalog();
        std::vector<R::CellSpeciesState> result;
        for (std::size_t owned = 0; owned < grid->num_owned_cells(); ++owned)
        {
            const double volume = grid->cell_volume(static_cast<Pack::local_ordinal_type>(owned));
            R::CellSpeciesState state(catalog);
            state.dispersedPopulations = {{"micro", std::vector<double>(4)}, {"large", std::vector<double>(4)}};
            const double gasVolume = gas ? (g1 + g2) * volume * gasConstant * 300. / 100000. : 0.;
            const double dissolvedMass = gas ? 0. : (g1 * .002 + g2 * .004) * volume;
            state.set_amount(
                catalog, donor, R::SpeciesPhase::Liquid, (1000. * (volume - gasVolume) - dissolvedMass) / .010);
            state.set_amount(catalog, gasOne, gas ? R::SpeciesPhase::Dispersed : R::SpeciesPhase::Dissolved,
                g1 * volume, gas ? "micro" : "");
            state.set_amount(catalog, gasTwo, gas ? R::SpeciesPhase::Dispersed : R::SpeciesPhase::Dissolved,
                g2 * volume, gas ? "micro" : "");
            result.push_back(std::move(state));
        }
        return result;
    }
    void initialize(const std::vector<R::CellSpeciesState>& states, bool gas = false)
    {
        std::vector<std::vector<double>> numbers;
        for (std::size_t owned = 0; owned < states.size(); ++owned)
            numbers.push_back({gas ? 1e6 * grid->cell_volume(static_cast<Pack::local_ordinal_type>(owned)) : 0., 0.});
        model.initialize_species(states, numbers);
        model.initialize_state(0., temperature, pressure, velocity, material);
    }
    void advance(double dt = .01) { driver.advance(dt, dt, temperature, pressure, velocity, flux, material); }
    double sum(double local) const
    {
        double result = 0.;
        Teuchos::reduceAll(*grid->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local, &result);
        return result;
    }
};

struct CountedSpeciesFields
{
    struct field_type
    {
        const Field& field;
        std::size_t& acquisitions;

        auto owned_read_view() const
        {
            ++acquisitions;
            return field.owned_read_view();
        }
    };

    const Model& model;
    mutable std::size_t acquisitions = 0;

    const S::ReactingGasOptions& options() const { return model.options(); }
    field_type species_field(R::SpeciesId species, R::SpeciesPhase phase, std::string_view population = {}) const
    {
        return {model.species_field(species, phase, population), acquisitions};
    }
    field_type population_number_field(std::string_view population) const
    {
        return {model.population_number_field(population), acquisitions};
    }
};

void check_owned_species_sweep(const std::shared_ptr<const Mesh>& grid)
{
    using P = R::SpeciesPhase;
    auto selected = options();
    Model model(grid, selected);
    Field temperature(grid, 300., "T"), pressure(grid, 0., "p");
    Velocity velocity(grid, S::vec3<double>{}, "U");
    S::MaterialPropertyFields<Pack, Mesh> material(grid, material_options(), S::TimeStepperOptions{});
    const auto& catalog = selected.reaction_mechanism->catalog();
    const auto owned_cells = grid->num_owned_cells();
    std::vector<R::CellSpeciesState> initial;
    std::vector<std::vector<double>> numbers;
    double local_liquid_mass = 0;
    const auto sample = [&](Pack::local_ordinal_type cell)
    { return std::ldexp(1. + grid->cell_centroid(cell).x + grid->cell_centroid(cell).z, -12); };
    for (std::size_t owned = 0; owned < owned_cells; ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        const double volume = grid->cell_volume(cell);
        const double amount = sample(cell) * volume;
        auto& state = initial.emplace_back(catalog);
        state.dispersedPopulations = {{"micro", std::vector<double>(4)}, {"large", std::vector<double>(4)}};
        state.set_amount(catalog, donor, P::Liquid, 90000. * volume);
        state.set_amount(catalog, liquidProduct, P::Liquid, 2. * amount);
        state.set_amount(catalog, gasOne, P::Dissolved, 3. * amount);
        state.set_amount(catalog, gasTwo, P::Resolved, 5. * amount);
        state.set_amount(catalog, gasTwo, P::Dispersed, 7. * amount, "micro");
        state.set_amount(catalog, gasOne, P::Dispersed, 11. * amount, "large");
        numbers.push_back({32. * volume, 128. * volume});
        local_liquid_mass += 900. * volume + .004 * (2. * amount) + .002 * (3. * amount);
    }
    model.initialize_species(initial, numbers);
    model.initialize_state(0., temperature, pressure, velocity, material);
    const auto checkpoint = model.snapshot();
    const auto check_sweep = [&]
    {
        const CountedSpeciesFields counted{model};
        const S::reacting_species_detail::OwnedSpeciesReadView species(counted, owned_cells);
        const S::reacting_species_detail::OwnedPopulationNumberReadView population_numbers(counted, owned_cells);
        const auto fields = catalog.species().size() * (4U + selected.population_ids.size()) +
                            selected.population_ids.size();
        const auto expected_acquisitions = owned_cells == 0 ? 0U : fields;
        EXPECT_EQ(counted.acquisitions, expected_acquisitions);
        for (std::size_t owned = 0; owned < owned_cells; ++owned)
        {
            const auto cell = static_cast<Pack::local_ordinal_type>(owned);
            const double volume = grid->cell_volume(cell);
            const auto state = species.state(owned, volume);
            EXPECT_EQ(state.amounts, initial[owned].amounts);
            EXPECT_EQ(state.amounts, model.cell_species_state(cell).amounts);
            const auto counts = population_numbers.numbers(owned, volume);
            for (std::size_t p = 0; p < selected.population_ids.size(); ++p)
            {
                EXPECT_EQ(counts[p].population, selected.population_ids[p]);
                EXPECT_EQ(counts[p].number, numbers[owned][p]);
                EXPECT_EQ(state.dispersedPopulations[p].id, selected.population_ids[p]);
                EXPECT_EQ(state.dispersedPopulations[p].amounts, initial[owned].dispersedPopulations[p].amounts);
            }
            EXPECT_EQ(species.state(owned, 2. * volume).amount(catalog, gasOne, P::Dissolved),
                2. * initial[owned].amount(catalog, gasOne, P::Dissolved));
        }
        EXPECT_EQ(counted.acquisitions, expected_acquisitions);
        EXPECT_THROW(species.state(owned_cells, 1.), std::invalid_argument);
    };
    check_sweep();

    const auto& dissolved = model.species_field(gasOne, P::Dissolved);
    for (std::size_t ghost = owned_cells; ghost < grid->num_local_cells(); ++ghost)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(ghost);
        EXPECT_EQ(dissolved.local_value(cell), 3. * sample(cell));
        EXPECT_THROW(model.cell_species_state(cell, grid->cell_volume(cell)), std::invalid_argument);
    }
    double liquid_mass = 0;
    Teuchos::reduceAll(*grid->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_liquid_mass, &liquid_mass);
    EXPECT_NEAR(model.evaluate_liquid_volume(selected.reference_pressure), liquid_mass / 1000.,
        1e-13 * liquid_mass / 1000.);
    const auto old_gas_volume = model.global_submerged_bubble_volume();
    model.set_absolute_pressure_offset(selected.reference_pressure + 50000.);
    EXPECT_LT(model.global_submerged_bubble_volume(), old_gas_volume);
    model.restore(checkpoint);
    EXPECT_EQ(model.global_submerged_bubble_volume(), old_gas_volume);
    check_sweep();
}

TEST(ReactingSpeciesModelTest, OwnedSpeciesSweepPreservesOwnersAndRollback)
{
    const auto comm = Tpetra::getDefaultComm();
    check_owned_species_sweep(mesh(2)); // Two owners, ghosts, and empty partitions with four ranks.
    if (comm->getSize() <= 2)
    {
        auto native = S::test::build_mesh<Pack>(S::test::make_two_hex_database());
        auto reordered = S::MeshReorderingFactory<Pack>::selected_cells_first(std::move(native),
            [](auto source, const auto&) { return source == 1; });
        if (comm->getSize() == 1)
            EXPECT_EQ(reordered.mesh->cell_geometry_global_id(0), 1);
        check_owned_species_sweep(reordered.mesh);
    }
}

TEST(ReactingSpeciesModelTest, EqmomDerivedVolumeUsesTheConfiguredCapillaryLawInBothSegments)
{
    using P = R::SpeciesPhase;
    using Flow = R::LowMachMixtureSolver;
    constexpr double temperature = 300., pressure = 100000., sigma = .07, number_density = 1e9;
    const auto sample_volume = [](double r) { return 4. * std::numbers::pi / 3. * r * r * r; };
    for (const auto mode : {S::SurfaceTensionMode::Constant, S::SurfaceTensionMode::External})
    {
        auto selected = options();
        auto catalog = schema();
        const double molar_mass = catalog->species()[catalog->index(gasOne)].molarMass;
        const auto moles_per_bubble = [&](double radius)
        { return sample_volume(radius) * (pressure + 2. * sigma / radius) / (gasConstant * temperature); };
        const double cut_mass = molar_mass * moles_per_bubble(1e-5);
        auto eqmom = std::make_shared<R::BoussinesqEqmomOptions>();
        eqmom->schema = std::make_shared<const R::EqmomPopulationSchema>(catalog, catalog->fingerprint(), "micro",
            Flow::PhaseRoleDescriptor{Flow::PhaseRole::DispersedGas, "micro"}, cut_mass,
            std::vector<R::EqmomMassFraction>{{donor, 0.}, {liquidProduct, 0.}, {gasOne, 1.}, {gasTwo, 0.}},
            std::vector<R::EqmomSegmentSpec>{{0., cut_mass, R::EqmomKernelKind::Beta, 1, 4},
                {cut_mass, std::numeric_limits<double>::infinity(), R::EqmomKernelKind::ShiftedGamma, 1, 4}});
        eqmom->events = [](const auto&, double, double, double) { return R::EqmomEventBatch{}; };
        eqmom->slip_speed = [](double, double, double) { return 0.; };
        selected.eqmom = std::move(eqmom);
        selected.population_ids = {"micro"};
        selected.free_surface_patches = {"zmax"};
        selected.surface_tension_mode = mode;
        selected.surface_tension = mode == S::SurfaceTensionMode::Constant ? sigma : 0.;
        selected.surface_tension_correlation = [](double t) { return sigma * t / temperature; };
        Fixture fixture(selected, 2);
        auto states = fixture.initial();
        std::vector<std::vector<double>> counts;
        std::vector<double> expected;
        for (std::size_t c = 0; c < states.size(); ++c)
        {
            const auto cell = static_cast<Pack::local_ordinal_type>(c);
            const bool beta = fixture.grid->cell_centroid(cell).z < .5;
            const double radius = beta ? 2e-6 : 3e-5;
            const double number = number_density * fixture.grid->cell_volume(cell);
            counts.push_back({number});
            states[c].dispersedPopulations.resize(1);
            states[c].set_amount(*catalog, gasOne, P::Dispersed, number * moles_per_bubble(radius), "micro");
            expected.push_back(number_density * sample_volume(radius));
        }
        fixture.model.initialize_species(states, counts);
        fixture.model.initialize_state(0., fixture.temperature, fixture.pressure, fixture.velocity, fixture.material);
        double local_volume = 0.;
        for (std::size_t c = 0; c < states.size(); ++c)
        {
            const auto cell = static_cast<Pack::local_ordinal_type>(c);
            EXPECT_NEAR(fixture.model.raw_bubble_volume_fraction().value(cell), expected[c], 1e-12 * expected[c]);
            local_volume += expected[c] * fixture.grid->cell_volume(cell);
        }
        const double global_volume = fixture.sum(local_volume);
        EXPECT_NEAR(fixture.model.evaluate_submerged_bubble_volume(selected.reference_pressure), global_volume,
            1e-12 * global_volume);
    }
}

TEST(ReactingSpeciesModelTest, AdaptiveImplicitFilmApproachesAnalyticEquilibriumAndRollsBackExhaustedGrid)
{
    using P = R::SpeciesPhase;
    constexpr double initialDissolved = 1., initialMicro = .05, equilibrium = .25, rate = 10., dt = .1;
    const auto run = [&](double tolerance, int maxStages, bool reject)
    {
        auto selected = options();
        selected.population_substep_relative_tolerance = tolerance;
        selected.max_subcycles = maxStages;
        const B::SpeciesFilmLaw film{gasOne,
            [](const auto& context, const auto& bubble)
            {
                return rate * context.chemistry.environment.liquidVolume /
                       (4 * std::numbers::pi * bubble.radius * bubble.radius * bubble.number);
            },
            [](const auto& context, const auto&)
            {
                return equilibrium / context.chemistry.environment.liquidVolume;
            }};
        selected.population_process = B::make_implicit_film_transfer_process({{"micro", {film}}});
        Fixture fixture(selected, 1);
        auto initial = fixture.initial(initialMicro, 0., true);
        const auto& catalog = fixture.settings.reaction_mechanism->catalog();
        for (auto& state : initial)
            state.set_amount(catalog, gasOne, P::Dissolved, initialDissolved);
        fixture.initialize(initial, true);
        const auto receipt = fixture.model.species_event_receipt();
        if (reject)
            EXPECT_THROW(fixture.advance(dt), std::exception);
        else
            EXPECT_NO_THROW(fixture.advance(dt));
        double localError = 0.0;
        for (std::size_t owned = 0; owned < initial.size(); ++owned)
        {
            const auto cell = static_cast<Pack::local_ordinal_type>(owned);
            const auto state = fixture.model.cell_species_state(cell);
            const auto dissolved = state.amount(catalog, gasOne, P::Dissolved);
            const auto micro = state.amount(catalog, gasOne, P::Dispersed, "micro");
            EXPECT_NEAR(dissolved + micro, initialDissolved + initialMicro, 2e-15);
            EXPECT_DOUBLE_EQ(fixture.model.population_number_field("micro").value(cell), 1e6);
            if (reject)
            {
                EXPECT_EQ(fixture.model.species_event_receipt(), receipt);
                EXPECT_DOUBLE_EQ(dissolved, initialDissolved);
                EXPECT_DOUBLE_EQ(micro, initialMicro);
                continue;
            }
            const auto& ledger = fixture.model.population_ledgers()[owned];
            EXPECT_GT(ledger.substeps, 1u);
            EXPECT_GT(ledger.retries, 0u);
            EXPECT_GT(dissolved, equilibrium);
            const auto expected = equilibrium + (initialDissolved - equilibrium) *
                std::pow(1.0 + rate * dt / ledger.substeps, -static_cast<double>(ledger.substeps));
            EXPECT_NEAR(dissolved, expected, 2e-14);
            const auto exact = equilibrium + (initialDissolved - equilibrium) * std::exp(-rate * dt);
            localError = std::abs(dissolved - exact);
        }
        return fixture.sum(localError);
    };
    const auto coarse = run(.02, 64, false);
    const auto fine = run(.001, 64, false);
    EXPECT_LT(fine, coarse / 2);
    (void) run(.02, 1, true);
}

TEST(ReactingSpeciesModelTest, AdaptivePopulationRetriesProvisionalDomainFailure)
{
    auto selected = options();
    selected.population_substep_relative_tolerance = .01;
    selected.population_process = [](const B::MultispeciesPopulationContext& context, double duration)
    {
        if (context.chemistry.environment.time > 0.0 && duration > .03)
            throw std::domain_error("Provisional stage outside the supplied law's domain");
        return B::MultispeciesPopulationPacket{};
    };
    Fixture fixture(selected, 1);
    fixture.initialize(fixture.initial());
    ASSERT_NO_THROW(fixture.advance(.1));
    for (const auto& ledger : fixture.model.population_ledgers())
    {
        EXPECT_EQ(ledger.substeps, 4u);
        EXPECT_EQ(ledger.retries, 2u);
    }
}

TEST(ReactingSpeciesModelTest, FiniteDonorMultigasSourcesAreIndependentOfPrescribedHeatAndReplay)
{
    auto selected = options();
    selected.species_source = [](const R::ReactionContext& context, double)
    {
        R::ReactionSourceInput source;
        source.integratedExtents = {{8, .25 * context.environment.bulkVolume}};
        source.heat.integratedEnergy = -2. * context.environment.bulkVolume;
        return source;
    };
    Fixture fixture(selected);
    fixture.initialize(fixture.initial());
    const auto checkpoint = fixture.model.snapshot();
    fixture.advance(2.);
    EXPECT_NEAR(fixture.model.global_species_moles(gasOne), .25, 1e-13);
    EXPECT_NEAR(fixture.model.global_species_moles(gasTwo), .25, 1e-13);
    EXPECT_NEAR(fixture.model.global_species_moles(liquidProduct), .25, 1e-13);
    EXPECT_NEAR(fixture.model.global_species_moles(donor), 99999.75, 1e-9);
    std::vector<std::vector<double>> first;
    for (std::size_t owned = 0; owned < fixture.grid->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        EXPECT_NEAR(fixture.model.thermal_source().value(cell), 11.5, 1e-12);
        first.push_back(fixture.model.cell_species_state(cell).amounts);
    }
    fixture.model.restore(checkpoint);
    fixture.advance(2.);
    for (std::size_t owned = 0; owned < first.size(); ++owned)
        EXPECT_EQ(fixture.model.cell_species_state(static_cast<Pack::local_ordinal_type>(owned)).amounts, first[owned]);
}

TEST(ReactingSpeciesModelTest, MixedGasNucleationPairsEachSpeciesWithOnePhysicalNumberSource)
{
    auto selected = options();
    selected.species_source = [](const R::ReactionContext& context, double)
    {
        R::ReactionSourceInput source;
        source.integratedExtents = {{8, .02 * context.environment.bulkVolume}};
        return source;
    };
    selected.population_process = [](const B::MultispeciesPopulationContext& context, double)
    {
        B::MultispeciesPopulationPacket result;
        const auto volume = context.chemistry.environment.bulkVolume;
        for (const auto id : {gasOne, gasTwo})
            result.transfers.push_back(
                {id, R::SpeciesPhase::Dissolved, R::SpeciesPhase::Dispersed, {}, "micro", .01 * volume});
        result.numberEvents = {{"micro", 1e6 * volume, 0.}};
        return result;
    };
    Fixture fixture(selected);
    fixture.initialize(fixture.initial());
    fixture.advance();
    double volume = 0.;
    for (std::size_t owned = 0; owned < fixture.grid->num_owned_cells(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        const auto bulk = fixture.grid->cell_volume(cell);
        EXPECT_NEAR(fixture.model.species_field(gasOne, R::SpeciesPhase::Dispersed, "micro").value(cell), .01, 1e-14);
        EXPECT_NEAR(fixture.model.species_field(gasTwo, R::SpeciesPhase::Dissolved).value(cell), .01, 1e-14);
        EXPECT_NEAR(fixture.model.population_number_field("micro").value(cell), 1e6, 1e-7);
        volume += fixture.model.raw_bubble_volume_fraction().value(cell) * bulk;
    }
    EXPECT_NEAR(fixture.sum(volume), .02 * gasConstant * 300. / 100000., 1e-12);
}

TEST(ReactingSpeciesModelTest, SpeciesSpecificFugacityTransferGrowsOneGasAndDissolvesAnother)
{
    auto selected = options();
    selected.species_properties[0].diffusivity = 1e-8;
    selected.species_properties[0].henry_coefficient = 1e-6;
    selected.species_properties[1].diffusivity = 2e-8;
    selected.species_properties[1].henry_coefficient = 2e-6;
    Fixture fixture(selected);
    auto initial = fixture.initial(.01, .03, true);
    const auto& catalog = selected.reaction_mechanism->catalog();
    for (std::size_t owned = 0; owned < initial.size(); ++owned)
        initial[owned].set_amount(catalog, gasOne, R::SpeciesPhase::Dissolved,
            .1 * fixture.grid->cell_volume(static_cast<Pack::local_ordinal_type>(owned)));
    fixture.initialize(initial, true);
    fixture.advance(.01);
    EXPECT_NEAR(fixture.model.global_species_moles(gasOne), .11, 1e-12);
    EXPECT_NEAR(fixture.model.global_species_moles(gasTwo), .03, 1e-12);
    for (std::size_t owned = 0; owned < initial.size(); ++owned)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(owned);
        EXPECT_GT(fixture.model.species_field(gasOne, R::SpeciesPhase::Dispersed, "micro").value(cell), .01);
        EXPECT_LT(fixture.model.species_field(gasTwo, R::SpeciesPhase::Dispersed, "micro").value(cell), .03);
        EXPECT_GT(fixture.model.species_field(gasTwo, R::SpeciesPhase::Dissolved).value(cell), 0.);
    }
}

TEST(ReactingSpeciesModelTest, CelataFilmMatchesEquivalentPrescribedSlipAtEachSourceStage)
{
    for (const bool addGas : {false, true})
    {
        SCOPED_TRACE(addGas);
        auto selected = options();
        selected.rise_velocity_mode = S::BubbleRiseVelocityMode::Celata2007;
        selected.surface_tension = .072;
        selected.mass_transfer_mode = S::BubbleMassTransferMode::Hughmark;
        selected.species_properties[0].diffusivity = 1e-8;
        selected.species_properties[0].equilibrium_concentration = [](const auto&, const auto&) { return 0.; };
        if (addGas)
            selected.species_source = [](const R::ReactionContext& context, double)
            {
                R::ReactionSourceInput source;
                const double incoming = .01 * context.environment.bulkVolume;
                source.externalTransfers.push_back({"source-stage radius oracle", gasOne, R::SpeciesPhase::Dispersed,
                    incoming, .002 * incoming, 0., {}, "micro"});
                return source;
            };
        // Deliberately distinguish the configured carrier transport properties from the liquid EOS.
        constexpr double carrierDensity = 950., carrierViscosity = .002;
        const double one = addGas ? .02 : .01, two = .03;
        const auto bubble = B::solve_bubble_radius((one + two) / 1e6, 100000., selected.surface_tension, gasConstant,
            300., selected.min_radius, selected.max_radius);
        ASSERT_TRUE(bubble.converged);
        const double radius = bubble.radius;
        const double gasVolume = 4 * std::numbers::pi * radius * radius * radius * 1e6 / 3;
        const double gasDensity = (.002 * one + .004 * two) / gasVolume;
        const auto terminal = B::celata2007_bubble_rise_velocity(radius, carrierDensity, gasDensity, carrierViscosity,
            selected.surface_tension, selected.bubble_gravity, selected.max_rise_velocity_iterations,
            selected.rise_velocity_tolerance);
        ASSERT_TRUE(terminal.converged);
        ASSERT_GT(terminal.velocity, 0.);
        auto prescribed = selected;
        prescribed.rise_velocity_mode = S::BubbleRiseVelocityMode::ConstantSlip;
        prescribed.constant_slip_velocity = terminal.velocity;
        Fixture celata(selected, 1), constant(prescribed, 1);
        auto initial = celata.initial(.01, .03, true);
        for (auto& state : initial)
            state.set_amount(selected.reaction_mechanism->catalog(), gasOne, R::SpeciesPhase::Dissolved, .1);
        celata.initialize(initial, true);
        constant.initialize(initial, true);
        for (auto* fixture : {&celata, &constant})
        {
            fixture->material.density.put_scalar(carrierDensity);
            fixture->material.dynamic_viscosity.put_scalar(carrierViscosity);
        }
        constexpr double dt = 1e-5;
        celata.advance(dt);
        constant.advance(dt);
        // The closed single cell removes drift transport, so the independent film amount tests
        // the selected speed and, when addGas is true, the post-chemistry population radius.
        const double liquidVolume =
            initial.empty()
                ? 0.
                : (initial[0].amount(selected.reaction_mechanism->catalog(), donor, R::SpeciesPhase::Liquid) * .010 +
                      .1 * .002) /
                      1000.;
        const auto law =
            B::bubble_mass_transfer(selected.mass_transfer_mode, 1e-8, radius, 1000., .001, terminal.velocity);
        const double transfer =
            initial.empty() ? 0.
                            : dt * law.coefficient * 4 * std::numbers::pi * radius * radius * 1e6 * .1 / liquidVolume;
        for (std::size_t owned = 0; owned < initial.size(); ++owned)
        {
            const auto cell = static_cast<Pack::local_ordinal_type>(owned);
            EXPECT_NEAR(celata.model.species_field(gasOne, R::SpeciesPhase::Dispersed, "micro").value(cell),
                one + transfer, 1e-13);
            EXPECT_NEAR(celata.model.species_field(gasOne, R::SpeciesPhase::Dispersed, "micro").value(cell),
                constant.model.species_field(gasOne, R::SpeciesPhase::Dispersed, "micro").value(cell), 1e-13);
            EXPECT_NEAR(
                celata.model.species_field(gasOne, R::SpeciesPhase::Dissolved).value(cell), .1 - transfer, 1e-13);
        }
    }
}

TEST(ReactingSpeciesModelTest, PopulationTransportEOSWorkGrowsLinearlyAndPreservesFrozenState)
{
    std::vector<std::size_t> evaluations, radiusEvaluations;
    for (const std::size_t count : {1u, 2u, 4u})
    {
        auto selected = options();
        selected.population_ids.clear();
        selected.surface_tension = .072; // Positive Laplace pressure identifies bubble-radius EOS queries.
        for (std::size_t p = 0; p < count; ++p)
            selected.population_ids.push_back("bin_" + std::to_string(p));
        auto calls = std::make_shared<std::size_t>(0);
        auto radiusCalls = std::make_shared<std::size_t>(0);
        const auto gas = selected.gas_thermodynamics;
        selected.gas_thermodynamics = std::make_shared<const R::MixtureThermodynamics>(
            schema(), gas->bounds(), R::EOSKind::Gas, gas->enthalpy_pressure_dependence(),
            [gas, calls, radiusCalls](double t, double p, std::span<const double> x)
            {
                ++*calls;
                if (p > 100000.)
                    ++*radiusCalls;
                return gas->evaluate(t, p, x);
            },
            gas->energy_convention());
        Fixture fixture(selected, 1);
        std::vector<R::CellSpeciesState> states;
        std::vector<std::vector<double>> numbers;
        const auto& catalog = selected.reaction_mechanism->catalog();
        for (std::size_t owned = 0; owned < fixture.grid->num_owned_cells(); ++owned)
        {
            R::CellSpeciesState state(catalog);
            state.set_amount(catalog, donor, R::SpeciesPhase::Liquid, 90000.);
            for (const auto& id : selected.population_ids)
            {
                state.dispersedPopulations.push_back({id, std::vector<double>(catalog.species().size())});
                state.set_amount(catalog, gasOne, R::SpeciesPhase::Dispersed, .01, id);
            }
            states.push_back(std::move(state));
            numbers.push_back(std::vector<double>(count, 1e6));
        }
        fixture.model.initialize_species(states, numbers);
        fixture.model.initialize_state(0., fixture.temperature, fixture.pressure, fixture.velocity, fixture.material);
        *calls = *radiusCalls = 0;
        fixture.advance();
        // The provider includes every EOS evaluation made by representative-radius closures.
        // Identical independent bins must add a constant amount of work, not an all-bin reconstruction per bin.
        evaluations.push_back(*calls);
        radiusEvaluations.push_back(*radiusCalls);
        testing::Test::RecordProperty(
            "population_" + std::to_string(count) + "_eos_evaluations", std::to_string(*calls));
        testing::Test::RecordProperty("population_" + std::to_string(count) + "_radius_eos_evaluations",
            std::to_string(*radiusCalls));
        for (std::size_t owned = 0; owned < states.size(); ++owned)
        {
            const auto cell = static_cast<Pack::local_ordinal_type>(owned);
            for (const auto& id : selected.population_ids)
            {
                EXPECT_DOUBLE_EQ(fixture.model.population_number_field(id).value(cell), 1e6);
                EXPECT_DOUBLE_EQ(fixture.model.species_field(gasOne, R::SpeciesPhase::Dispersed, id).value(cell), .01);
            }
        }
    }
    EXPECT_EQ(evaluations[2] - evaluations[1], 2 * (evaluations[1] - evaluations[0]));
    EXPECT_EQ(radiusEvaluations[2] - radiusEvaluations[1], 2 * (radiusEvaluations[1] - radiusEvaluations[0]));
    if (evaluations[0] != 0) // Empty MPI owners do no local EOS work.
    {
        EXPECT_GT(evaluations[1], evaluations[0]);
        EXPECT_GT(radiusEvaluations[1], radiusEvaluations[0]);
    }
}

TEST(ReactingSpeciesModelTest, ActualMixedSpeciesSlipEscapeCarriesIndependentMolarAndEnergyBudgets)
{
    auto selected = options();
    selected.rise_velocity_mode = S::BubbleRiseVelocityMode::ConstantSlip;
    selected.constant_slip_velocity = .3;
    selected.free_surface_patches = {"zmax"};
    Fixture fixture(selected);
    fixture.initialize(fixture.initial(.01, .02, true), true);
    fixture.advance(.1);
    double one = 0., two = 0., energy = 0.;
    for (const auto& ledger : fixture.model.escape_ledgers())
    {
        one -= ledger.externalChange.phase_amount(
            selected.reaction_mechanism->catalog(), gasOne, R::SpeciesPhase::Dispersed);
        two -= ledger.externalChange.phase_amount(
            selected.reaction_mechanism->catalog(), gasTwo, R::SpeciesPhase::Dispersed);
        energy += ledger.transferEnergy;
    }
    one = fixture.sum(one);
    two = fixture.sum(two);
    energy = fixture.sum(energy);
    EXPECT_GT(one, 0.);
    EXPECT_GT(two, 0.);
    EXPECT_NEAR(two, 2 * one, 1e-13);
    EXPECT_NEAR(fixture.model.global_species_moles(gasOne) + one, .01, 1e-12);
    EXPECT_NEAR(fixture.model.global_species_moles(gasTwo) + two, .02, 1e-12);
    EXPECT_NEAR(energy, -100. * one - 200. * two, 1e-11);
}

TEST(ReactingSpeciesModelTest, JointDonorFailureRestoresEveryDynamicFieldAndSourceBudget)
{
    auto selected = options();
    selected.species_source = [](const R::ReactionContext& context, double)
    {
        R::ReactionSourceInput source;
        source.integratedExtents = {{8, 1e9 * context.environment.bulkVolume}};
        return source;
    };
    Fixture fixture(selected);
    const auto initial = fixture.initial();
    fixture.initialize(initial);
    EXPECT_ANY_THROW(fixture.advance());
    EXPECT_NEAR(fixture.model.global_species_moles(donor), 100000., 1e-9);
    EXPECT_DOUBLE_EQ(fixture.model.global_species_moles(gasOne), 0.);
    EXPECT_TRUE(fixture.model.source_ledgers().empty());
    for (std::size_t owned = 0; owned < initial.size(); ++owned)
        EXPECT_EQ(fixture.model.cell_species_state(static_cast<Pack::local_ordinal_type>(owned)).amounts,
            initial[owned].amounts);
}

TEST(ReactingSpeciesModelTest, CollectiveInitializationRejectsOneRankSchemaFailureAndSupportsEmptyOwners)
{
    Fixture fixture(options(), 1);
    EXPECT_EQ(fixture.sum(fixture.grid->num_owned_cells() == 0 ? 1. : 0.),
        static_cast<double>(fixture.grid->owned_cell_map()->getComm()->getSize() - 1));
    auto initial = fixture.initial();
    if (!initial.empty())
        initial.front().schemaFingerprint ^= 1;
    EXPECT_ANY_THROW(fixture.model.initialize_species(initial));
    initial = fixture.initial();
    fixture.initialize(initial);
    fixture.advance();
    EXPECT_NEAR(fixture.model.global_species_moles(donor), 100000., 1e-9);
}

TEST(ReactingSpeciesModelTest, ALEUsesAcceptedOldAndTrialNewVolumesAndRestoresAcrossEpochChanges)
{
    auto selected = options();
    selected.species_source = [](const R::ReactionContext& context, double)
    {
        R::ReactionSourceInput source;
        R::ReactionRateProvider provider;
        provider.identity = "manufactured liquid-volume rate";
        provider.schemaRevision = context.catalog.revision();
        provider.schemaFingerprint = context.catalog.fingerprint();
        provider.validityDescription = "Manufactured constant rate in physical liquid.";
        provider.parameterUnits = "mol/(m3 liquid s)";
        provider.validate = [](const auto&) {};
        provider.evaluate = [](const auto&)
        { return std::vector<R::ReactionRate>{{8, 1., R::SourceVolumeBasis::LiquidVolume}}; };
        source.rates = std::move(provider);
        return source;
    };
    Fixture fixture(selected);
    fixture.initialize(fixture.initial());
    const auto checkpoint = fixture.model.snapshot();
    S::PlanarALEMeshMotion<Pack> motion(fixture.grid);
    for (int replay = 0; replay < 2; ++replay)
    {
        motion.begin_trial(1.1, .1);
        const auto ale = S::FVM::make_ale_control_volume_state(*fixture.grid, motion);
        fixture.model.refresh_geometry();
        fixture.driver.advance(
            .1, .1, fixture.temperature, fixture.pressure, fixture.velocity, fixture.flux, fixture.material, &ale);
        EXPECT_NEAR(fixture.model.global_species_moles(gasOne), .1, 2e-12);
        EXPECT_NEAR(fixture.model.global_species_moles(gasTwo), .1, 2e-12);
        for (std::size_t owned = 0; owned < fixture.grid->num_owned_cells(); ++owned)
        {
            const auto cell = static_cast<Pack::local_ordinal_type>(owned);
            EXPECT_NEAR(fixture.model.liquid_mass_density().value(cell), 1000. / 1.1, 2e-9);
            EXPECT_NEAR(fixture.model.pure_liquid_density().value(cell), 1000., 1e-10);
        }
        motion.rollback_trial();
        fixture.model.restore(checkpoint); // Rollback changed the epoch; accepted inventories still restore.
        EXPECT_NEAR(fixture.model.global_species_moles(donor), 100000., 1e-9);
        EXPECT_DOUBLE_EQ(fixture.model.global_species_moles(gasOne), 0.);
        EXPECT_TRUE(fixture.model.source_ledgers().empty());
    }
}

TEST(ReactingSpeciesModelTest, FactoryNativeMeshExecutesTheSameSchemaIndexedSourcePath)
{
    if (Tpetra::getDefaultComm()->getSize() != 1)
        GTEST_SKIP() << "Factory reference fixture is serial; distributed cases cover MPI.";
    auto selected = options();
    selected.species_source = [](const R::ReactionContext& context, double)
    {
        R::ReactionSourceInput source;
        source.integratedExtents = {{8, .3 * context.environment.bulkVolume}};
        return source;
    };
    auto grid = S::test::build_mesh<Pack>(S::test::make_single_hex_database());
    S::ReactingGasModel<Pack> model(grid, selected);
    S::ReactingGasTransportDriver<Pack, Mesh> driver(model);
    S::CellField<Pack> temperature(grid, "T"), pressure(grid, "p");
    S::VectorCellField<Pack> velocity(grid, "U");
    S::FaceField<Pack> flux(grid, "phi");
    temperature.put_scalar(300.);
    pressure.put_scalar(0.);
    velocity.put_scalar(S::vec3<double>{});
    flux.put_scalar(0.);
    S::MaterialPropertyFields<Pack> material(grid, material_options(), S::TimeStepperOptions{});
    std::vector<R::CellSpeciesState> states;
    for (std::size_t owned = 0; owned < grid->num_owned_cells(); ++owned)
    {
        R::CellSpeciesState state(selected.reaction_mechanism->catalog());
        state.dispersedPopulations = {{"micro", std::vector<double>(4)}, {"large", std::vector<double>(4)}};
        state.set_amount(selected.reaction_mechanism->catalog(), donor, R::SpeciesPhase::Liquid,
            100000. * grid->cell_volume(static_cast<Pack::local_ordinal_type>(owned)));
        states.push_back(std::move(state));
    }
    model.initialize_species(states);
    model.initialize_state(0., temperature, pressure, velocity, material);
    driver.advance(.1, .1, temperature, pressure, velocity, flux, material);
    EXPECT_NEAR(model.global_species_moles(gasOne), .3, 1e-12);
    EXPECT_NEAR(model.global_species_moles(gasTwo), .3, 1e-12);
    EXPECT_NEAR(model.global_species_moles(donor), 99999.7, 1e-9);
}
TEST(ReactingSpeciesModelTest, RankAsymmetricSchemaPresenceAndTransportMetadataRejectBeforeAllocation)
{
    const auto comm = Tpetra::getDefaultComm();
    if (comm->getSize() < 2)
        GTEST_SKIP() << "This rejection regression requires at least two MPI ranks.";
    auto selected = options();
    if (comm->getRank() != 0)
    {
        selected.mode = S::ReactingGasMode::Disabled;
        selected.reaction_mechanism.reset();
    }
    auto grid = mesh();
    EXPECT_ANY_THROW(Model rejected(grid, selected));
    selected = options();
    selected.species_properties[0].diffusivity = comm->getRank() == 0 ? 1e-8 : 0.;
    EXPECT_ANY_THROW(Model rejected(grid, selected));
    selected = options();
    if (comm->getRank() == 0)
        selected.species_source = [](const auto&, double) { return R::ReactionSourceInput{}; };
    EXPECT_ANY_THROW(Model rejected(grid, selected));
    selected = options();
    if (comm->getRank() == 0)
        selected.species_properties[0].diffusivity_provider = [](const auto&) { return 1e-8; };
    EXPECT_ANY_THROW(Model rejected(grid, selected));
    Fixture valid(options());
    valid.initialize(valid.initial());
    valid.advance();
    EXPECT_NEAR(valid.model.global_species_moles(donor), 100000., 1e-9);
}
TEST(ReactingSpeciesModelTest, StationaryResolvedCompartmentRetainsExtensiveMolesUnderALE)
{
    Fixture fixture;
    auto initial = fixture.initial();
    const auto& catalog = fixture.settings.reaction_mechanism->catalog();
    for (std::size_t owned = 0; owned < initial.size(); ++owned)
        initial[owned].set_amount(catalog, gasOne, R::SpeciesPhase::Resolved,
            .01 * fixture.grid->cell_volume(static_cast<Pack::local_ordinal_type>(owned)));
    fixture.initialize(initial);
    S::PlanarALEMeshMotion<Pack> motion(fixture.grid);
    motion.begin_trial(1.1, .1);
    const auto ale = S::FVM::make_ale_control_volume_state(*fixture.grid, motion);
    fixture.model.refresh_geometry();
    fixture.driver.advance(
        .1, .1, fixture.temperature, fixture.pressure, fixture.velocity, fixture.flux, fixture.material, &ale);
    EXPECT_NEAR(fixture.model.global_species_moles(gasOne), .01, 1e-12);
    EXPECT_NEAR(fixture.model.global_species_moles(donor), 100000., 1e-9);
    motion.accept_trial();
}
TEST(ReactingSpeciesModelTest, UnclosedBulkMixtureDiffusionIsAnExplicitRejectedSelection)
{
    auto selected = options();
    EXPECT_EQ(selected.bulk_diffusion, S::ReactingBulkDiffusionMode::Disabled);
    selected.species_properties[0].diffusivity = 1e-8; // Valid independent film-transfer data.
    EXPECT_NO_THROW(Fixture filmOnly(selected));
    selected.bulk_diffusion = S::ReactingBulkDiffusionMode::ConservativeMixture;
    EXPECT_ANY_THROW(Fixture unclosedBulkDiffusion(selected));
}
TEST(ReactingSpeciesModelTest, RankAsymmetricMicroAdvectionUsesFrozenCountsBeforeEmptyLarge)
{
    using P = R::SpeciesPhase;
    auto selected = options();
    selected.surface_tension = .07;
    selected.rise_velocity_mode = S::BubbleRiseVelocityMode::ConstantSlip;
    selected.constant_slip_velocity = .1;
    selected.population_advection_scheme = S::PopulationAdvectionScheme::ImplicitUpwind;
    Fixture fixture(selected, 2);
    const auto& catalog = selected.reaction_mechanism->catalog();
    constexpr double radius = 1e-5, dt = .125, carrier_rate = .25;
    const double per_bubble = 4 * std::numbers::pi * radius * radius * radius / 3 *
                              (100000 + 2 * selected.surface_tension / radius) / (gasConstant * 300);
    auto states = fixture.initial();
    std::vector<std::vector<double>> counts;
    for (std::size_t c = 0; c < states.size(); ++c)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(c);
        const double density = fixture.grid->cell_centroid(cell).z < .5 ? 1e6 : 1e-20;
        const double number = density * fixture.grid->cell_volume(cell);
        counts.push_back({number, 0});
        states[c].set_amount(catalog, gasOne, P::Dispersed, .25 * per_bubble * number, "micro");
        states[c].set_amount(catalog, gasTwo, P::Dispersed, .75 * per_bubble * number, "micro");
    }
    fixture.model.initialize_species(states, counts);
    fixture.model.initialize_state(0, fixture.temperature, fixture.pressure, fixture.velocity, fixture.material);
    const double initial_one = fixture.model.global_species_moles(gasOne);
    const double initial_two = fixture.model.global_species_moles(gasTwo);
    double local_number = 0;
    for (const auto& row : counts)
        local_number += row[0];
    const double initial_number = fixture.sum(local_number);
    for (const auto face : fixture.flux.owned_face_ids())
        if (fixture.grid->is_interior_face(face))
            fixture.flux.set_owned_value(
                face, fixture.grid->face_area_vector(face).z > 0 ? carrier_rate : -carrier_rate);
    fixture.flux.sync_ghosts();
    ASSERT_NO_THROW(fixture.advance(dt));

    // Two closed cells, unit face area and V=.5: backward-Euler upwind
    // sends dt*(carrier+slip)*N_left into the right cell without a source.
    const double beta = dt * (carrier_rate + selected.constant_slip_velocity) / .5;
    const double left = 1e6 / (1 + beta), right = 1e-20 + beta * left;
    double accepted_number = 0;
    for (std::size_t c = 0; c < fixture.grid->num_owned_cells(); ++c)
    {
        const auto cell = static_cast<Pack::local_ordinal_type>(c);
        const double volume = fixture.grid->cell_volume(cell);
        const double expected = fixture.grid->cell_centroid(cell).z < .5 ? left : right;
        const double number = fixture.model.population_number_field("micro").value(cell) * volume;
        const double first = fixture.model.species_field(gasOne, P::Dispersed, "micro").value(cell) * volume;
        const double second = fixture.model.species_field(gasTwo, P::Dispersed, "micro").value(cell) * volume;
        EXPECT_GT(number, 0);
        EXPECT_NEAR(number, expected * volume, expected * volume * 1e-13);
        EXPECT_NEAR(first, .25 * per_bubble * number, first * 1e-13);
        EXPECT_NEAR(second, .75 * per_bubble * number, second * 1e-13);
        EXPECT_DOUBLE_EQ(fixture.model.population_number_field("large").value(cell), 0);
        EXPECT_DOUBLE_EQ(fixture.model.species_field(gasOne, P::Dispersed, "large").value(cell), 0);
        EXPECT_DOUBLE_EQ(fixture.model.species_field(gasTwo, P::Dispersed, "large").value(cell), 0);
        accepted_number += number;
    }
    EXPECT_NEAR(fixture.sum(accepted_number), initial_number, initial_number * 1e-13);
    EXPECT_NEAR(fixture.model.global_species_moles(gasOne), initial_one, initial_one * 1e-13);
    EXPECT_NEAR(fixture.model.global_species_moles(gasTwo), initial_two, initial_two * 1e-13);
    for (const auto& event : fixture.model.population_escape_receipt().events)
        EXPECT_DOUBLE_EQ(event.number, 0);
    const auto comm = fixture.grid->owned_cell_map()->getComm();
    const double empty = fixture.grid->num_owned_cells() == 0 ? 1 : 0;
    EXPECT_DOUBLE_EQ(fixture.sum(empty), std::max(0, comm->getSize() - 2));
}

} // namespace
