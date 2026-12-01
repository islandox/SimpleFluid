#include "QbmmKineticTestSupport.hh"
#include "equations/ReactingGasProperties.hh"
#include "solvers/LowMachQbmmCelata2007Slip.hh"
#include "utils/testing_environment.hh"

#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace
{
using namespace SimpleFluid;
using namespace SimpleFluid::Testing::QbmmKinetic;
namespace Physics = SimpleFluid::BubbleGasPhysics;
using Gate = R::QbmmApplicabilityGate;
using RadiusMode = R::Celata2007FamilyRadiusMode;
using WallPolicy = R::Celata2007WallPolicy;

const auto environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);
constexpr double gravity = 9.80665, viscosity = .001, tension = .072;
constexpr double liquid_density = 998., gas_density = 1.2;

double sphere_volume(double radius)
{
    return (4. * std::numbers::pi / 3.) * radius * radius * radius;
}

void expect_correlation(const R::Celata2007SlipEvaluation& actual, const Physics::BubbleRiseVelocityResult& direct)
{
    ASSERT_TRUE(direct.converged);
    EXPECT_TRUE(actual.occupied);
    EXPECT_DOUBLE_EQ(actual.speed, direct.velocity);
    EXPECT_DOUBLE_EQ(actual.reynolds, direct.reynolds);
    EXPECT_DOUBLE_EQ(actual.eotvos, direct.eotvos);
    EXPECT_DOUBLE_EQ(actual.drag_coefficient, direct.drag_coefficient);
    EXPECT_EQ(actual.within_experimental_range, direct.within_experimental_range);
}

TEST(LowMachQbmmCelata2007Slip, ScalarCorrelationAndThreeDimensionalDirection)
{
    const vec3<double> acceleration{3., -4., -12.}; // Magnitude 13 m/s^2.
    for (const double diameter : {.0004, .002, .005})
    {
        SCOPED_TRACE(diameter);
        const auto direct = Physics::celata2007_bubble_rise_velocity(
            diameter / 2., liquid_density, gas_density, viscosity, tension, 13.);
        const auto actual =
            R::evaluate_celata2007_slip(diameter / 2., liquid_density, gas_density, viscosity, tension, {acceleration});
        expect_correlation(actual, direct);
        EXPECT_DOUBLE_EQ(actual.diameter, diameter);
        EXPECT_DOUBLE_EQ(actual.radius, diameter / 2.);
        EXPECT_NEAR(actual.velocity.x, -3. * direct.velocity / 13., 2e-16);
        EXPECT_NEAR(actual.velocity.y, 4. * direct.velocity / 13., 2e-16);
        EXPECT_NEAR(actual.velocity.z, 12. * direct.velocity / 13., 2e-16);
    }

    const auto axial =
        R::evaluate_celata2007_slip(.001, liquid_density, gas_density, viscosity, tension, {{0., 0., -gravity}});
    EXPECT_EQ(axial.velocity.x, 0.);
    EXPECT_EQ(axial.velocity.y, 0.);
    EXPECT_DOUBLE_EQ(axial.velocity.z, axial.speed);
    EXPECT_GT(axial.speed, 0.);

    const auto zero = R::evaluate_celata2007_slip(.001, liquid_density, gas_density, viscosity, tension, {});
    EXPECT_TRUE(zero.occupied);
    EXPECT_EQ(zero.velocity, (vec3<double>{}));
    EXPECT_EQ(zero.speed, 0.);
    EXPECT_EQ(zero.reynolds, 0.);
    EXPECT_EQ(zero.eotvos, 0.);
    EXPECT_EQ(zero.drag_coefficient, 0.);
}

TEST(LowMachQbmmCelata2007Slip, ApplicabilityGateChecksEachExperimentalWindow)
{
    struct Point
    {
        double diameter, mu, sigma;
        std::array<bool, 3> in_range;
    };
    const std::array points{
        Point{.002, .001, .072, {true, true, true}},
        Point{.0004, .0001, .003, {false, true, true}},
        Point{.005, .001, .09, {false, true, true}},
        Point{.002, .008, .072, {true, false, true}},
        Point{.003, .00028, .072, {true, false, true}},
        Point{.002, .001, 1., {true, true, false}},
        Point{.002, .001, .006, {true, true, false}},
    };
    for (const auto& [diameter, mu, sigma, in_range] : points)
    {
        SCOPED_TRACE(testing::Message() << diameter << ", " << mu << ", " << sigma);
        const auto direct =
            Physics::celata2007_bubble_rise_velocity(diameter / 2., liquid_density, gas_density, mu, sigma, gravity);
        EXPECT_EQ(
            (std::array{diameter >= .0005 && diameter <= .004, direct.reynolds >= 200. && direct.reynolds <= 1500.,
                direct.eotvos >= .1 && direct.eotvos <= 3.5}),
            in_range);
        R::Celata2007SlipOptions controls{{0., 0., -gravity}, Gate::ReportOnly};
        const auto solve = [&]
        { return R::evaluate_celata2007_slip(diameter / 2., liquid_density, gas_density, mu, sigma, controls); };
        expect_correlation(solve(), direct);
        controls.gate = Gate::RejectOutside;
        if (in_range == std::array{true, true, true})
            expect_correlation(solve(), direct);
        else
            EXPECT_THROW((void) solve(), std::invalid_argument);
    }
}

TEST(LowMachQbmmCelata2007Slip, RejectsInvalidInputsAndNonconvergence)
{
    const auto fail =
        [](double radius, double rho_l, double rho_g, double mu, double sigma, const R::Celata2007SlipOptions& options)
    {
        EXPECT_THROW(
            (void) R::evaluate_celata2007_slip(radius, rho_l, rho_g, mu, sigma, options), std::invalid_argument);
    };
    const R::Celata2007SlipOptions valid{{0., 0., -gravity}};
    const auto nan = std::numeric_limits<double>::quiet_NaN();
    fail(0., liquid_density, gas_density, viscosity, tension, valid);
    fail(nan, liquid_density, gas_density, viscosity, tension, valid);
    fail(.001, gas_density, gas_density, viscosity, tension, valid);
    fail(.001, liquid_density, -1., viscosity, tension, valid);
    fail(.001, liquid_density, gas_density, 0., tension, valid);
    fail(.001, liquid_density, gas_density, viscosity, 0., valid);
    fail(.001, liquid_density, gas_density, viscosity, tension, {{0., nan, 0.}});
    fail(.001, liquid_density, gas_density, viscosity, tension, {{}, Gate::ReportOnly, 0});
    fail(.001, liquid_density, gas_density, viscosity, tension, {{}, Gate::ReportOnly, 100, 0.});

    const R::Celata2007SlipOptions short_solve{{0., 0., -gravity}, Gate::ReportOnly, 1};
    EXPECT_FALSE(Physics::celata2007_bubble_rise_velocity(
        .001, liquid_density, gas_density, viscosity, tension, gravity, short_solve.max_iterations)
            .converged);
    EXPECT_THROW((void) R::evaluate_celata2007_slip(.001, liquid_density, gas_density, viscosity, tension, short_solve),
        std::invalid_argument);
}

constexpr double molar_mass_a = .02, molar_mass_b = .04;
constexpr double temperature = 300., pressure = 1e5, gas_constant = 8.31446261815324;

std::shared_ptr<const R::SpeciesCatalog> binary_catalog()
{
    using Phase = R::SpeciesPhase;
    return std::make_shared<const R::SpeciesCatalog>(
        std::vector<R::SpeciesDefinition>{{17, "A", molar_mass_a, {{"A", 1}}, {Phase::Liquid, Phase::Dispersed}},
            {53, "B", molar_mass_b, {{"B", 1}}, {Phase::Liquid, Phase::Dispersed}}});
}

struct Node
{
    std::shared_ptr<const R::SpeciesCatalog> catalog = binary_catalog();
    std::array<double, 2> gas_concentrations{10., 10.}, liquid_concentrations{4900., 22500.};
    R::QbmmNodeSlipInput input{gas_density * sphere_volume(.001), .002, 8., 1., 8. * sphere_volume(.001), pressure,
        330., 8. * sphere_volume(.001), 8., 8. * std::numbers::pi * .002 * .002, gas_concentrations,
        std::span<const double>{liquid_concentrations}, 310., 0, catalog->fingerprint(), "binary bubbles", {}};
};

TEST(LowMachQbmmCelata2007Slip, QmomNodeUsesCarrierConcentrationsAndPhysicalTemperatures)
{
    Node node;
    const auto law = std::make_shared<const R::SurfaceTensionLaw>("linear tension", 1, 280., 360., false,
        [](double t) { return R::SurfaceTensionPoint{.08 - 1e-4 * (t - 300.), -1e-4}; });
    const R::Celata2007QbmmLiquidProperties properties{
        std::function<double(const R::QbmmNodeSlipInput&)>{
            [](const auto& in) { return .001 * in.carrier_liquid_temperature_K.value() / 300.; }},
        law};
    const R::Celata2007SlipOptions controls{{0., 0., -gravity}, Gate::RejectOutside};
    const double expected_mu = .001 * 310. / 300., expected_sigma = .077;
    const auto actual = R::evaluate_celata2007_qbmm_node_slip(node.input, *node.catalog, properties, controls);
    EXPECT_DOUBLE_EQ(actual.rho_l, liquid_density);
    // Atom mass and diameter give 1.2 kg/m^3. The whole-family concentrations give 0.6 kg/m^3.
    EXPECT_DOUBLE_EQ(actual.rho_g, gas_density);
    EXPECT_DOUBLE_EQ(actual.mu_l, expected_mu);
    EXPECT_DOUBLE_EQ(actual.sigma, expected_sigma);
    expect_correlation(actual, Physics::celata2007_bubble_rise_velocity(
                                   .001, liquid_density, gas_density, expected_mu, expected_sigma, gravity));

    const auto adapter =
        R::make_celata2007_qbmm_node_slip_law(node.catalog, properties, controls, "bound Celata", 7, true);
    EXPECT_EQ(adapter->metadata.identity, "bound Celata");
    EXPECT_EQ(adapter->metadata.revision, 7);
    EXPECT_EQ(adapter->metadata.gate, Gate::RejectOutside);
    EXPECT_EQ(adapter->required_body_acceleration_m_per_s2, controls.gravity_m_per_s2);
    EXPECT_THROW((void) adapter->evaluate(node.input), std::invalid_argument);
    node.input.body_acceleration_m_per_s2 = controls.gravity_m_per_s2;
    EXPECT_EQ(adapter->evaluate(node.input), (std::array{0., 0., actual.velocity.z}));

    auto malformed = node.input;
    malformed.catalog_fingerprint ^= 1;
    EXPECT_THROW((void) adapter->evaluate(malformed), std::invalid_argument);
    malformed = node.input;
    malformed.carrier_liquid_concentration_mol_per_m3.reset();
    EXPECT_THROW((void) adapter->evaluate(malformed), std::invalid_argument);
    malformed = node.input;
    const std::array bad_concentrations{-1., 22500.};
    malformed.carrier_liquid_concentration_mol_per_m3 = bad_concentrations;
    EXPECT_THROW((void) adapter->evaluate(malformed), std::invalid_argument);
}

TEST(LowMachQbmmCelata2007Slip, QmomCapillaryNodeUsesInternalDensityAndChecksArea)
{
    Node node;
    constexpr double radius = .001, capillary_density = 2.4;
    const double laplace = 2. * tension / radius;
    R::QbmmCapillaryLawNode capillary{
        pressure + laplace, laplace, capillary_density, tension, 4. * std::numbers::pi * radius * radius, {40., 40.}};
    node.input.capillary_node = &capillary;
    node.input.mass_kg_per_bubble = capillary_density * sphere_volume(radius);
    const R::Celata2007QbmmLiquidProperties properties{viscosity, tension};
    const R::Celata2007SlipOptions controls{{0., 0., -gravity}};
    const auto evaluate = [&]
    { return R::evaluate_celata2007_qbmm_node_slip(node.input, *node.catalog, properties, controls); };
    const auto actual = evaluate();
    EXPECT_DOUBLE_EQ(actual.rho_g, capillary_density);
    EXPECT_DOUBLE_EQ(actual.diameter, node.input.diameter_m);
    expect_correlation(actual, Physics::celata2007_bubble_rise_velocity(
                                   radius, liquid_density, capillary_density, viscosity, tension, gravity));

    node.input.diameter_m *= 1.01;
    EXPECT_THROW((void) evaluate(), std::invalid_argument);
    node.input.diameter_m = 2. * radius;
    capillary.area_m2 *= 1.01;
    EXPECT_THROW((void) evaluate(), std::invalid_argument);
}

struct Vessel
{
    static constexpr double gas_energy_per_mol = 6000., first_radius = .0008, second_radius = .0016;
    static constexpr double density = pressure * (.5 * (molar_mass_a + molar_mass_b)) / (gas_constant * temperature);
    static constexpr double mass_scale = 1e-8;
    static constexpr std::array count_density{4e6, 1e6};
    static constexpr std::array radii{first_radius, second_radius};
    std::shared_ptr<const R::SpeciesCatalog> catalog = binary_catalog();
    R::ThermodynamicBounds bounds{250., 500., 60000., 140000.};
    std::shared_ptr<const R::MixtureThermodynamics> liquid = R::make_linear_compressible_mixture_liquid(catalog, bounds,
        [](auto) { return R::LinearCompressibleMixtureLiquid{temperature, pressure, liquid_density, 4000.}; });
    std::shared_ptr<const R::MixtureThermodynamics> gas = R::make_ideal_gas_mixture(
        catalog, {{20., temperature, gas_energy_per_mol}, {20., temperature, gas_energy_per_mol}}, bounds);
    SP<Flow::Mesh> grid = std::make_shared<Flow::Mesh>(
        std::make_shared<Flow::Mesh::Cartesian>(Vec3D<ArrReal>{{{0., .5, 1., 1.5}, {0., 1.}, {0., 1.}}}),
        Flow::Mesh::DistributionOptions{.allow_empty_partitions = true,
            .orthogonal_partitions =
                std::array<std::size_t, 3>{static_cast<std::size_t>(Tpetra::getDefaultComm()->getSize()), 1, 1}});

    Flow::Options options(std::shared_ptr<const R::QbmmNodeSlipLaw> law = {}) const
    {
        Flow::Options opts;
        opts.minimum_pressure = bounds.minimum_pressure;
        opts.maximum_pressure = bounds.maximum_pressure;
        opts.linear.preconditioner = LinearPreconditioner::None;
        opts.linear.tolerance = 1e-12;
        opts.phase_roles = {
            {Flow::PhaseRole::BulkLiquid, "carrier"}, {Flow::PhaseRole::DispersedGas, "binary bubbles"}};
        R::QbmmClosureVersions versions;
        if (law)
        {
            opts.qbmm_model.family_transport = Model::FamilyTransport::KineticEuler;
            opts.qbmm_model.velocity = Model::Velocity::NodeDependentSlip;
            versions.laws.push_back(law->metadata);
            opts.qbmm_node_slip_laws = {nullptr, std::move(law)};
        }
        else
            opts.qbmm_model.velocity = Model::Velocity::SuppliedPhaseSlip;
        opts.qbmm_families = {
            nullptr, std::make_shared<const R::QbmmPopulationSchema>(catalog, catalog->fingerprint(), "binary bubbles",
                         opts.phase_roles[1], mass_scale,
                         std::vector<R::QbmmMassFraction>{{17, 1. / 3.}, {53, 2. / 3.}}, std::move(versions))};
        return opts;
    }

    Flow::CellState cell(double volume, bool occupied = true) const
    {
        R::QbmmMomentBlock moments{};
        double gas_volume = 0.;
        if (occupied)
            for (std::size_t a = 0; a < radii.size(); ++a)
            {
                const double per_bubble_volume = sphere_volume(radii[a]);
                const double count = volume * count_density[a];
                const double scaled_mass = density * per_bubble_volume / mass_scale;
                gas_volume += count * per_bubble_volume;
                for (std::size_t k = 0; k < moments.size(); ++k)
                    moments[k] += count * std::pow(scaled_mass, k);
            }
        const double moles_per_gas_species = gas_volume * pressure / (2. * gas_constant * temperature);
        Flow::CellState result;
        result.phases = {
            {liquid, {(volume - gas_volume) * liquid_density / molar_mass_a, 0.}, pressure, 0., temperature},
            {gas, {moles_per_gas_species, moles_per_gas_species}, pressure,
                2. * moles_per_gas_species * gas_energy_per_mol, occupied ? temperature : 0.}};
        result.phase_numbers = {std::nullopt, moments[0]};
        result.qbmm_shape = {std::nullopt, R::QbmmShapeState{moments[2], moments[3]}};
        result.drift_velocity.resize(2);
        return result;
    }

    Flow::State state(const Flow::Options& opts, bool last_vacant = false) const
    {
        Flow::State result;
        result.thermodynamic_pressure = pressure;
        result.qbmm_families = {std::nullopt, Flow::qbmm_family_stamp(*opts.qbmm_families[1])};
        for (std::size_t c = 0; c < grid->num_owned_cells(); ++c)
        {
            const auto id = static_cast<LO>(c);
            result.cells.push_back(cell(grid->cell_volume(id), !last_vacant || grid->cell_centroid(id).x < 1.));
        }
        return result;
    }
};

TEST(LowMachQbmmCelata2007Slip, QmomFamilyRadiusModesAndExactVacancy)
{
    const Vessel vessel;
    const auto opts = vessel.options();
    const auto cell = vessel.cell(1.);
    const R::Celata2007QbmmLiquidProperties properties{viscosity, tension};
    const R::Celata2007SlipOptions controls{{0., 0., -gravity}};
    const auto volume = R::evaluate_celata2007_qbmm_family_slip(cell, 1, opts, 1., properties, controls);
    const auto sauter =
        R::evaluate_celata2007_qbmm_family_slip(cell, 1, opts, 1., properties, controls, RadiusMode::SauterMean);

    // Counts are in the ratio 4:1 and radii are r and 2r.
    const double expected_volume_radius = Vessel::first_radius * std::cbrt((4. + 8.) / 5.);
    const double expected_sauter_radius = Vessel::first_radius * (4. + 8.) / (4. + 4.);
    EXPECT_NEAR(volume.radius, expected_volume_radius, 2e-17);
    EXPECT_NEAR(sauter.radius, expected_sauter_radius, 2e-17);
    EXPECT_NEAR(volume.rho_g, Vessel::density, 3e-15);
    EXPECT_NEAR(volume.rho_l, liquid_density, 2e-12);
    EXPECT_GT(sauter.radius, volume.radius);
    for (const auto* evaluation : {&volume, &sauter})
    {
        const auto direct = Physics::celata2007_bubble_rise_velocity(
            evaluation->radius, liquid_density, Vessel::density, viscosity, tension, gravity);
        EXPECT_NEAR(evaluation->speed, direct.velocity, 2e-14);
        EXPECT_DOUBLE_EQ(evaluation->velocity.z, evaluation->speed);
    }

    auto vacant = vessel.cell(1., false);
    // An absent population needs no property evaluation or occupied EOS traces.
    vacant.phases[0] = {vessel.liquid, {0., 0.}, pressure, 0., 0.};
    const R::Celata2007QbmmLiquidProperties unused_properties{
        std::function<double(const R::QbmmNodeSlipInput&)>{
            [](const auto&) -> double { throw std::runtime_error("viscosity evaluated for a vacant population"); }},
        tension};
    const auto absent = R::evaluate_celata2007_qbmm_family_slip(
        vacant, 1, opts, 1., unused_properties, {{0., 0., -gravity}, Gate::RejectOutside}, RadiusMode::SauterMean);
    EXPECT_FALSE(absent.occupied);
    EXPECT_EQ(absent.radius, 0.);
    EXPECT_EQ(absent.velocity, (Flow::Vector{}));
}

TEST(LowMachQbmmCelata2007Slip, QmomWallPopulatorKeepsTangentialDriftAndReturnsRawDiagnostics)
{
    const Vessel vessel;
    const auto opts = vessel.options();
    auto state = vessel.state(opts, true);
    const R::Celata2007QbmmLiquidProperties properties{viscosity, tension};
    const R::Celata2007SlipOptions controls{{-3., -4., -12.}};
    const Flow::Vector carrier_drift{.01, .02, .03};
    for (auto& cell : state.cells)
        cell.drift_velocity = {carrier_drift, {1., 2., 3.}};
    const auto raw = R::populate_celata2007_qbmm_family_drift(*vessel.grid, state, 1, opts, properties, controls);
    EXPECT_EQ(raw.size(), state.cells.size());
    for (std::size_t c = 0; c < raw.size(); ++c)
        EXPECT_EQ(state.cells[c].drift_velocity[1], raw[c].velocity);

    const auto projected = R::populate_celata2007_qbmm_family_drift(*vessel.grid, state, 1, opts, properties, controls,
        RadiusMode::VolumeMean, WallPolicy::ZeroNormalAtImpermeableWalls);
    EXPECT_EQ(projected.size(), state.cells.size());
    for (std::size_t c = 0; c < projected.size(); ++c)
    {
        const double x = vessel.grid->cell_centroid(static_cast<LO>(c)).x;
        EXPECT_EQ(projected[c].occupied, x < 1.);
        EXPECT_EQ(projected[c].velocity, raw[c].velocity);
        EXPECT_EQ(state.cells[c].drift_velocity[0], carrier_drift);
        const auto velocity = state.cells[c].drift_velocity[1];
        if (x > .5 && x < 1.)
        {
            EXPECT_GT(raw[c].velocity.y, 0.);
            EXPECT_GT(raw[c].velocity.z, 0.);
            EXPECT_GT(velocity.x, 0.);
            EXPECT_DOUBLE_EQ(velocity.x, raw[c].velocity.x);
            EXPECT_EQ(velocity.y, 0.);
            EXPECT_EQ(velocity.z, 0.);
        }
        else
            EXPECT_EQ(velocity, (Flow::Vector{}));
    }
}

TEST(LowMachQbmmCelata2007Slip, QmomPopulatorRollsBackEveryOwnerWhenOneCellIsInvalid)
{
    const Vessel vessel;
    const auto opts = vessel.options();
    auto state = vessel.state(opts);
    const Flow::Vector previous{1., 2., 3.};
    int local_invalid = 0;
    for (std::size_t c = 0; c < state.cells.size(); ++c)
    {
        auto& cell = state.cells[c];
        cell.drift_velocity = {{}, previous};
        if (vessel.grid->cell_centroid(static_cast<LO>(c)).x > 1.)
        {
            cell.drift_velocity.resize(1);
            ++local_invalid;
        }
    }
    EXPECT_EQ(reduce(*vessel.grid, Teuchos::REDUCE_SUM, local_invalid), 1);
    const auto before = state;
    const R::Celata2007QbmmLiquidProperties properties{viscosity, tension};
    const R::Celata2007SlipOptions controls{{-3., -4., -12.}};
    const auto populate = [&]
    { (void) R::populate_celata2007_qbmm_family_drift(*vessel.grid, state, 1, opts, properties, controls); };
    if (local_invalid)
        EXPECT_THROW(populate(), std::invalid_argument);
    else
        EXPECT_THROW(populate(), std::runtime_error);
    for (std::size_t c = 0; c < state.cells.size(); ++c)
        EXPECT_EQ(state.cells[c].drift_velocity, before.cells[c].drift_velocity);
}

TEST(LowMachQbmmCelata2007Slip, QmomFixedKineticEulerRetainsNodeSlipAndConservesGas)
{
    const Vessel vessel;
    const R::Celata2007QbmmLiquidProperties properties{viscosity, tension};
    const R::Celata2007SlipOptions controls{{-gravity, 0., 0.}};
    const auto opts = vessel.options(R::make_celata2007_qbmm_node_slip_law(vessel.catalog, properties, controls));
    Flow flow(vessel.grid, {vessel.liquid, vessel.gas}, opts);
    flow.initialize(vessel.state(opts));
    record_ownership(*vessel.grid, 3);
    for (const auto& cell : flow.state().cells)
    {
        const auto& closure = cell.qbmm_kinetic_closure.at(1);
        EXPECT_TRUE(closure.has_value());
        if (!closure)
            continue;
        EXPECT_EQ(closure->active_atoms, Vessel::radii.size());
        for (std::size_t a = 0; a < Vessel::radii.size(); ++a)
        {
            const auto direct = Physics::celata2007_bubble_rise_velocity(
                Vessel::radii[a], liquid_density, Vessel::density, viscosity, tension, gravity);
            EXPECT_NEAR(closure->node_velocities[a].x, direct.velocity, 2e-14);
            EXPECT_EQ(closure->node_velocities[a].y, 0.);
            EXPECT_EQ(closure->node_velocities[a].z, 0.);
        }
    }

    constexpr double dt = .001;
    const auto trial = flow.preview(dt);
    EXPECT_EQ(trial.diagnostics().family_transport, Model::FamilyTransport::KineticEuler);
    EXPECT_EQ(trial.diagnostics().kinetic_substeps, 1);
    EXPECT_GT(trial.diagnostics().maximum_kinetic_cfl, 0.);
    const auto& carrier = flow.volume_flux();
    int local_interior = 0;
    for (const auto face : carrier.owned_face_ids())
    {
        const auto& packet = trial.owned_phase_transport()[carrier.owned_row(face)].qbmm_flux.at(1);
        EXPECT_TRUE(packet && packet->kinetic);
        if (!packet || !packet->kinetic)
            continue;
        if (vessel.grid->is_interior_face(face))
        {
            ++local_interior;
            const double sign = std::copysign(1., vessel.grid->face_area_vector(face).x);
            EXPECT_GT(sign * packet->population_number_flux, 0.);
        }
        else
            EXPECT_EQ(packet->population_number_flux, 0.);
    }
    EXPECT_EQ(reduce(*vessel.grid, Teuchos::REDUCE_SUM, local_interior), 2);
    const auto gas_totals = [&vessel](const Flow::State& state)
    {
        std::array<double, 3> local{}, global{};
        for (const auto& cell : state.cells)
        {
            local[0] += *cell.phase_numbers[1];
            local[1] += cell.phases[1].moles[0];
            local[2] += cell.phases[1].moles[1];
        }
        Teuchos::reduceAll(*vessel.grid->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM,
            static_cast<int>(local.size()), local.data(), global.data());
        return global;
    };
    const auto old = gas_totals(flow.state());
    flow.commit(trial);
    const auto current = gas_totals(flow.state());
    for (std::size_t i = 0; i < old.size(); ++i)
        EXPECT_NEAR(current[i], old[i], 2e-10 * old[i]);
    EXPECT_DOUBLE_EQ(flow.state().time, dt);
}
} // namespace
