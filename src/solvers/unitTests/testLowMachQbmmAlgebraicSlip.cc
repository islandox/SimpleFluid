#include "QbmmKineticTestSupport.hh"
#include "equations/ReactingGasProperties.hh"
#include "solvers/LowMachQbmmAlgebraicSlip.hh"
#include "utils/testing_environment.hh"

#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace
{
using namespace SimpleFluid;
using namespace SimpleFluid::Testing::QbmmKinetic;
using Drag = R::AlgebraicBubbleSlipModel;
using Gate = R::QbmmApplicabilityGate;

const auto environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);
constexpr double gravity = 9.80665, viscosity = .001, tension = .072;
constexpr double liquid_density = 998., pressure = 101325., temperature = 330.;
constexpr double molar_mass = .028, gas_constant = 8.31446261815324, energy_per_mol = 200.;
constexpr double gas_density = pressure * molar_mass / (gas_constant * temperature);
constexpr R::SpeciesId species = 47;
constexpr double arithmetic_tolerance = 1e-13;

double comparison_tolerance(double expected, double relative = 1e-12)
{
    return expected == 0. ? arithmetic_tolerance : relative * std::abs(expected);
}

constexpr double sphere_volume(double radius)
{
    return 4. * std::numbers::pi * radius * radius * radius / 3.;
}

R::AlgebraicSlipOptions rise_options(Drag model)
{
    return {.model = model, .gravity_m_per_s2 = {0., 0., -gravity}};
}

R::AlgebraicSlipOptions hindered_stokes()
{
    auto options = rise_options(Drag::Stokes);
    options.richardson_zaki.enabled = true;
    options.richardson_zaki.constant_exponent = 5.;
    return options;
}

double stokes_speed(double radius, double mu)
{
    return 2. * (liquid_density - gas_density) * gravity * radius * radius / (9. * mu);
}

double hindrance(double alpha)
{
    const double liquid_fraction = 1. - alpha;
    const double squared = liquid_fraction * liquid_fraction;
    return squared * squared;
}

std::shared_ptr<const R::SpeciesCatalog> make_catalog()
{
    return std::make_shared<const R::SpeciesCatalog>(std::vector<R::SpeciesDefinition>{
        {species, "gas", molar_mass, {{"G", 1}}, {R::SpeciesPhase::Liquid, R::SpeciesPhase::Dispersed}}});
}

std::shared_ptr<Flow::Mesh> make_column(ArrReal z)
{
    const auto ranks = static_cast<std::size_t>(Tpetra::getDefaultComm()->getSize());
    return std::make_shared<Flow::Mesh>(
        std::make_shared<Flow::Mesh::Cartesian>(Vec3D<ArrReal>{ArrReal{0., 1.}, ArrReal{0., 1.}, std::move(z)}),
        Flow::Mesh::DistributionOptions{
            .allow_empty_partitions = true, .orthogonal_partitions = std::array<std::size_t, 3>{1, 1, ranks}});
}

void check_mpi_ownership(const Flow::Mesh& grid, int cells)
{
    record_ownership(grid, cells);
    if (const char* expected = std::getenv("SIMPLEFLUID_ALGEBRAIC_SLIP_EXPECTED_RANKS"))
        EXPECT_EQ(grid.owned_cell_map()->getComm()->getSize(), std::atoi(expected));
}

TEST(LowMachQbmmAlgebraicSlip, StokesForceBalanceAndThreeDimensionalDirection)
{
    constexpr double radius = .00002, diameter = 2. * radius, acceleration = 13.;
    const R::AlgebraicSlipOptions options{.model = Drag::Stokes, .gravity_m_per_s2 = {3., -4., -12.}};
    const auto actual =
        R::evaluate_algebraic_bubble_slip(radius, liquid_density, gas_density, viscosity, {}, .2, options);
    const double expected = (liquid_density - gas_density) * acceleration * diameter * diameter / (18. * viscosity);
    const double reynolds = liquid_density * expected * diameter / viscosity;
    EXPECT_TRUE(actual.occupied);
    EXPECT_NEAR(actual.speed, expected, comparison_tolerance(expected, arithmetic_tolerance));
    EXPECT_EQ(actual.radius, radius);
    EXPECT_EQ(actual.diameter, diameter);
    EXPECT_NEAR(actual.reynolds, reynolds, comparison_tolerance(reynolds, arithmetic_tolerance));
    const double drag = 24. / reynolds;
    EXPECT_NEAR(actual.drag_coefficient, drag, comparison_tolerance(drag, arithmetic_tolerance));
    const vec3<double> velocity = vec3<double>{-3., 4., 12.} * expected / acceleration;
    EXPECT_NEAR(actual.velocity.x, velocity.x, comparison_tolerance(velocity.x, arithmetic_tolerance));
    EXPECT_NEAR(actual.velocity.y, velocity.y, comparison_tolerance(velocity.y, arithmetic_tolerance));
    EXPECT_NEAR(actual.velocity.z, velocity.z, comparison_tolerance(velocity.z, arithmetic_tolerance));
    EXPECT_EQ(actual.sigma, 0.);
    EXPECT_EQ(actual.eotvos, 0.);
    EXPECT_EQ(actual.morton, 0.);

    // Squaring the radius overflows binary64. The complete Stokes ratio is 2/9.
    auto scaled_gravity = options;
    scaled_gravity.gravity_m_per_s2 = {0., 0., -0x1p-500};
    const auto scaled = R::evaluate_algebraic_bubble_slip(0x1p550, 0x1p-600, 0., 1., {}, 0., scaled_gravity);
    EXPECT_DOUBLE_EQ(scaled.speed, 2. / 9.);
    EXPECT_DOUBLE_EQ(scaled.velocity.z, 2. / 9.);

    auto zero_gravity = options;
    zero_gravity.gravity_m_per_s2 = {};
    const auto stationary =
        R::evaluate_algebraic_bubble_slip(radius, liquid_density, gas_density, viscosity, {}, .2, zero_gravity);
    EXPECT_TRUE(stationary.occupied);
    EXPECT_EQ(stationary.speed, 0.);
    EXPECT_EQ(stationary.velocity, (vec3<double>{}));
    EXPECT_EQ(stationary.reynolds, 0.);
    EXPECT_EQ(stationary.drag_coefficient, 0.);
}

TEST(LowMachQbmmAlgebraicSlip, SchillerNaumannCrossesIntoConstantDrag)
{
    constexpr double drag_at_100 = 1.0917310910948732, drag_at_980 = .4414059655426884;
    EXPECT_NEAR(R::algebraic_bubble_drag_coefficient(Drag::SchillerNaumann, 100.), drag_at_100,
        comparison_tolerance(drag_at_100));
    EXPECT_NEAR(R::algebraic_bubble_drag_coefficient(Drag::SchillerNaumann, 980.), drag_at_980,
        comparison_tolerance(drag_at_980));
    EXPECT_DOUBLE_EQ(R::algebraic_bubble_drag_coefficient(Drag::SchillerNaumann, 990.), .44);
    EXPECT_DOUBLE_EQ(R::algebraic_bubble_drag_coefficient(Drag::SchillerNaumann, 1.e4), .44);

    for (const double radius : {.0001, .01})
    {
        SCOPED_TRACE(radius);
        const auto actual = R::evaluate_algebraic_bubble_slip(
            radius, liquid_density, gas_density, viscosity, {}, 0., rise_options(Drag::SchillerNaumann));
        const double reynolds = 2. * radius * liquid_density * actual.speed / viscosity;
        const double buoyancy_per_area =
            4. * (liquid_density - gas_density) * gravity * (2. * radius) / (3. * liquid_density);
        EXPECT_NEAR(
            actual.drag_coefficient * actual.speed * actual.speed, buoyancy_per_area, 5.e-10 * buoyancy_per_area);
        if (radius < .001)
        {
            EXPECT_LT(reynolds, 1.e3);
            EXPECT_TRUE(actual.within_experimental_range);
            const double drag = 24. / reynolds * (1. + .15 * std::pow(reynolds, .687));
            EXPECT_NEAR(actual.drag_coefficient, drag, comparison_tolerance(drag));
        }
        else
        {
            EXPECT_GT(reynolds, 1.e3);
            EXPECT_FALSE(actual.within_experimental_range);
            EXPECT_DOUBLE_EQ(actual.drag_coefficient, .44);
            EXPECT_NEAR(actual.speed, std::sqrt(buoyancy_per_area / .44), 5.e-10);
        }
    }
}

TEST(LowMachQbmmAlgebraicSlip, TomiyamaDragBranchesAndTerminalOrdering)
{
    constexpr std::array models{
        Drag::Tomiyama1998Pure, Drag::Tomiyama1998SlightlyContaminated, Drag::Tomiyama1998FullyContaminated};
    const double deformed = 8. / 3. * 10. / (10. + 4.);
    const std::array low_reynolds{16. * 1.15, 24. * 1.15, 24. * 1.15};
    const std::array capped{.48, .72, 1.0917310910948732};
    std::array<double, models.size()> terminal_speeds{};
    // At this radius the pure and slightly contaminated solutions are on their
    // respective 48/Re and 72/Re branches, above the deformation term.
    constexpr double radius = .0005;
    for (std::size_t i = 0; i < models.size(); ++i)
    {
        const auto model = models[i];
        SCOPED_TRACE(static_cast<int>(model));
        EXPECT_NEAR(R::algebraic_bubble_drag_coefficient(model, 1., .01), low_reynolds[i],
            comparison_tolerance(low_reynolds[i]));
        EXPECT_NEAR(R::algebraic_bubble_drag_coefficient(model, 100., .01), capped[i], comparison_tolerance(capped[i]));
        EXPECT_NEAR(R::algebraic_bubble_drag_coefficient(model, 100., 10.), deformed,
            comparison_tolerance(deformed, arithmetic_tolerance));
        auto options = rise_options(model);
        options.gate = Gate::RejectOutside;
        const auto terminal =
            R::evaluate_algebraic_bubble_slip(radius, liquid_density, gas_density, viscosity, tension, 0., options);
        EXPECT_TRUE(terminal.within_experimental_range);
        const double buoyancy_per_area = 8. * (liquid_density - gas_density) * gravity * radius / (3. * liquid_density);
        EXPECT_NEAR(
            terminal.drag_coefficient * terminal.speed * terminal.speed, buoyancy_per_area, 5e-10 * buoyancy_per_area);
        if (i < 2)
        {
            const double numerator = i == 0 ? 48. : 72.;
            const double expected = buoyancy_per_area * 2. * radius * liquid_density / (numerator * viscosity);
            EXPECT_NEAR(terminal.speed, expected, 2e-10 * expected);
        }
        terminal_speeds[i] = terminal.speed;

        EXPECT_THROW((void) R::evaluate_algebraic_bubble_slip(
                         .00002, liquid_density, gas_density, viscosity, tension, 0., options),
            std::invalid_argument);
        EXPECT_THROW(
            (void) R::evaluate_algebraic_bubble_slip(radius, liquid_density, gas_density, 1e-5, tension, 0., options),
            std::invalid_argument);
    }
    EXPECT_GT(terminal_speeds[0], terminal_speeds[1]);
    EXPECT_GT(terminal_speeds[1], terminal_speeds[2]);
}

TEST(LowMachQbmmAlgebraicSlip, OptionalSurfaceTensionAndInvalidPhysicalInputs)
{
    constexpr double radius = .00002;
    auto iteration_limited = rise_options(Drag::SchillerNaumann);
    iteration_limited.max_iterations = 1;
    EXPECT_THROW((void) R::evaluate_algebraic_bubble_slip(
                     radius, liquid_density, gas_density, viscosity, {}, 0., iteration_limited),
        std::runtime_error);
    for (const auto model : {Drag::Stokes, Drag::SchillerNaumann, Drag::Tomiyama1998Pure,
             Drag::Tomiyama1998SlightlyContaminated, Drag::Tomiyama1998FullyContaminated, Drag::Celata2007})
    {
        SCOPED_TRACE(static_cast<int>(model));
        const auto options = rise_options(model);
        const auto evaluate = [&](std::optional<double> sigma)
        {
            return R::evaluate_algebraic_bubble_slip(
                radius, liquid_density, gas_density, viscosity, sigma, 0., options);
        };
        if (model == Drag::Stokes || model == Drag::SchillerNaumann)
        {
            const auto omitted = evaluate(std::nullopt);
            const auto supplied = evaluate(tension);
            EXPECT_EQ(omitted.speed, supplied.speed);
            EXPECT_EQ(omitted.eotvos, 0.);
            EXPECT_EQ(omitted.morton, 0.);
            const double expected_eotvos = (liquid_density - gas_density) * gravity * 4. * radius * radius / tension;
            const double expected_morton = (liquid_density - gas_density) * gravity * std::pow(viscosity, 4) /
                                           (liquid_density * liquid_density * std::pow(tension, 3));
            EXPECT_NEAR(supplied.eotvos, expected_eotvos, comparison_tolerance(expected_eotvos));
            EXPECT_NEAR(supplied.morton, expected_morton, comparison_tolerance(expected_morton));
        }
        else
            EXPECT_THROW((void) evaluate(std::nullopt), std::invalid_argument);
        EXPECT_THROW((void) evaluate(0.), std::invalid_argument);
        EXPECT_THROW((void) evaluate(-tension), std::invalid_argument);
    }

    const auto options = rise_options(Drag::Stokes);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (const double alpha : {-1e-9, 1., 1.1, nan, inf})
        EXPECT_THROW((void) R::evaluate_algebraic_bubble_slip(
                         radius, liquid_density, gas_density, viscosity, {}, alpha, options),
            std::invalid_argument);
    for (const auto& input : {std::array{0., liquid_density, gas_density, viscosity},
             std::array{inf, liquid_density, gas_density, viscosity}, std::array{radius, 0., gas_density, viscosity},
             std::array{radius, liquid_density, -1., viscosity},
             std::array{radius, liquid_density, liquid_density, viscosity},
             std::array{radius, liquid_density, gas_density, 0.}, std::array{radius, liquid_density, gas_density, nan}})
        EXPECT_THROW((void) R::evaluate_algebraic_bubble_slip(input[0], input[1], input[2], input[3], {}, 0., options),
            std::invalid_argument);

    auto bad_gravity = options;
    bad_gravity.gravity_m_per_s2.y = nan;
    EXPECT_THROW(
        (void) R::evaluate_algebraic_bubble_slip(radius, liquid_density, gas_density, viscosity, {}, 0., bad_gravity),
        std::invalid_argument);
}

TEST(LowMachQbmmAlgebraicSlip, RichardsonZakiUsesAllReynoldsBranches)
{
    EXPECT_DOUBLE_EQ(R::richardson_zaki_exponent(0.), 4.65);
    EXPECT_DOUBLE_EQ(R::richardson_zaki_exponent(std::nextafter(.2, 0.)), 4.65);
    for (const double reynolds : {.2, .5, std::nextafter(1., 0.)})
    {
        SCOPED_TRACE(reynolds);
        const double expected = 4.35 * std::pow(reynolds, -.03);
        EXPECT_NEAR(R::richardson_zaki_exponent(reynolds), expected, comparison_tolerance(expected));
    }
    for (const double reynolds : {1., 10., std::nextafter(500., 0.)})
    {
        SCOPED_TRACE(reynolds);
        const double expected = 4.45 * std::pow(reynolds, -.1);
        EXPECT_NEAR(R::richardson_zaki_exponent(reynolds), expected, comparison_tolerance(expected));
    }
    EXPECT_DOUBLE_EQ(R::richardson_zaki_exponent(500.), 2.39);
    EXPECT_DOUBLE_EQ(R::richardson_zaki_exponent(1000.), 2.39);
}

TEST(LowMachQbmmAlgebraicSlip, RichardsonZakiModesKeepTerminalDiagnosticsAndUseLog1p)
{
    constexpr double radius = .00002, alpha = .2;
    auto options = hindered_stokes();
    const auto evaluate = [&](double fraction)
    {
        return R::evaluate_algebraic_bubble_slip(
            radius, liquid_density, gas_density, viscosity, tension, fraction, options);
    };
    const auto relative = evaluate(alpha);
    const double terminal = stokes_speed(radius, viscosity);
    const double relative_factor = hindrance(alpha), relative_speed = terminal * relative_factor;
    EXPECT_NEAR(relative.terminal_speed, terminal, comparison_tolerance(terminal, arithmetic_tolerance));
    EXPECT_NEAR(relative.speed, relative_speed, comparison_tolerance(relative_speed));
    EXPECT_NEAR(relative.hindrance_factor, relative_factor, comparison_tolerance(relative_factor));
    EXPECT_EQ(relative.richardson_zaki_exponent, 5.);
    EXPECT_EQ(relative.gas_volume_fraction, alpha);
    EXPECT_DOUBLE_EQ(relative.velocity.z, relative.speed);
    EXPECT_EQ(evaluate(0.).hindrance_factor, 1.);
    EXPECT_EQ(evaluate(0.).speed, relative.terminal_speed);

    options.richardson_zaki.mode = R::RichardsonZakiMode::DirectExponent;
    const auto direct = evaluate(alpha);
    const double direct_factor = relative_factor * (1. - alpha), direct_speed = terminal * direct_factor;
    EXPECT_NEAR(direct.hindrance_factor, direct_factor, comparison_tolerance(direct_factor));
    EXPECT_NEAR(direct.speed, direct_speed, comparison_tolerance(direct_speed));
    EXPECT_EQ(direct.terminal_speed, relative.terminal_speed);
    EXPECT_EQ(direct.reynolds, relative.reynolds);
    EXPECT_EQ(direct.eotvos, relative.eotvos);
    EXPECT_EQ(direct.morton, relative.morton);
    EXPECT_EQ(direct.drag_coefficient, relative.drag_coefficient);

    // Forming 1 - alpha in binary64 would round to 1 before exponentiation.
    constexpr double tiny_alpha = 0x1p-55, exponent = 0x1p53;
    options.richardson_zaki.constant_exponent = exponent;
    ASSERT_EQ(1. - tiny_alpha, 1.);
    const double tiny_alpha_factor = std::exp(-.25);
    EXPECT_NEAR(evaluate(tiny_alpha).hindrance_factor, tiny_alpha_factor, comparison_tolerance(tiny_alpha_factor));

    options.richardson_zaki.constant_exponent.reset();
    const auto derived = evaluate(alpha);
    ASSERT_LT(derived.reynolds, .2);
    EXPECT_EQ(derived.richardson_zaki_exponent, 4.65);
    const double derived_factor = std::pow(1. - alpha, 4.65);
    EXPECT_NEAR(derived.hindrance_factor, derived_factor, comparison_tolerance(derived_factor));
}

TEST(LowMachQbmmAlgebraicSlip, ApplicabilityGateUsesTerminalReynoldsAndVoidFractionCap)
{
    auto options = hindered_stokes();
    options.richardson_zaki.maximum_void_fraction = .2;
    const auto evaluate = [&](double radius, double alpha)
    { return R::evaluate_algebraic_bubble_slip(radius, liquid_density, gas_density, viscosity, {}, alpha, options); };
    constexpr double small_radius = .00002, large_radius = .0001;
    EXPECT_TRUE(evaluate(small_radius, .2).within_experimental_range);
    EXPECT_FALSE(evaluate(small_radius, .21).within_experimental_range);
    options.richardson_zaki.maximum_void_fraction.reset();
    const auto high_re = evaluate(large_radius, .9);
    EXPECT_GT(high_re.reynolds, 1.);
    EXPECT_LT(high_re.reynolds * high_re.hindrance_factor, 1.);
    EXPECT_FALSE(high_re.within_experimental_range);
    options.gate = Gate::RejectOutside;
    EXPECT_THROW((void) evaluate(large_radius, .9), std::invalid_argument);
    options.richardson_zaki.maximum_void_fraction = .2;
    EXPECT_THROW((void) evaluate(small_radius, .21), std::invalid_argument);
    EXPECT_NO_THROW((void) evaluate(small_radius, .2));
    options.richardson_zaki.maximum_void_fraction = 1.;
    EXPECT_THROW((void) evaluate(small_radius, .2), std::invalid_argument);
    options.richardson_zaki.maximum_void_fraction.reset();
    options.richardson_zaki.constant_exponent = .9;
    EXPECT_THROW((void) evaluate(small_radius, .2), std::invalid_argument);
}

TEST(LowMachQbmmAlgebraicSlip, CelataWithDisabledHindrancePreservesTheExistingEvaluationExactly)
{
    const vec3<double> acceleration{3., -4., -12.};
    auto options = rise_options(Drag::Celata2007);
    options.gravity_m_per_s2 = acceleration;
    const R::Celata2007SlipOptions legacy{.gravity_m_per_s2 = acceleration};
    for (const double radius : {.0002, .001, .0025})
    {
        SCOPED_TRACE(radius);
        const auto expected =
            R::evaluate_celata2007_slip(radius, liquid_density, gas_density, viscosity, tension, legacy);
        const auto actual =
            R::evaluate_algebraic_bubble_slip(radius, liquid_density, gas_density, viscosity, tension, .3, options);
        EXPECT_EQ(actual.occupied, expected.occupied);
        EXPECT_EQ(actual.velocity, expected.velocity);
        EXPECT_EQ(actual.speed, expected.speed);
        EXPECT_EQ(actual.radius, expected.radius);
        EXPECT_EQ(actual.diameter, expected.diameter);
        EXPECT_EQ(actual.rho_l, expected.rho_l);
        EXPECT_EQ(actual.rho_g, expected.rho_g);
        EXPECT_EQ(actual.mu_l, expected.mu_l);
        EXPECT_EQ(actual.sigma, expected.sigma);
        EXPECT_EQ(actual.reynolds, expected.reynolds);
        EXPECT_EQ(actual.eotvos, expected.eotvos);
        EXPECT_EQ(actual.drag_coefficient, expected.drag_coefficient);
        EXPECT_EQ(actual.within_experimental_range, expected.within_experimental_range);
    }
    options.gate = Gate::RejectOutside;
    EXPECT_THROW(
        (void) R::evaluate_algebraic_bubble_slip(.0025, liquid_density, gas_density, viscosity, tension, .3, options),
        std::invalid_argument);
}

struct QmomColumn
{
    static constexpr double mu = .1;
    static constexpr std::array radii{.0008, .0012};
    static constexpr std::array fractions{.05, .15};
    static constexpr double alpha = fractions[0] + fractions[1];
    static constexpr R::ThermodynamicBounds bounds{250., 500., 60000., 140000.};
    const std::shared_ptr<const R::SpeciesCatalog> catalog = make_catalog();
    const std::shared_ptr<const R::MixtureThermodynamics> liquid = R::make_linear_compressible_mixture_liquid(catalog,
        bounds, [](auto) { return R::LinearCompressibleMixtureLiquid{temperature, pressure, liquid_density, 4000.}; });
    const std::shared_ptr<const R::MixtureThermodynamics> gas =
        R::make_ideal_gas_mixture(catalog, {{20., temperature, energy_per_mol}}, bounds);
    const std::shared_ptr<Flow::Mesh> grid = make_column({0., .5, 1., 1.5});

    Flow::Options options(const std::shared_ptr<const R::QbmmNodeSlipLaw>& law = {}) const
    {
        using Role = Flow::PhaseRole;
        Flow::Options result;
        result.minimum_pressure = bounds.minimum_pressure;
        result.maximum_pressure = bounds.maximum_pressure;
        result.linear.preconditioner = LinearPreconditioner::None;
        result.linear.tolerance = 1e-12;
        result.phase_roles = {
            {Role::BulkLiquid, "carrier"}, {Role::DispersedGas, "fine"}, {Role::DispersedGas, "coarse"}};
        R::QbmmClosureVersions versions;
        if (law)
        {
            result.qbmm_model.family_transport = Model::FamilyTransport::KineticEuler;
            result.qbmm_model.velocity = Model::Velocity::NodeDependentSlip;
            result.qbmm_node_slip_laws = {nullptr, law, law};
            versions.laws.push_back(law->metadata);
        }
        else
            result.qbmm_model.velocity = Model::Velocity::SuppliedPhaseSlip;
        result.qbmm_families.resize(result.phase_roles.size());
        for (std::size_t f = 0; f < radii.size(); ++f)
        {
            const auto& role = result.phase_roles[f + 1];
            result.qbmm_families[f + 1] =
                std::make_shared<const R::QbmmPopulationSchema>(catalog, catalog->fingerprint(), role.identity, role,
                    gas_density * sphere_volume(radii[f]), std::vector<R::QbmmMassFraction>{{species, 1.}}, versions);
        }
        return result;
    }

    Flow::State state(const Flow::Options& options) const
    {
        Flow::State result;
        result.thermodynamic_pressure = pressure;
        result.qbmm_families = {std::nullopt, Flow::qbmm_family_stamp(*options.qbmm_families[1]),
            Flow::qbmm_family_stamp(*options.qbmm_families[2])};
        for (std::size_t c = 0; c < grid->num_owned_cells(); ++c)
        {
            const double volume = grid->cell_volume(static_cast<LO>(c));
            auto& cell = result.cells.emplace_back();
            cell.phases = {{liquid, {(1. - alpha) * volume * liquid_density / molar_mass}, pressure, 0., temperature}};
            cell.phase_numbers = {std::nullopt};
            cell.qbmm_shape = {std::nullopt};
            cell.drift_velocity.resize(options.phase_roles.size());
            for (std::size_t f = 0; f < radii.size(); ++f)
            {
                const double count = fractions[f] * volume / sphere_volume(radii[f]);
                const double moles = fractions[f] * volume * gas_density / molar_mass;
                cell.phases.push_back({gas, {moles}, pressure, moles * energy_per_mol, temperature});
                cell.phase_numbers.push_back(count);
                cell.qbmm_shape.push_back(R::QbmmShapeState{count, count});
            }
        }
        return result;
    }
};

TEST(LowMachQbmmAlgebraicSlip, QmomFamilyPopulatorAndKineticNodesUseTotalGasFraction)
{
    const QmomColumn column;
    check_mpi_ownership(*column.grid, 3);
    const auto options = hindered_stokes();
    const R::AlgebraicQbmmLiquidProperties properties{.mu_l = QmomColumn::mu};
    const auto flow_options = column.options();
    auto state = column.state(flow_options);
    for (std::size_t f = 0; f < QmomColumn::radii.size(); ++f)
    {
        const auto diagnostics =
            R::populate_algebraic_qbmm_family_drift(*column.grid, state, f + 1, flow_options, properties, options);
        EXPECT_EQ(diagnostics.size(), state.cells.size());
        for (std::size_t c = 0; c < diagnostics.size(); ++c)
        {
            const double expected = stokes_speed(QmomColumn::radii[f], QmomColumn::mu) * hindrance(QmomColumn::alpha);
            EXPECT_TRUE(diagnostics[c].occupied);
            EXPECT_NEAR(diagnostics[c].gas_volume_fraction, QmomColumn::alpha, comparison_tolerance(QmomColumn::alpha));
            EXPECT_NEAR(diagnostics[c].radius, QmomColumn::radii[f], comparison_tolerance(QmomColumn::radii[f]));
            EXPECT_NEAR(diagnostics[c].speed, expected, comparison_tolerance(expected));
            EXPECT_EQ(state.cells[c].drift_velocity[f + 1], diagnostics[c].velocity);
        }
    }

    // Fail on one owner after evaluation of the already published valid drift on its peers.
    auto failed = state;
    for (std::size_t c = 0; c < failed.cells.size(); ++c)
        if (column.grid->cell_centroid(static_cast<LO>(c)).z > 1.)
            failed.cells[c].drift_velocity.resize(1);
    const auto snapshot = failed.cells;
    const auto changed_options = rise_options(Drag::Stokes);
    EXPECT_THROW((void) R::populate_algebraic_qbmm_family_drift(
                     *column.grid, failed, 1, flow_options, properties, changed_options),
        std::exception);
    for (std::size_t c = 0; c < failed.cells.size(); ++c)
        EXPECT_EQ(failed.cells[c].drift_velocity, snapshot[c].drift_velocity);

    int callbacks = 0;
    const R::AlgebraicQbmmLiquidProperties checked_properties{
        .mu_l = [&](const R::QbmmNodeSlipInput& input)
        {
            ++callbacks;
            EXPECT_NEAR(input.gas_volume_fraction, QmomColumn::alpha, comparison_tolerance(QmomColumn::alpha));
            return QmomColumn::mu;
        }};
    const auto node_law = R::make_algebraic_qbmm_node_slip_law(column.catalog, checked_properties, options);
    const auto kinetic_options = column.options(node_law);
    Flow flow(column.grid, {column.liquid, column.gas, column.gas}, kinetic_options);
    flow.initialize(column.state(kinetic_options));
    EXPECT_GT(reduce(*column.grid, Teuchos::REDUCE_SUM, callbacks), 0);
    EXPECT_EQ(callbacks == 0, column.grid->num_owned_cells() == 0);
    for (const auto& cell : flow.state().cells)
        for (std::size_t f = 0; f < QmomColumn::radii.size(); ++f)
        {
            const auto& published = cell.qbmm_kinetic_closure.at(f + 1);
            EXPECT_TRUE(published.has_value());
            if (published)
            {
                EXPECT_EQ(published->active_atoms, 1u);
                const double expected =
                    stokes_speed(QmomColumn::radii[f], QmomColumn::mu) * hindrance(QmomColumn::alpha);
                EXPECT_NEAR(published->node_velocities[0].z, expected, comparison_tolerance(expected));
            }
        }
}

struct EqmomColumn
{
    static constexpr double radius = .001, alpha = .2, mu = .1;
    static constexpr double atom_volume = sphere_volume(radius), mass = gas_density * atom_volume;
    const std::shared_ptr<const Flow::Mesh> grid = make_column({0., 2., 4.});
    const std::shared_ptr<const R::SpeciesCatalog> catalog = make_catalog();
    const R::EqmomSolverBinding binding{
        std::make_shared<const R::EqmomPopulationSchema>(catalog, catalog->fingerprint(), "gas",
            Flow::PhaseRoleDescriptor{Flow::PhaseRole::DispersedGas, "gas"}, mass,
            std::vector<R::EqmomMassFraction>{{species, 1.}},
            std::vector<R::EqmomSegmentSpec>{{.5 * mass, 1.5 * mass, R::EqmomKernelKind::Beta, 1, 3, 1}},
            R::EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, R::EqmomUpperBoundaryPolicy::FiniteOutletRequired),
        R::make_ideal_gas_mixture(catalog, {{20., temperature, energy_per_mol}}, {250., 400., 5.e4, 2.e6},
            R::EnergyConvention::IncludesFormationEnergy, gas_constant),
        {}, {}, {}};
    const R::AlgebraicEqmomLiquidProperties liquid{.source = R::AlgebraicLiquidProperties{liquid_density, mu, {}}};

    R::EqmomSolverCell cell(double occupied_volume) const
    {
        R::EqmomSolverCell result;
        result.number = occupied_volume / atom_volume;
        const double moles = result.number * mass / molar_mass;
        result.species_moles = {moles};
        result.internal_energy_J = moles * energy_per_mol;
        result.advected_material_volume_m3 = occupied_volume;
        result.temperature_seed_K = occupied_volume > 0. ? temperature : 0.;
        result.carrier_pressure_pa = pressure;
        R::EqmomExpandedMoments moments{std::vector<double>(binding.schema->total_moment_width())};
        double moment = result.number;
        for (double& value : moments.segment(*binding.schema, 0))
        {
            value = moment;
            moment *= .5;
        }
        result.shape = R::eqmom_pack_moments(*binding.schema, result.number, result.species_moles, moments);
        return result;
    }

    R::EqmomSolverState state() const
    {
        R::EqmomSolverState result{binding};
        for (std::size_t c = 0; c < grid->num_owned_cells(); ++c)
        {
            const auto id = static_cast<LO>(c);
            result.cells.push_back(cell(grid->cell_centroid(id).z < 2. ? alpha * grid->cell_volume(id) : 0.));
        }
        return result;
    }
};

TEST(LowMachQbmmAlgebraicSlip, EqmomSampleAndFamilyUseTheirPhysicalAlpha)
{
    const EqmomColumn column;
    check_mpi_ownership(*column.grid, 2);
    const auto options = hindered_stokes();
    constexpr double bulk_volume = 2., sample_alpha = .35, sample_density = 25.;
    const double expected_terminal = stokes_speed(EqmomColumn::radius, EqmomColumn::mu);
    const double expected_family = expected_terminal * hindrance(EqmomColumn::alpha);
    auto cell = column.cell(EqmomColumn::alpha * bulk_volume);
    cell.advected_material_volume_m3 *= 1.25;
    const R::EqmomSlipSample sample{
        .point = {.physical_mass_kg = sample_density * EqmomColumn::atom_volume, .weight = 2.},
        .radius_m = EqmomColumn::radius,
        .volume_m3 = EqmomColumn::atom_volume,
        .internal_energy_J = sample_density * EqmomColumn::atom_volume * energy_per_mol / molar_mass,
        .absolute_pressure_pa = pressure,
        .temperature_K = temperature,
        .gas_volume_fraction = sample_alpha};
    const auto sample_result =
        R::evaluate_algebraic_eqmom_sample_slip(sample, cell, column.binding, column.liquid, options);
    const double expected_sample_terminal = 2. * (liquid_density - sample_density) * gravity * EqmomColumn::radius *
                                            EqmomColumn::radius / (9. * EqmomColumn::mu);
    EXPECT_EQ(sample_result.gas_volume_fraction, sample_alpha);
    EXPECT_NEAR(sample_result.rho_g, sample_density, comparison_tolerance(sample_density, arithmetic_tolerance));
    const double expected_sample_speed = expected_sample_terminal * hindrance(sample_alpha);
    EXPECT_NEAR(sample_result.speed, expected_sample_speed, comparison_tolerance(expected_sample_speed));
    EXPECT_EQ(R::make_algebraic_eqmom_sample_slip(column.binding, column.liquid, options)(sample, cell),
        sample_result.velocity);

    const auto family =
        R::evaluate_algebraic_eqmom_family_slip(cell, column.binding, bulk_volume, column.liquid, options);
    EXPECT_TRUE(family.occupied);
    EXPECT_NEAR(family.gas_volume_fraction, EqmomColumn::alpha, comparison_tolerance(EqmomColumn::alpha));
    EXPECT_NEAR(family.terminal_speed, expected_terminal, comparison_tolerance(expected_terminal));
    EXPECT_NEAR(family.speed, expected_family, comparison_tolerance(expected_family));
    EXPECT_THROW((void) R::evaluate_algebraic_eqmom_family_slip(cell, column.binding, 0., column.liquid, options),
        std::invalid_argument);

    auto state = column.state();
    for (auto& stock : state.cells)
        stock.advected_material_volume_m3 *= 1.25;
    const auto diagnostics = R::populate_algebraic_eqmom_family_drift(*column.grid, state, column.liquid, options);
    EXPECT_EQ(diagnostics.size(), state.cells.size());
    for (std::size_t c = 0; c < diagnostics.size(); ++c)
    {
        const bool occupied = column.grid->cell_centroid(static_cast<LO>(c)).z < 2.;
        EXPECT_EQ(diagnostics[c].occupied, occupied);
        const double expected_alpha = occupied ? EqmomColumn::alpha : 0.;
        const double expected_speed = occupied ? expected_family : 0.;
        EXPECT_NEAR(diagnostics[c].gas_volume_fraction, expected_alpha, comparison_tolerance(expected_alpha));
        EXPECT_NEAR(diagnostics[c].speed, expected_speed, comparison_tolerance(expected_speed));
        EXPECT_EQ(state.cells[c].drift_velocity, diagnostics[c].velocity);
    }
}

TEST(LowMachQbmmAlgebraicSlip, EqmomFixedKineticCallbackUsesDonorPhysicalVolumeOverCellGeometry)
{
    const EqmomColumn column;
    check_mpi_ownership(*column.grid, 2);
    R::EqmomFaceField carrier(column.grid, 0., "Algebraic EQMOM carrier");
    carrier.sync_ghosts();
    auto state = column.state();
    for (auto& cell : state.cells)
        cell.advected_material_volume_m3 *= 1.25;
    const auto before = R::report_eqmom_state(*column.grid, state);
    const auto model = R::make_algebraic_eqmom_sample_slip(column.binding, column.liquid, hindered_stokes());
    int callbacks = 0;
    const auto slip = [&](const R::EqmomSlipSample& sample, const R::EqmomSolverCell& cell)
    {
        ++callbacks;
        EXPECT_NEAR(sample.gas_volume_fraction, EqmomColumn::alpha, comparison_tolerance(EqmomColumn::alpha));
        return model(sample, cell);
    };
    constexpr double dt = .02;
    const auto trial =
        R::advance_eqmom_fixed(carrier, state, dt, {.scheme = R::EqmomTransportScheme::KineticEuler, .slip = slip});
    EXPECT_GT(reduce(*column.grid, Teuchos::REDUCE_SUM, callbacks), 0);
    if (column.grid->num_owned_cells() == 0)
        EXPECT_EQ(callbacks, 0);
    EXPECT_EQ(trial.euler_stages, 1u);

    double upward_count = 0.;
    for (std::size_t c = 0; c < trial.state.cells.size(); ++c)
        if (column.grid->cell_centroid(static_cast<LO>(c)).z > 2.)
            upward_count += trial.state.cells[c].number;
    const double expected =
        before.number * stokes_speed(EqmomColumn::radius, EqmomColumn::mu) * hindrance(EqmomColumn::alpha) * dt / 2.;
    EXPECT_NEAR(reduce(*column.grid, Teuchos::REDUCE_SUM, upward_count), expected, 2e-11 * expected);
    const auto after = R::report_eqmom_state(*column.grid, trial.state);
    EXPECT_NEAR(after.mass_kg, before.mass_kg, 2e-12 * before.mass_kg);
    EXPECT_NEAR(after.number, before.number, 2e-12 * before.number);
    EXPECT_NEAR(after.internal_energy_J, before.internal_energy_J, 2e-12 * before.internal_energy_J);

    auto invalid = state;
    invalid.time_s = .4;
    invalid.step = 7;
    int bad_owner = 0;
    for (std::size_t c = 0; c < invalid.cells.size(); ++c)
    {
        const auto id = static_cast<LO>(c);
        if (column.grid->cell_centroid(id).z < 2.)
        {
            const double bulk_volume = column.grid->cell_volume(id);
            invalid.cells[c] = column.cell(1.1 * bulk_volume);
            // Only the recovered EOS volume violates the alpha constraint.
            invalid.cells[c].advected_material_volume_m3 = EqmomColumn::alpha * bulk_volume;
            EXPECT_THROW((void) R::evaluate_algebraic_eqmom_family_slip(
                             invalid.cells[c], column.binding, bulk_volume, column.liquid, hindered_stokes()),
                std::invalid_argument);
            ++bad_owner;
        }
    }
    EXPECT_EQ(reduce(*column.grid, Teuchos::REDUCE_SUM, bad_owner), 1);
    const auto snapshot = invalid.cells;
    callbacks = 0;
    const auto advance_invalid = [&]
    {
        (void) R::advance_eqmom_fixed(
            carrier, invalid, dt, {.scheme = R::EqmomTransportScheme::KineticEuler, .slip = slip});
    };
    if (bad_owner)
        EXPECT_THROW(advance_invalid(), std::invalid_argument);
    else
        EXPECT_THROW(advance_invalid(), std::runtime_error);
    EXPECT_EQ(callbacks, 0);
    EXPECT_DOUBLE_EQ(invalid.time_s, .4);
    EXPECT_EQ(invalid.step, 7u);
    for (std::size_t c = 0; c < invalid.cells.size(); ++c)
    {
        EXPECT_EQ(invalid.cells[c].species_moles, snapshot[c].species_moles);
        EXPECT_EQ(invalid.cells[c].number, snapshot[c].number);
        EXPECT_EQ(invalid.cells[c].advected_material_volume_m3, snapshot[c].advected_material_volume_m3);
        EXPECT_EQ(invalid.cells[c].drift_velocity, snapshot[c].drift_velocity);
    }
}
} // namespace
