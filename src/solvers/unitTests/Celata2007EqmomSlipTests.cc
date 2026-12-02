#include "equations/ReactingGasProperties.hh"
#include "solvers/LowMachQbmmCelata2007Slip.hh"

#include <Teuchos_CommHelpers.hpp>
#include <Tpetra_Core.hpp>
#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <memory>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
using LO = LowMachMixtureSolver::Pack::local_ordinal_type;

constexpr SpeciesId species = 47;
constexpr double pressure = 101325., temperature = 330., temperature_seed = 290.;
constexpr double molar_mass = .028, gas_constant = 8.31446261815324;
constexpr double specific_energy = 200. / molar_mass;
constexpr double gas_density = pressure * molar_mass / (gas_constant * temperature);
constexpr double liquid_density = 998., viscosity = .001, tension = .072;
constexpr std::array radii{.001, .002};
constexpr std::array counts{3., 1.};
const Celata2007EqmomLiquidProperties constant_liquid{
    .source = Celata2007LiquidProperties{liquid_density, viscosity, tension}};
const Celata2007SlipOptions axial_rise{.gravity_m_per_s2 = {0., 0., -9.80665}};

constexpr double sphere_volume(double radius)
{
    return 4. * std::numbers::pi * radius * radius * radius / 3.;
}

constexpr double radius_mass(double radius)
{
    return gas_density * sphere_volume(radius);
}

EqmomSolverBinding make_binding(bool mixed = false)
{
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{species, "gas", molar_mass, {{"G", 1}}, {SpeciesPhase::Dispersed}}});
    const double mass = radius_mass(radii.front());
    const EqmomSegmentSpec first = mixed ? EqmomSegmentSpec{0., 2. * mass, EqmomKernelKind::Beta, 2, 3, 1,
                                               EqmomCoordinateKind::CubeRootPhysicalMass}
                                         : EqmomSegmentSpec{.5 * mass, 2. * mass, EqmomKernelKind::Beta, 1, 3, 1};
    return {std::make_shared<const EqmomPopulationSchema>(catalog, catalog->fingerprint(), "Celata gas",
                LowMachMixtureSolver::PhaseRoleDescriptor{LowMachMixtureSolver::PhaseRole::DispersedGas, "Celata gas"},
                mass, std::vector<EqmomMassFraction>{{species, 1.}},
                std::vector<EqmomSegmentSpec>{first, {2. * mass, 10. * mass, EqmomKernelKind::Beta, 1, 3, 2}},
                mixed ? EqmomLowerBoundaryPolicy::OpenZero : EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum,
                EqmomUpperBoundaryPolicy::FiniteOutletRequired),
        make_ideal_gas_mixture(catalog, {{20., temperature, 200.}}, {250., 400., 5.e4, 2.e6},
            EnergyConvention::IncludesFormationEnergy, gas_constant),
        {}, {}, {}};
}

EqmomSolverCell make_cell(const EqmomSolverBinding& binding, double scale = 1.)
{
    EqmomExpandedMoments moments{std::vector<double>(binding.schema->total_moment_width())};
    EqmomSolverCell cell;
    double mass = 0.;
    for (std::size_t r = 0; r < radii.size(); ++r)
    {
        const double atom_mass = radius_mass(radii[r]);
        const auto& segment = binding.schema->segments()[r];
        const double y = segment.coordinate == EqmomCoordinateKind::CubeRootPhysicalMass
                             ? std::cbrt(atom_mass / segment.upper_mass_kg)
                             : (atom_mass - segment.lower_mass_kg) / binding.schema->segment_physical_scale_kg(r);
        double moment = scale * counts[r];
        cell.number += moment;
        mass += moment * atom_mass;
        for (double& value : moments.segment(*binding.schema, r))
        {
            value = moment;
            moment *= y;
        }
    }
    cell.species_moles = {mass / molar_mass};
    cell.internal_energy_J = mass * specific_energy;
    cell.advected_material_volume_m3 = mass / gas_density;
    cell.temperature_seed_K = scale > 0. ? temperature_seed : 0.;
    cell.carrier_pressure_pa = pressure;
    cell.shape = eqmom_pack_moments(*binding.schema, cell.number, cell.species_moles, moments);
    return cell;
}

std::shared_ptr<EqmomMesh> make_column(ArrReal z)
{
    const auto ranks = static_cast<std::size_t>(Tpetra::getDefaultComm()->getSize());
    return std::make_shared<EqmomMesh>(
        std::make_shared<EqmomMesh::Cartesian>(Vec3D<ArrReal>{ArrReal{0., 1.}, ArrReal{0., 1.}, std::move(z)}),
        EqmomMesh::DistributionOptions{
            .allow_empty_partitions = true, .orthogonal_partitions = std::array<std::size_t, 3>{1, 1, ranks}});
}

double global_sum(const EqmomMesh& mesh, double local)
{
    double total = 0.;
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local, &total);
    return total;
}

TEST(Celata2007EqmomSlipTest, SampleDensityLiquidProvidersAndKineticFactory)
{
    auto binding = make_binding();
    const auto cell = make_cell(binding);
    const Celata2007SlipOptions options{.gravity_m_per_s2 = {3., -4., -12.}};
    constexpr double radius = .0015, sample_density = 25., gravity = 13.;
    const EqmomSlipSample sample{.point = {.physical_mass_kg = sample_density * sphere_volume(radius), .weight = 2.},
        .radius_m = radius,
        .volume_m3 = sphere_volume(radius),
        .internal_energy_J = sample_density * sphere_volume(radius) * specific_energy,
        .absolute_pressure_pa = 125000.,
        .temperature_K = temperature};

    const auto fixed = evaluate_celata2007_eqmom_sample_slip(sample, cell, binding, constant_liquid, options);
    const auto rise = BubbleGasPhysics::celata2007_bubble_rise_velocity(
        radius, liquid_density, sample_density, viscosity, tension, gravity);
    ASSERT_TRUE(rise.converged);
    EXPECT_TRUE(fixed.occupied);
    EXPECT_DOUBLE_EQ(fixed.radius, radius);
    EXPECT_DOUBLE_EQ(fixed.diameter, 2. * radius);
    EXPECT_DOUBLE_EQ(fixed.rho_g, sample_density);
    EXPECT_DOUBLE_EQ(fixed.rho_l, liquid_density);
    EXPECT_DOUBLE_EQ(fixed.mu_l, viscosity);
    EXPECT_DOUBLE_EQ(fixed.sigma, tension);
    EXPECT_DOUBLE_EQ(fixed.speed, rise.velocity);
    EXPECT_DOUBLE_EQ(fixed.reynolds, rise.reynolds);
    EXPECT_DOUBLE_EQ(fixed.eotvos, rise.eotvos);
    EXPECT_DOUBLE_EQ(fixed.drag_coefficient, rise.drag_coefficient);
    EXPECT_EQ(fixed.within_experimental_range, rise.within_experimental_range);
    EXPECT_DOUBLE_EQ(fixed.velocity.x, -3. * rise.velocity / gravity);
    EXPECT_DOUBLE_EQ(fixed.velocity.y, 4. * rise.velocity / gravity);
    EXPECT_DOUBLE_EQ(fixed.velocity.z, 12. * rise.velocity / gravity);

    constexpr double tension_slope = 1.e-4;
    binding.surface_tension = std::make_shared<const SurfaceTensionLaw>("Celata test temperature law", 1, 250., 400.,
        false, [](double t) { return SurfaceTensionPoint{tension + (t - 300.) * tension_slope, tension_slope}; });
    const auto evaluate_liquid = [&cell](const EqmomSolverCell& donor, double t)
    {
        EXPECT_EQ(&donor, &cell);
        EXPECT_NEAR(t, temperature, 1.e-11);
        return Celata2007LiquidProperties{1000., .002, std::nullopt};
    };
    const Celata2007EqmomLiquidProperties supplied{.source = evaluate_liquid};
    const auto evaluated = evaluate_celata2007_eqmom_sample_slip(sample, cell, binding, supplied, options);
    const auto callback = make_celata2007_eqmom_sample_slip(binding, supplied, options);
    const auto velocity = callback(sample, cell);
    EXPECT_DOUBLE_EQ(evaluated.rho_l, 1000.);
    EXPECT_DOUBLE_EQ(evaluated.mu_l, .002);
    EXPECT_DOUBLE_EQ(evaluated.sigma, tension + (temperature - 300.) * tension_slope);
    EXPECT_DOUBLE_EQ(evaluated.rho_g, sample_density);
    EXPECT_DOUBLE_EQ(velocity.x, evaluated.velocity.x);
    EXPECT_DOUBLE_EQ(velocity.y, evaluated.velocity.y);
    EXPECT_DOUBLE_EQ(velocity.z, evaluated.velocity.z);
    EXPECT_DOUBLE_EQ(
        evaluate_celata2007_eqmom_sample_slip(sample, cell, binding, constant_liquid, options).sigma, tension);

    auto sample_without_temperature = sample;
    sample_without_temperature.temperature_K = 0.;
    const auto fallback =
        evaluate_celata2007_eqmom_sample_slip(sample_without_temperature, cell, binding, supplied, options);
    EXPECT_NEAR(fallback.sigma, evaluated.sigma, 1.e-14);
}

TEST(Celata2007EqmomSlipTest, FamilyRadiusUsesRecoveredVolumeAndWeightedArea)
{
    for (const bool mixed : {false, true})
    {
        SCOPED_TRACE(mixed);
        const auto binding = make_binding(mixed);
        auto cell = make_cell(binding);
        cell.advected_material_volume_m3 *= 1.25;
        const auto evaluate_liquid = [](const EqmomSolverCell& stock, double t)
        {
            EXPECT_GT(stock.number, 0.);
            EXPECT_NEAR(t, temperature, 1.e-11);
            return Celata2007LiquidProperties{liquid_density, viscosity, tension};
        };
        const Celata2007EqmomLiquidProperties liquid{.source = evaluate_liquid};
        const double volume = counts[0] * sphere_volume(radii[0]) + counts[1] * sphere_volume(radii[1]);
        const double area = 4. * std::numbers::pi * (counts[0] * radii[0] * radii[0] + counts[1] * radii[1] * radii[1]);
        const auto volume_mean = evaluate_celata2007_eqmom_family_slip(cell, binding, liquid, axial_rise);
        const auto sauter_mean = evaluate_celata2007_eqmom_family_slip(
            cell, binding, liquid, axial_rise, Celata2007FamilyRadiusMode::SauterMean);
        EXPECT_TRUE(volume_mean.occupied);
        EXPECT_TRUE(sauter_mean.occupied);
        const double expected_radius = std::cbrt(3. * volume / (4. * std::numbers::pi * (counts[0] + counts[1])));
        EXPECT_NEAR(
            volume_mean.radius, expected_radius, 512 * std::numeric_limits<double>::epsilon() * expected_radius);
        EXPECT_NEAR(sauter_mean.radius, 3. * volume / area,
            512 * std::numeric_limits<double>::epsilon() * (3. * volume / area));
        EXPECT_GT(sauter_mean.radius, volume_mean.radius);
        EXPECT_NEAR(volume_mean.rho_g, gas_density, 1.e-12);
        EXPECT_NEAR(sauter_mean.rho_g, gas_density, 1.e-12);

        const auto empty = make_cell(binding, 0.);
        for (const auto mode : {Celata2007FamilyRadiusMode::VolumeMean, Celata2007FamilyRadiusMode::SauterMean})
        {
            const auto vacant = evaluate_celata2007_eqmom_family_slip(empty, binding, liquid, axial_rise, mode);
            EXPECT_FALSE(vacant.occupied);
            EXPECT_EQ(vacant.radius, 0.);
            EXPECT_EQ(vacant.speed, 0.);
            EXPECT_EQ(vacant.velocity.z, 0.);
        }
    }
}

TEST(Celata2007EqmomSlipTest, WallProjectionKeepsOnlyTheNamedCapOpen)
{
    for (const bool mixed : {false, true})
    {
        SCOPED_TRACE(mixed);
        const auto mesh = make_column({0., 1., 2., 3.});
        EqmomSolverState state{make_binding(mixed)};
        state.cells.assign(mesh->num_owned_cells(), make_cell(state.binding));
        const Celata2007SlipOptions options{.gravity_m_per_s2 = {3., -4., -12.}};
        using enum Celata2007WallPolicy;
        constexpr auto mode = Celata2007FamilyRadiusMode::VolumeMean;
        const auto raw = populate_celata2007_eqmom_family_drift(*mesh, state, constant_liquid, options);
        const auto check_published = [&](const auto& diagnostics, bool project, bool open_top)
        {
            ASSERT_EQ(diagnostics.size(), state.cells.size());
            for (std::size_t c = 0; c < state.cells.size(); ++c)
            {
                const auto z = mesh->cell_centroid(static_cast<LO>(c)).z;
                const bool axial_wall = z < 1. || (!open_top && z > 2.);
                const auto& terminal = diagnostics[c].velocity;
                ASSERT_TRUE(state.cells[c].drift_velocity.has_value());
                const auto& published = *state.cells[c].drift_velocity;
                EXPECT_LT(terminal.x, 0.);
                EXPECT_GT(terminal.y, 0.);
                EXPECT_GT(terminal.z, 0.);
                EXPECT_EQ(published.x, project ? 0. : terminal.x);
                EXPECT_EQ(published.y, project ? 0. : terminal.y);
                EXPECT_EQ(published.z, project && axial_wall ? 0. : terminal.z);
            }
        };
        check_published(raw, false, false);
        const auto closed = populate_celata2007_eqmom_family_drift(
            *mesh, state, constant_liquid, options, mode, ZeroNormalAtImpermeableWalls);
        check_published(closed, true, false);
        const auto open = populate_celata2007_eqmom_family_drift(
            *mesh, state, constant_liquid, options, mode, ZeroNormalAtImpermeableWalls, "zmax");
        check_published(open, true, true);

        const auto accepted = state.cells;
        for (std::size_t c = 0; c < state.cells.size(); ++c)
            if (mesh->cell_centroid(static_cast<LO>(c)).z > 2.)
                state.cells[c].velocity.z = 1.;
        const auto fail_on_top = [](const EqmomSolverCell& cell, double)
        {
            if (cell.velocity.z == 1.)
                throw std::runtime_error("Intentional failure in the top cell");
            return Celata2007LiquidProperties{liquid_density, viscosity, tension};
        };
        const Celata2007EqmomLiquidProperties failing{.source = fail_on_top};
        // The raw policy would change the accepted projected drift in the other cells.
        EXPECT_THROW((void) populate_celata2007_eqmom_family_drift(*mesh, state, failing, options), std::runtime_error);
        for (std::size_t c = 0; c < state.cells.size(); ++c)
        {
            ASSERT_TRUE(state.cells[c].drift_velocity && accepted[c].drift_velocity);
            EXPECT_EQ(state.cells[c].drift_velocity->x, accepted[c].drift_velocity->x);
            EXPECT_EQ(state.cells[c].drift_velocity->y, accepted[c].drift_velocity->y);
            EXPECT_EQ(state.cells[c].drift_velocity->z, accepted[c].drift_velocity->z);
        }
    }
}

TEST(Celata2007EqmomSlipTest, FixedGridKineticEulerAndSSPRK2TransportConservatively)
{
    const auto mesh = make_column({0., 1., 2.});
    EqmomFaceField carrier(mesh, 0., "Celata EQMOM carrier");
    carrier.sync_ghosts();
    EqmomSolverState state{make_binding()};
    for (std::size_t c = 0; c < mesh->num_owned_cells(); ++c)
        state.cells.push_back(make_cell(state.binding, mesh->cell_centroid(static_cast<LO>(c)).z < 1. ? 1. : 0.));
    const auto before = report_eqmom_state(*mesh, state);

    const auto evaluate_liquid = [](const EqmomSolverCell& cell, double t)
    {
        EXPECT_DOUBLE_EQ(cell.temperature_seed_K, temperature_seed);
        EXPECT_NEAR(t, temperature, 1.e-11);
        return Celata2007LiquidProperties{liquid_density, viscosity, tension};
    };
    const Celata2007EqmomLiquidProperties liquid{.source = evaluate_liquid};
    const auto sample_slip = make_celata2007_eqmom_sample_slip(state.binding, liquid, axial_rise);
    constexpr double dt = .02;
    const auto kinetic =
        advance_eqmom_fixed(carrier, state, dt, {.scheme = EqmomTransportScheme::KineticEuler, .slip = sample_slip});
    EXPECT_EQ(kinetic.euler_stages, 1u);
    double local_upward_count = 0.;
    for (const LO face : carrier.owned_face_ids())
    {
        const auto& receipt = kinetic.owned_faces[static_cast<std::size_t>(face)];
        if (!mesh->is_interior_face(face))
        {
            EXPECT_EQ(receipt.forward.mass_kg, 0.);
            EXPECT_EQ(receipt.backward.mass_kg, 0.);
            continue;
        }
        const bool forward_is_up = mesh->face_area_vector(face).z > 0.;
        const auto& exported = forward_is_up ? receipt.forward : receipt.backward;
        const auto& opposite = forward_is_up ? receipt.backward : receipt.forward;
        EXPECT_EQ(opposite.mass_kg, 0.);
        for (std::size_t r = 0; r < radii.size(); ++r)
        {
            const auto rise = BubbleGasPhysics::celata2007_bubble_rise_velocity(
                radii[r], liquid_density, gas_density, viscosity, tension, 9.80665);
            const double expected = counts[r] * rise.velocity * dt;
            const double advected = exported.moments.segment(*state.binding.schema, r)[0];
            EXPECT_NEAR(advected, expected, 1.e-12);
            local_upward_count += advected;
        }
    }
    const double upward_count = global_sum(*mesh, local_upward_count);
    EXPECT_GT(upward_count, 0.);

    (void) populate_celata2007_eqmom_family_drift(*mesh, state, constant_liquid, axial_rise);
    const auto linear = advance_eqmom_fixed(
        carrier, state, dt, {.scheme = EqmomTransportScheme::RealizableLinearSSPRK2, .use_supplied_drift = true});
    EXPECT_EQ(linear.euler_stages, 2u);
    for (const auto* result : {&kinetic, &linear})
    {
        const auto after = report_eqmom_state(*mesh, result->state);
        EXPECT_DOUBLE_EQ(result->state.time_s, dt);
        EXPECT_EQ(result->state.step, 1u);
        EXPECT_NEAR(after.mass_kg, before.mass_kg, 1.e-12 * before.mass_kg);
        EXPECT_NEAR(after.number, before.number, 1.e-12 * before.number);
        EXPECT_NEAR(after.internal_energy_J, before.internal_energy_J, 1.e-12 * before.internal_energy_J);
        EXPECT_NEAR(after.advected_material_volume_m3, before.advected_material_volume_m3,
            1.e-12 * before.advected_material_volume_m3);
        double local_arrived = 0.;
        for (std::size_t c = 0; c < result->state.cells.size(); ++c)
        {
            if (mesh->cell_centroid(static_cast<LO>(c)).z > 1.)
                local_arrived += result->state.cells[c].number;
        }
        const double arrived = global_sum(*mesh, local_arrived);
        EXPECT_GT(arrived, 0.);
        EXPECT_LT(arrived, before.number);
        if (result == &kinetic)
            EXPECT_NEAR(arrived, upward_count, 1.e-12);
    }
}
} // namespace
} // namespace SimpleFluid::Reacting
