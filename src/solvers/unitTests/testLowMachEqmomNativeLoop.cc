/** @file testLowMachEqmomNativeLoop.cc
 * @brief Public standalone and analytical oracles for native Low-Mach sectional EQMOM.
 */
#include "MoM/EqmomThermalReplay.hh"
#include "solvers/LowMachEqmom.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/unitTests/EqmomV3HandoffFixtures.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_CommHelpers.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <string>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
const auto environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);
using Flow = LowMachMixtureSolver;
using Coupler = ReactingMixtureCoupler;
using Vector = Flow::Vector;
using LO = Flow::Pack::local_ordinal_type;
using Scheme = EqmomTransportScheme;
constexpr SpeciesId dissolved_species = 2;
constexpr std::size_t liquid_phase = 0, bubble_phase = 1, carrier_phase = 2;
constexpr double initial_pressure = 8., initial_temperature = 2., heat_capacity = 2., reference_energy = -.125;
constexpr double liquid_density = 16., tension = .125, dt = .125;
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr char family_name[] = "sectional vapor";
constexpr ThermodynamicBounds bounds{.25, 12., .125, 128.};
const std::array roles{Flow::PhaseRoleDescriptor{Flow::PhaseRole::BulkLiquid, "solution"},
    Flow::PhaseRoleDescriptor{Flow::PhaseRole::DispersedGas, family_name},
    Flow::PhaseRoleDescriptor{Flow::PhaseRole::BulkGas, "carrier"}};

int ranks()
{
    return Tpetra::getDefaultComm()->getSize();
}

template<class T> T sum(const Flow::Mesh& mesh, T value)
{
    T total{};
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &value, &total);
    return total;
}

void relative(double actual, double expected, double scale = 0., double tolerance = 6e-9)
{
    EXPECT_NEAR(actual, expected, tolerance * std::max(std::abs(expected), std::abs(scale)));
}

void vector_near(Vector actual, Vector expected, double scale, double tolerance = 6e-9)
{
    for (std::size_t j = 0; j < 3; ++j)
        relative(actual.component(j), expected.component(j), scale, tolerance);
}

void check_moments(const EqmomPopulationSchema& family, const EqmomExpandedMoments& actual,
    const EqmomExpandedMoments& expected, double tolerance = 6e-9)
{
    ASSERT_EQ(actual.moments.size(), expected.moments.size());
    for (std::size_t s = 0; s < family.segments().size(); ++s)
    {
        const auto a = actual.segment(family, s);
        const auto e = expected.segment(family, s);
        for (std::size_t k = 0; k < e.size(); ++k)
        {
            SCOPED_TRACE(testing::Message() << "segment " << s << " order " << k);
            relative(a[k], e[k], e[0], tolerance);
        }
    }
}

std::shared_ptr<Flow::Mesh> grid(ArrReal z, ArrReal x = {0., 1.})
{
    Flow::Mesh::DistributionOptions partitions;
    partitions.allow_empty_partitions = true;
    partitions.orthogonal_partitions = std::array<std::size_t, 3>{1, 1, static_cast<std::size_t>(ranks())};
    return std::make_shared<Flow::Mesh>(
        std::make_shared<Flow::Mesh::Cartesian>(Vec3D<ArrReal>{std::move(x), ArrReal{0., 1.}, std::move(z)}),
        partitions);
}

std::vector<double> owned_volumes(const Flow::Mesh& mesh)
{
    std::vector<double> volumes;
    for (std::size_t c = 0; c < mesh.num_owned_cells(); ++c)
        volumes.push_back(mesh.cell_volume(static_cast<LO>(c)));
    return volumes;
}

EqmomSegmentSpec beta(double lower = .125, double upper = 1., std::uint32_t nodes = 2, std::uint32_t tag = 0)
{
    return {lower, upper, EqmomKernelKind::Beta, nodes, 4, tag};
}

EqmomSegmentSpec gamma(double lower = 1., std::uint32_t tag = 1)
{
    return {lower, infinity, EqmomKernelKind::ShiftedGamma, 2, 4, tag};
}

// Analytic ideal-gas sphere at specified temperature with p_g = p_l + 2*sigma/r.
double sphere_volume(double mass, double temperature, double pressure, double sigma)
{
    constexpr double factor = 4. * std::numbers::pi / 3.;
    const double rhs = mass * temperature / factor;
    double low = 0., high = std::cbrt(rhs / pressure);
    for (int i = 0; i < 64; ++i)
    {
        const double radius = std::midpoint(low, high);
        if (radius * radius * (pressure * radius + 2 * sigma) < rhs)
            low = radius;
        else
            high = radius;
    }
    const double r = std::midpoint(low, high);
    return factor * r * r * r;
}

struct Seed
{
    std::vector<QbmmAtom> bubbles; // Weight and mass in kg/bubble (schema mass scale is 1 kg).
    Vector velocity{}, drift{};
    double liquid_moles = 0, dissolved_moles = 0;
};

struct Problem
{
    std::shared_ptr<Flow::Mesh> mesh;
    std::shared_ptr<const SpeciesCatalog> catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{1, "solvent", 1., {{"L", 1.}}, {SpeciesPhase::Liquid}},
            {dissolved_species, "vapor", 1., {{"V", 1.}}, {SpeciesPhase::Dissolved, SpeciesPhase::Dispersed}},
            {3, "carrier", 1., {{"G", 1.}}, {SpeciesPhase::Resolved}}});
    std::shared_ptr<const MixtureThermodynamics> gas = make_ideal_gas_mixture(catalog,
        std::vector<IdealGasCaloricSpecies>(3, {heat_capacity, initial_temperature, reference_energy}), bounds,
        EnergyConvention::IncludesFormationEnergy, 1.);
    std::shared_ptr<const MixtureThermodynamics> liquid = make_linear_compressible_mixture_liquid(catalog, bounds,
        [](std::span<const double>)
        {
            return LinearCompressibleMixtureLiquid{
                initial_temperature, initial_pressure, liquid_density, heat_capacity, 0., 0., reference_energy, 0., 0.};
        });
    std::shared_ptr<const EqmomPopulationSchema> family;
    std::shared_ptr<Flow> flow;
    std::shared_ptr<const SurfaceTensionLaw> surface;
    std::shared_ptr<const PartialMolarEnthalpyLaw> liquid_enthalpy, gas_enthalpy;
    Flow::Options options;
    Flow::State initial;
    EqmomSolverState standalone_initial;

    Problem(std::shared_ptr<Flow::Mesh> input, const std::function<Seed(Vector)>& seed,
        Scheme scheme = Scheme::NativeImplicit, bool supplied_drift = false, bool capillary = false,
        std::vector<EqmomSegmentSpec> segments = {beta(), gamma()})
        : mesh(std::move(input))
    {
        const auto lower = segments.front().lower_mass_kg == 0. ? EqmomLowerBoundaryPolicy::OpenZero
                                                                : EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum;
        const auto upper = std::isfinite(segments.back().upper_mass_kg) ? EqmomUpperBoundaryPolicy::FiniteOutletRequired
                                                                        : EqmomUpperBoundaryPolicy::Unbounded;
        family = std::make_shared<const EqmomPopulationSchema>(catalog, catalog->fingerprint(), family_name,
            roles[bubble_phase], 1., std::vector<EqmomMassFraction>{{1, 0.}, {dissolved_species, 1.}, {3, 0.}},
            std::move(segments), lower, upper, eqmom_test::centered_versions);
        options.phase_roles.assign(roles.begin(), roles.end());
        options.eqmom_families = {nullptr, family, nullptr};
        options.eqmom_model.scheme = scheme;
        options.eqmom_model.use_supplied_drift = supplied_drift;
        options.minimum_pressure = 2.;
        options.maximum_pressure = 32.;
        options.linear.preconditioner = LinearPreconditioner::None;
        options.linear.tolerance = 1e-12;
        if (capillary)
        {
            surface = std::make_shared<const SurfaceTensionLaw>(
                make_constant_surface_tension_law(tension, "native-loop constant tension", 1, .25, 12.));
            options.eqmom_surface_tension_laws = {nullptr, surface, nullptr};
            options.eqmom_model.capillary_domain = {true, true};
        }
        liquid_enthalpy = partial_enthalpy(false);
        gas_enthalpy = partial_enthalpy(true);
        standalone_initial.binding = {family, gas, surface, options.eqmom_model.capillary_domain};
        initial.thermodynamic_pressure = initial_pressure;
        for (std::size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            const auto start = seed(mesh->cell_centroid(cell));
            double count = 0., mass = 0., bubble_volume = 0.;
            for (const auto [number, kg] : start.bubbles)
            {
                count += number;
                mass += number * kg;
                bubble_volume +=
                    number * sphere_volume(kg, initial_temperature, initial_pressure, capillary ? tension : 0.);
            }
            const double liquid_mass = start.liquid_moles + start.dissolved_moles;
            const double carrier_moles = (mesh->cell_volume(cell) - liquid_mass / liquid_density - bubble_volume) *
                                         initial_pressure / initial_temperature;
            EXPECT_GT(carrier_moles, 0.);
            auto& row = initial.cells.emplace_back();
            row.phases = {{liquid, {start.liquid_moles, start.dissolved_moles, 0.}, initial_pressure,
                              liquid_mass * reference_energy, liquid_mass == 0. ? 0. : initial_temperature},
                {gas, {0., mass, 0.}, initial_pressure, mass * reference_energy,
                    count == 0. ? 0. : initial_temperature},
                {gas, {0., 0., carrier_moles}, initial_pressure, carrier_moles * reference_energy,
                    initial_temperature}};
            row.phase_numbers = {std::nullopt, count, std::nullopt};
            const auto shape = eqmom_migrate_mass_pivots(*family, count, row.phases[bubble_phase].moles, start.bubbles);
            row.eqmom_shape = {std::nullopt, shape, std::nullopt};
            row.velocity = start.velocity;
            if (supplied_drift)
                row.drift_velocity = {Vector{}, start.drift, Vector{}};
            standalone_initial.cells.push_back({row.phases[bubble_phase].moles, count, mass * reference_energy, shape,
                bubble_volume, start.velocity, supplied_drift ? std::optional(start.drift) : std::nullopt,
                row.phases[bubble_phase].temperature, initial_pressure});
        }
    }

    std::shared_ptr<const PartialMolarEnthalpyLaw> partial_enthalpy(bool gas_phase) const
    {
        return std::make_shared<const PartialMolarEnthalpyLaw>(PartialMolarEnthalpyLaw{
            {gas_phase ? "ideal vapor enthalpy" : "incompressible solution enthalpy", 1, catalog->fingerprint()},
            bounds, [gas_phase](double t, double p, std::span<const double>)
            {
                const double enthalpy =
                    reference_energy + heat_capacity * (t - initial_temperature) + (gas_phase ? t : p / liquid_density);
                return PartialMolarEnthalpyPoint{std::vector(3, enthalpy),
                    std::vector(3, heat_capacity + (gas_phase ? 1. : 0.)),
                    std::vector(3, gas_phase ? 0. : 1. / liquid_density)};
            }});
    }

    void initialize()
    {
        flow = std::make_shared<Flow>(mesh, std::vector{liquid, gas, gas}, options);
        flow->initialize(initial);
    }

    void broaden_transport_seeds()
    {
        for (std::size_t c = 0; c < initial.cells.size(); ++c)
        {
            auto& stock = standalone_initial.cells[c];
            if (stock.number == 0.)
                continue;
            // Uniform Beta and shifted Gamma with local mean one and width 1/8 have the same kg and count
            // as the seed atoms. Both supports have five resolved raw orders for vacuum transport.
            EqmomExpandedMoments raw{std::vector<double>(family->total_moment_width())};
            auto first = raw.segment(*family, 0);
            auto second = raw.segment(*family, 1);
            double gamma_moment = .125;
            for (std::size_t k = 0; k < first.size(); ++k)
            {
                first[k] = .25 / (1. + k);
                second[k] = gamma_moment;
                gamma_moment *= 1. + .125 * k;
            }
            stock.shape = eqmom_pack_moments(*family, stock.number, stock.species_moles, raw);
            initial.cells[c].eqmom_shape[bubble_phase] = stock.shape;
        }
    }

    using Law = std::function<EqmomEventBatch(const MixtureEqmomContext&)>;
    ReactingMixtureOptions reacting(Law evaluate) const
    {
        ReactingMixtureOptions controls;
        controls.mechanism = std::make_shared<const ReactionMechanism>(
            catalog, std::vector<ReactionDefinition>{}, gas->energy_convention());
        controls.phases = {
            {SpeciesPhase::Liquid, {}, {SpeciesPhase::Liquid, SpeciesPhase::Dissolved, SpeciesPhase::Liquid}},
            {SpeciesPhase::Dispersed, family_name, {}}, {SpeciesPhase::Resolved, {}, {}}};
        controls.eqmom_population = std::make_shared<const MixtureEqmomProvider>(
            MixtureEqmomProvider{{"native-loop events", 1, catalog->fingerprint()}, std::move(evaluate),
                liquid_enthalpy, {nullptr, gas_enthalpy, nullptr}});
        return controls;
    }
};

class LowMachEqmomNativeLoop : public testing::Test
{
    void SetUp() override
    {
        if (const auto* expected = std::getenv("SIMPLEFLUID_NATIVE_EQMOM_RANKS"))
            ASSERT_EQ(ranks(), std::stoi(expected));
        RecordProperty("actual_mpi_ranks", ranks());
    }
};

EqmomExpandedMoments moments(const Problem& p, const Flow::CellState& cell)
{
    return eqmom_unpack_moments(
        *p.family, *cell.phase_numbers[bubble_phase], cell.phases[bubble_phase].moles, *cell.eqmom_shape[bubble_phase]);
}

struct Totals
{
    std::array<double, 3> moles{};
    std::vector<double> moments;
    double count = 0., energy = 0., mass = 0.;
    Vector momentum{};
};

Totals totals(const Problem& p, const Flow::State& state)
{
    Totals out;
    out.moments.resize(p.family->total_moment_width());
    for (const auto& cell : state.cells)
    {
        double mass = 0.;
        for (const auto& phase : cell.phases)
        {
            out.energy += phase.internal_energy;
            for (std::size_t i = 0; i < phase.moles.size(); ++i)
            {
                out.moles[i] += phase.moles[i];
                mass += phase.moles[i] * p.catalog->species()[i].molarMass;
            }
        }
        out.mass += mass;
        out.momentum = out.momentum + cell.velocity * mass;
        if (!cell.eqmom_kinetic_drift_momentum.empty() && cell.eqmom_kinetic_drift_momentum[bubble_phase])
            out.momentum = out.momentum + *cell.eqmom_kinetic_drift_momentum[bubble_phase];
        else if (p.options.eqmom_model.use_supplied_drift)
            out.momentum = out.momentum + cell.drift_velocity[bubble_phase] * cell.phases[bubble_phase].moles[1];
        out.count += *cell.phase_numbers[bubble_phase];
        const auto m = moments(p, cell);
        for (std::size_t k = 0; k < m.moments.size(); ++k)
            out.moments[k] += m.moments[k];
    }
    for (double& n : out.moles)
        n = sum(*p.mesh, n);
    for (double& m : out.moments)
        m = sum(*p.mesh, m);
    out.count = sum(*p.mesh, out.count);
    out.mass = sum(*p.mesh, out.mass);
    out.energy = sum(*p.mesh, out.energy);
    out.momentum = {sum(*p.mesh, out.momentum.x), sum(*p.mesh, out.momentum.y), sum(*p.mesh, out.momentum.z)};
    return out;
}

void check_budget(const Totals& before, const Totals& after, const Flow::Diagnostics& d)
{
    for (std::size_t i = 0; i < before.moles.size(); ++i)
        relative(after.moles[i], before.moles[i]);
    relative(after.mass, before.mass);
    relative(after.energy, before.energy + d.pressure_work, heat_capacity * initial_temperature * before.mass);
    vector_near(after.momentum - before.momentum, d.pressure_impulse + d.external_impulse + d.wall_viscous_impulse,
        before.mass);
    EXPECT_LE(d.maximum_continuity_residual, 1e-9);
}

void check_no_sources(const Problem& p, const Totals& before, const Totals& after)
{
    relative(after.count, before.count);
    check_moments(*p.family, {after.moments}, {before.moments});
}

void check_packet(const EqmomPopulationSchema& family, const auto& actual, const EqmomSolverPacket& oracle)
{
    ASSERT_EQ(actual.species_moles.size(), oracle.species_moles.size());
    for (std::size_t i = 0; i < oracle.species_moles.size(); ++i)
        relative(actual.species_moles[i], oracle.species_moles[i]);
    check_moments(family, actual.moments, oracle.moments);
    relative(actual.mass_kg, oracle.mass_kg);
    relative(actual.internal_energy_J, oracle.internal_energy_J, oracle.mass_kg * heat_capacity);
    relative(actual.material_volume_m3, oracle.material_volume_m3);
    for (std::size_t j = 0; j < 3; ++j)
    {
        relative(actual.momentum[j], oracle.momentum[j], oracle.mass_kg);
        relative(actual.drift_momentum[j], oracle.drift_momentum[j], oracle.mass_kg);
    }
}

constexpr auto sample_slip = [](const EqmomSlipSample& sample, const EqmomSolverCell&)
{ return Vector{0., 0., sample.point.segment_index == 0 ? .125 : -.0625}; };

constexpr auto sample_speed_bound = [](std::size_t, const Vector& area) { return area.norm(); };

void compare_transport(const Problem& p, const Flow::Trial& trial, const EqmomAdvancementResult& oracle, bool planar)
{
    ASSERT_EQ(
        sum(*p.mesh, static_cast<int>(trial.owned_phase_transport().size() == oracle.owned_faces.size())), ranks());
    double local_transport = 0.;
    for (std::size_t f = 0; f < oracle.owned_faces.size(); ++f)
    {
        const auto& actual = trial.owned_phase_transport()[f];
        EXPECT_TRUE(actual.eqmom_flux.at(bubble_phase));
        if (!actual.eqmom_flux.at(bubble_phase))
            continue;
        const auto& packet = *actual.eqmom_flux[bubble_phase];
        const auto& expected = oracle.owned_faces[f];
        check_packet(*p.family, packet.forward, expected.forward);
        check_packet(*p.family, packet.backward, expected.backward);
        relative(packet.material_volume_flux,
            (expected.forward.material_volume_m3 - expected.backward.material_volume_m3) / dt,
            (expected.forward.material_volume_m3 + expected.backward.material_volume_m3) / dt);
        const double relative_carrier = actual.carrier_volume_flux - actual.mesh_volume_flux;
        relative(packet.theta * relative_carrier + packet.slip_volume_flux + packet.pressure_rounding_flux,
            packet.material_volume_flux,
            (expected.forward.material_volume_m3 + expected.backward.material_volume_m3) / dt);
        local_transport += expected.forward.mass_kg + expected.backward.mass_kg;
    }
    EXPECT_GT(sum(*p.mesh, local_transport), 0.);
    ASSERT_EQ(trial.state().cells.size(), oracle.state.cells.size());
    for (std::size_t c = 0; c < oracle.state.cells.size(); ++c)
    {
        SCOPED_TRACE(c);
        const auto& e = oracle.state.cells[c];
        const auto& cell = trial.state().cells[c];
        const auto& inventory = trial.transport_snapshot().cells[c].phases[bubble_phase];
        const auto& phase = cell.phases[bubble_phase];
        const auto expanded = eqmom_unpack_moments(*p.family, e.number, e.species_moles, e.shape);
        check_moments(*p.family, moments(p, cell), expanded);
        check_moments(*p.family,
            eqmom_unpack_moments(*p.family, *inventory.population_number, inventory.moles, *inventory.eqmom_shape),
            expanded);
        relative(inventory.moles[1], e.species_moles[1]);
        relative(phase.moles[1], e.species_moles[1]);
        relative(*cell.phase_numbers[bubble_phase], e.number);
        relative(inventory.advected_material_volume, e.advected_material_volume_m3);
        relative(inventory.internal_energy, e.internal_energy_J - (planar ? oracle.mechanical_work_J[c] : 0.),
            heat_capacity * e.species_moles[1]);
        if (e.number == 0.)
        {
            EXPECT_EQ(phase.internal_energy, 0.);
            EXPECT_EQ(phase.temperature, 0.);
            continue;
        }
        const double pressure = phase.absolute_pressure;
        const auto parcel_temperature = [&](double moles, double energy, double advected_volume)
        {
            return (energy + pressure * advected_volume +
                       moles * (heat_capacity * initial_temperature - reference_energy)) /
                   (moles * (heat_capacity + 1.));
        };
        if (planar)
            relative(e.temperature_seed_K,
                parcel_temperature(e.species_moles[1], inventory.internal_energy, e.advected_material_volume_m3),
                initial_temperature);
        // The native energy balance closes on the two gases at one temperature. Each transported
        // volume packet enters once with its phase's energy and mole inventory.
        const auto& carrier = trial.transport_snapshot().cells[c].phases[carrier_phase];
        const double common_temperature = parcel_temperature(e.species_moles[1] + carrier.moles[2],
            inventory.internal_energy + carrier.internal_energy,
            e.advected_material_volume_m3 + carrier.advected_material_volume);
        relative(phase.temperature, common_temperature, initial_temperature);
        const double expected_volume = e.species_moles[1] * common_temperature / pressure;
        relative(phase.moles[1] * phase.temperature / pressure, expected_volume);
        relative(phase.internal_energy,
            phase.moles[1] * (reference_energy + heat_capacity * (common_temperature - initial_temperature)),
            heat_capacity * e.species_moles[1]);
    }
}

struct TransportCase
{
    const char* name;
    Scheme scheme;
    bool supplied_drift, sampled;
};

class LowMachEqmomNativeTransport : public LowMachEqmomNativeLoop, public testing::WithParamInterface<TransportCase>
{
};

TEST_P(LowMachEqmomNativeTransport, FixedAndPrescribedPlanarMatchStandalone)
{
    const auto selection = GetParam();
    for (const bool planar : {false, true})
    {
        SCOPED_TRACE(planar ? "planar" : "fixed");
        const auto seed = [&](Vector point)
        {
            const double sx = point.x < 1. ? -1. : 1.;
            const double sz = point.z - 1.5;
            // The circulation supplies shared-carrier transport into the initial vacuum. Supplied axial
            // drift is confined to the interior layer so the two end caps have zero normal family drift.
            return Seed{
                sx == 1. && sz == 1. ? std::vector<QbmmAtom>{} : std::vector<QbmmAtom>{{.25, .5625}, {.125, 2.}},
                {.0625 * sz, 0., -.0625 * sx}, {0., 0., sz == 0. ? .03125 : 0.}};
        };
        Problem p(grid({0., 1., 2., 3.}, {0., 1., 2.}), seed, selection.scheme, selection.supplied_drift);
        p.broaden_transport_seeds();
        EqmomSolverOptions oracle_options;
        oracle_options.scheme = selection.scheme;
        oracle_options.use_supplied_drift = selection.supplied_drift;
        if (selection.sampled)
        {
            oracle_options.slip = sample_slip;
            oracle_options.continuous_normal_speed_bound = sample_speed_bound;
            p.options.eqmom_slip_laws = {nullptr,
                std::make_shared<const Flow::EqmomNativeSlipLaw>(Flow::EqmomNativeSlipLaw{
                    "opposing sectional slip", 1, p.catalog->fingerprint(), sample_slip, sample_speed_bound}),
                nullptr};
        }
        p.initialize();
        const auto before = totals(p, p.flow->state());
        const auto old_epoch = p.mesh->geometry_epoch();
        const auto old_volumes = owned_volumes(*p.mesh);
        constexpr double target = 3.015625;
        std::optional<Flow::PlanarMotion> motion;
        if (planar)
            motion.emplace(p.mesh);
        Flow::Trial trial;
        ASSERT_NO_THROW(trial = planar ? p.flow->preview_ale(dt, *motion, target) : p.flow->preview(dt));
        EXPECT_EQ(p.mesh->geometry_epoch(), old_epoch);
        EXPECT_EQ(owned_volumes(*p.mesh), old_volumes);
        EXPECT_EQ(p.flow->state().time, 0.);
        auto oracle_mesh = grid({0., 1., 2., 3.}, {0., 1., 2.});
        EqmomFaceField oracle_flux(oracle_mesh, 0., "standalone matched stage carrier flux");
        for (const auto face : oracle_flux.owned_face_ids())
            oracle_flux.set_owned_value(
                face, trial.owned_phase_transport()[oracle_flux.owned_row(face)].carrier_volume_flux);
        oracle_flux.sync_ghosts();
        EqmomAdvancementResult oracle;
        if (planar)
        {
            std::vector<double> pressure;
            for (const auto& cell : trial.state().cells)
                pressure.push_back(cell.phases[carrier_phase].absolute_pressure);
            oracle_options.planar_carrier_pressures_pa = pressure;
            Flow::PlanarMotion oracle_motion(oracle_mesh);
            ASSERT_NO_THROW(oracle = advance_eqmom_planar_ale(
                                oracle_flux, p.standalone_initial, oracle_motion, target, dt, oracle_options));
        }
        else
            ASSERT_NO_THROW(oracle = advance_eqmom_fixed(oracle_flux, p.standalone_initial, dt, oracle_options));
        compare_transport(p, trial, oracle, planar);
        int local_arrival = 0;
        for (std::size_t c = 0; c < oracle.state.cells.size(); ++c)
            if (p.standalone_initial.cells[c].number == 0. && oracle.state.cells[c].number > 0.)
                ++local_arrival;
        EXPECT_EQ(sum(*p.mesh, local_arrival), 1);
        const auto after = totals(p, trial.state());
        check_budget(before, after, trial.diagnostics());
        check_no_sources(p, before, after);
    }
}

INSTANTIATE_TEST_SUITE_P(Integrators, LowMachEqmomNativeTransport,
    testing::Values(TransportCase{"ImplicitShared", Scheme::NativeImplicit, false, false},
        TransportCase{"ImplicitSupplied", Scheme::NativeImplicit, true, false},
        TransportCase{"KineticSampleSlip", Scheme::KineticEuler, false, true},
        TransportCase{"KineticSupplied", Scheme::KineticEuler, true, false},
        TransportCase{"LinearShared", Scheme::RealizableLinearSSPRK2, false, false},
        TransportCase{"LinearSupplied", Scheme::RealizableLinearSSPRK2, true, false},
        TransportCase{"LinearTvdMcShared", Scheme::TvdMc, false, false},
        TransportCase{"LinearTvdMcSupplied", Scheme::TvdMc, true, false}),
    [](const testing::TestParamInfo<TransportCase>& info) { return info.param.name; });

TEST_F(LowMachEqmomNativeLoop, KineticCounterflowKeepsTheSymmetricMomentumRate)
{
    Problem p(grid({0., 1., 2.}), [](Vector) { return Seed{{{.25, .5}, {.125, 2.}}}; }, Scheme::KineticEuler);
    p.options.eqmom_slip_laws = {nullptr,
        std::make_shared<const Flow::EqmomNativeSlipLaw>(
            Flow::EqmomNativeSlipLaw{"equal opposed mass rates", 1, p.catalog->fingerprint(), sample_slip, {}}),
        nullptr};
    p.initialize();
    const auto before = totals(p, p.flow->state());
    auto trial = p.flow->preview(dt);
    int counterflow_faces = 0;
    for (const auto& face : trial.owned_phase_transport())
    {
        const auto& f = *face.eqmom_flux[bubble_phase];
        if (f.forward.mass_kg == 0. || f.backward.mass_kg == 0.)
            continue;
        ++counterflow_faces;
        const double directional_rate = .25 * .5 * .125;
        relative(f.forward.mass_kg / dt, directional_rate);
        relative(f.backward.mass_kg / dt, directional_rate);
        relative(face.momentum_mass_flux, 0., directional_rate);
        relative(face.symmetric_mass_flux, directional_rate);
        relative(std::abs(face.drift_momentum_flux.z), directional_rate * (.125 + .0625));
    }
    EXPECT_EQ(sum(*p.mesh, counterflow_faces), 1);
    const auto after = totals(p, trial.state());
    check_budget(before, after, trial.diagnostics());
    check_no_sources(p, before, after);
}

TEST_F(LowMachEqmomNativeLoop, SampledSlipUsesRecoveredEndpointMaterialVolume)
{
    constexpr double slip_per_volume = .5;
    Problem p(grid({0., 1., 2.}), [](Vector) { return Seed{{{.25, .5625}, {.125, 2.}}}; }, Scheme::KineticEuler);
    p.broaden_transport_seeds();
    p.options.eqmom_slip_laws = {nullptr,
        std::make_shared<const Flow::EqmomNativeSlipLaw>(
            Flow::EqmomNativeSlipLaw{"volume-weighted sectional slip", 1, p.catalog->fingerprint(),
                [](const EqmomSlipSample& sample, const EqmomSolverCell& stock)
                {
                    const double local_speed = slip_per_volume * stock.advected_material_volume_m3;
                    return Vector{0., local_speed * (1. + sample.point.local_coordinate), 0.};
                },
                {}}),
        nullptr};
    p.initialize();
    EXPECT_EQ(sum(*p.mesh, int(p.mesh->num_owned_cells() == 0)), std::max(0, ranks() - 2));

    const auto check_drift = [&](const Flow::State& state)
    {
        double total_volume = 0.;
        for (const auto& cell : state.cells)
        {
            const auto& phase = cell.phases[bubble_phase];
            const double volume = phase.moles[1] * phase.temperature / phase.absolute_pressure;
            const auto raw = moments(p, cell);
            const auto quadrature = build_eqmom_quadrature(*p.family, raw, invert_eqmom_moments(*p.family, raw));
            double mass_weighted_shape = 0.;
            for (const auto& point : quadrature.points)
                mass_weighted_shape += point.weight * point.physical_mass_kg * (1. + point.local_coordinate);
            const double expected = slip_per_volume * volume * mass_weighted_shape;
            EXPECT_GT(expected, 0.);
            EXPECT_TRUE(cell.eqmom_kinetic_drift_momentum.at(bubble_phase));
            vector_near(cell.eqmom_kinetic_drift_momentum[bubble_phase].value_or(Vector{}), {0., expected, 0.},
                expected, 1e-10);
            total_volume += volume;
        }
        return sum(*p.mesh, total_volume);
    };
    const double initial_volume = check_drift(p.flow->state());
    Flow::PlanarMotion motion(p.mesh);
    const auto trial = p.flow->preview_ale(dt, motion, 2.0625);
    const double moved_volume = check_drift(trial.state());
    EXPECT_GT(moved_volume - initial_volume, .02 * initial_volume);
    p.flow->commit_ale(trial, motion);
    EXPECT_EQ(p.flow->state().time, dt);
    relative(check_drift(p.flow->state()), moved_volume, moved_volume, 1e-10);
}

TEST_F(LowMachEqmomNativeLoop, TvdMcReturnsWholeUnrepresentablePacket)
{
    constexpr double smallest_flux = std::numeric_limits<double>::denorm_min();
    Problem p(
        grid({0., 1., 2.}), [](Vector) { return Seed{{{.25, .5}, {.125, 1.}}, {}, {0., 0., smallest_flux}}; },
        Scheme::TvdMc, true);
    p.initialize();
    const auto trial = p.flow->preview(dt);
    EqmomFaceField carrier(p.mesh, 0., "matched carrier during whole-packet return");
    for (const auto f : carrier.owned_face_ids())
        carrier.set_owned_value(f, trial.owned_phase_transport()[carrier.owned_row(f)].carrier_volume_flux);
    carrier.sync_ghosts();
    const auto oracle =
        advance_eqmom_fixed(carrier, p.standalone_initial, dt, {.scheme = Scheme::TvdMc, .use_supplied_drift = true});
    EXPECT_GT(oracle.returned_packets, 0u);
    EXPECT_EQ(trial.diagnostics().linear_upstream_returned_packets, oracle.returned_packets);
    ASSERT_EQ(trial.owned_phase_transport().size(), oracle.owned_faces.size());
    for (std::size_t f = 0; f < oracle.owned_faces.size(); ++f)
    {
        const auto& packet = *trial.owned_phase_transport()[f].eqmom_flux[bubble_phase];
        check_packet(*p.family, packet.forward, oracle.owned_faces[f].forward);
        check_packet(*p.family, packet.backward, oracle.owned_faces[f].backward);
        EXPECT_EQ(packet.forward.mass_kg, 0.);
        EXPECT_EQ(packet.backward.mass_kg, 0.);
        EXPECT_EQ(packet.material_volume_flux, 0.);
    }
    check_no_sources(p, totals(p, p.flow->state()), totals(p, trial.state()));
}

EqmomEventBatch beta_birth(const MixtureEqmomContext& ctx)
{
    EqmomEventBatch batch;
    batch.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(
        ctx.family, 2., .5, {EqmomBetaBirthWidthBasis::AbsoluteLocal, .125}, EqmomPhaseExchange::Dissolved));
    return batch;
}

EqmomEventBatch dissolving_film(const MixtureEqmomContext& ctx)
{
    EqmomEventBatch batch;
    batch.lower_outlet = EqmomPhaseExchange::Dissolved;
    batch.film = EqmomImplicitFilm{dissolved_species, ctx.phase_volumes[liquid_phase],
        [](const EqmomSecondaryPoint&, std::uint32_t) { return EqmomFilmValues{64., 1., 80.}; }};
    return batch;
}

void check_source_balance(const Problem& p, const Coupler::Trial& trial, const Totals& before, double scale)
{
    const auto after = totals(p, trial.state());
    check_budget(before, after, trial.diagnostics().flow);
    ASSERT_TRUE(trial.eqmom_source_receipt());
    EqmomExpandedMoments expected{before.moments};
    for (std::size_t k = 0; k < expected.moments.size(); ++k)
    {
        double change = 0.;
        for (const auto& cell : trial.eqmom_source_receipt()->cells)
        {
            const auto& record = *cell[bubble_phase];
            change += record.successor.moments.moments[k] - record.predecessor.moments.moments[k];
        }
        expected.moments[k] += sum(*p.mesh, change);
        relative(after.moments[k], expected.moments[k], scale);
    }
    relative(after.count, before.count + trial.diagnostics().population_number_changes.at(bubble_phase), scale);
}

TEST_F(LowMachEqmomNativeLoop, BetaBirthFromVacuumAndFilmExhaustionPairTheDissolvedStock)
{
    Problem p(grid({0., 1., 2.}), [](Vector) { return Seed{.liquid_moles = .5, .dissolved_moles = .25}; });
    p.initialize();
    int calls = 0;
    auto control = p.reacting(
        [&](const MixtureEqmomContext& ctx)
        {
            ++calls;
            EXPECT_EQ(ctx.phase, bubble_phase);
            EXPECT_EQ(ctx.family.fingerprint(), p.family->fingerprint());
            EXPECT_GT(ctx.phase_volumes[liquid_phase], 0.);
            if (ctx.accepted_time == 0.)
            {
                EXPECT_EQ(ctx.population.number, 0.);
                EXPECT_TRUE(ctx.quadrature.points.empty());
                EXPECT_EQ(ctx.material.amount(*p.catalog, dissolved_species, SpeciesPhase::Dissolved), .25);
                return beta_birth(ctx);
            }
            EXPECT_GT(ctx.population.number, 0.);
            EXPECT_FALSE(ctx.quadrature.points.empty());
            return dissolving_film(ctx);
        });
    Coupler coupler(p.flow, control);
    const auto before = totals(p, p.flow->state());
    const auto born = coupler.preview(dt);
    const auto& stock = *born.eqmom_source_receipt();
    ASSERT_EQ(stock.cells.size(), p.mesh->num_owned_cells());
    const double born_count = 2. * dt, born_mass = .5 * born_count;
    // For the first bin x=(m-.125)/.875 and beta parameters obey mean=a/(a+b), a+b=1/width.
    const double mean = (.5 - .125) / .875, concentration = 1. / .125;
    EqmomExpandedMoments expected{std::vector<double>(p.family->total_moment_width())};
    double raw = born_count;
    auto first = expected.segment(*p.family, 0);
    for (std::size_t order = 0; order < first.size(); ++order)
    {
        first[order] = raw;
        raw *= (mean * concentration + order) / (concentration + order);
    }
    for (std::size_t c = 0; c < stock.cells.size(); ++c)
    {
        const auto& endpoint = born.state().cells[c];
        relative(endpoint.phases[liquid_phase].moles[1], .25 - born_mass);
        relative(endpoint.phases[bubble_phase].moles[1], born_mass);
        relative(*endpoint.phase_numbers[bubble_phase], born_count);
        check_moments(*p.family, moments(p, endpoint), expected);
        ASSERT_TRUE(stock.cells[c][bubble_phase]);
        ASSERT_EQ(stock.cells[c][bubble_phase]->replay.size(), 1u);
        EXPECT_EQ(stock.cells[c][bubble_phase]->predecessor.population.number, 0.);
    }
    EXPECT_EQ(calls, born.diagnostics().flow.source_evaluations * static_cast<int>(p.mesh->num_owned_cells()));
    check_source_balance(p, born, before, born_count);
    const int birth_calls = calls;
    coupler.commit(born);
    EXPECT_EQ(calls, birth_calls);
    const auto gone = coupler.preview(dt);
    const auto& returns = *gone.eqmom_source_receipt();
    for (std::size_t c = 0; c < returns.cells.size(); ++c)
    {
        const auto& endpoint = gone.state().cells[c];
        EXPECT_EQ(*endpoint.phase_numbers[bubble_phase], 0.);
        EXPECT_EQ(endpoint.phases[bubble_phase].moles[1], 0.);
        EXPECT_EQ(endpoint.phases[bubble_phase].internal_energy, 0.);
        relative(endpoint.phases[liquid_phase].moles[1], .25);
        const auto& replay = returns.cells[c][bubble_phase]->replay.at(0);
        ASSERT_TRUE(replay->dissolved_film);
        EXPECT_TRUE(replay->dissolved_film->exhausted_original_stock);
        double returned_count = 0.;
        for (const auto& entry : replay->allocations)
            if (entry.kind == EqmomAllocationKind::LowerOutlet)
                returned_count += entry.count;
        relative(returned_count, born_count);
    }
    check_source_balance(p, gone, totals(p, p.flow->state()), born_count);
}

TEST_F(LowMachEqmomNativeLoop, CollisionBreakupAndDisappearanceHaveTheConstructiveMomentChanges)
{
    constexpr double n = .5, m = .5, coefficient = .125;
    Problem p(grid({0., 1., 2.}), [](Vector) { return Seed{{{n, m}}, {}, {}, .5, .25}; });
    p.initialize();
    Coupler coupler(p.flow, p.reacting(
                                [](const MixtureEqmomContext&)
                                {
                                    EqmomEventBatch batch;
                                    batch.coalescence.constant = coefficient;
                                    batch.breakup = EqmomBreakupLaw{[](double, std::uint32_t) { return coefficient; },
                                        {coefficient, coefficient}, {}, {{.5, 1.}}};
                                    batch.disappearance =
                                        EqmomDisappearanceLaw{[](double, std::uint32_t) { return coefficient; },
                                            {coefficient, coefficient}, EqmomPhaseExchange::Dissolved};
                                    return batch;
                                }));
    const auto trial = coupler.preview(dt);
    const double merged = .5 * coefficient * n * n * dt, broken = coefficient * n * dt, gone = coefficient * n * dt;
    for (std::size_t c = 0; c < trial.state().cells.size(); ++c)
    {
        const auto& endpoint = trial.state().cells[c];
        relative(endpoint.phases[bubble_phase].moles[1], n * m - gone * m);
        relative(endpoint.phases[liquid_phase].moles[1], .25 + gone * m);
        relative(*endpoint.phase_numbers[bubble_phase], n - merged + broken - gone);
        EqmomExpandedMoments expected{std::vector<double>(p.family->total_moment_width())};
        const auto deposit = [&](std::size_t segment, double count, double x)
        {
            for (double& v : expected.segment(*p.family, segment))
            {
                v += count;
                count *= x;
            }
        };
        deposit(0, n - 2 * merged - broken - gone, (m - .125) / .875);
        deposit(0, 2 * broken, (.5 * m - .125) / .875);
        deposit(1, merged, 0.);
        check_moments(*p.family, moments(p, endpoint), expected);
        const auto& record = trial.eqmom_source_receipt()->cells[c][bubble_phase]->replay.at(0);
        relative(record->coalescence_count, merged);
        relative(record->breakup_count, broken);
    }
    check_source_balance(p, trial, totals(p, p.flow->state()), n);
}

TEST_F(LowMachEqmomNativeLoop, StepDoublingRetainsChronologicalDisappearance)
{
    constexpr double count = .5, mass = .5, decay = .5 / dt;
    Problem p(grid({0., 1., 2.}), [](Vector) { return Seed{{{count, mass}}, {}, {}, .5, .25}; });
    p.initialize();
    std::vector<std::size_t> correctors;
    auto control = p.reacting(
        [&](const MixtureEqmomContext& ctx)
        {
            correctors.push_back(ctx.stage.corrector);
            EqmomEventBatch batch;
            batch.disappearance = EqmomDisappearanceLaw{
                [](double, std::uint32_t) { return decay; }, {decay, decay}, EqmomPhaseExchange::Dissolved};
            return batch;
        });
    control.eqmom_substep_controls.emplace().relative_tolerance = .01;
    Coupler coupler(p.flow, control);
    const auto trial = coupler.preview(dt);
    for (std::size_t c = 0; c < trial.state().cells.size(); ++c)
    {
        const auto& receipt = *trial.eqmom_source_receipt()->cells[c][bubble_phase];
        EXPECT_GT(receipt.replay.size(), 2u);
        EXPECT_TRUE(receipt.reused_substep_schedule);
        double clock = 0., analytic_discrete_count = count;
        for (std::size_t j = 0; j < receipt.replay.size(); ++j)
        {
            const auto& substep = *receipt.replay[j];
            relative(substep.start_time_s, clock, dt);
            EXPECT_GT(substep.duration_s, 0.);
            clock += substep.duration_s;
            analytic_discrete_count *= (1. - decay * substep.duration_s);
            if (j > 0)
            {
                EXPECT_GT(substep.substep_id, receipt.replay[j - 1]->substep_id);
                EXPECT_EQ(substep.predecessor_moments.moments, receipt.replay[j - 1]->successor_moments.moments);
            }
        }
        relative(clock, dt);
        const auto& endpoint = trial.state().cells[c];
        relative(*endpoint.phase_numbers[bubble_phase], analytic_discrete_count);
        EXPECT_NEAR(*endpoint.phase_numbers[bubble_phase], count * std::exp(-.5), .012 * count);
        relative(endpoint.phases[liquid_phase].moles[1], .25 + mass * (count - analytic_discrete_count));
    }
    ASSERT_GT(trial.diagnostics().flow.source_evaluations, 1);
    EXPECT_EQ(correctors.size(),
        p.mesh->num_owned_cells() * static_cast<std::size_t>(trial.diagnostics().flow.source_evaluations));
    check_source_balance(p, trial, totals(p, p.flow->state()), count);
}

void check_state_equal(const Flow::State& actual, const Flow::State& expected)
{
    EXPECT_EQ(actual.thermodynamic_pressure, expected.thermodynamic_pressure);
    EXPECT_EQ(actual.time, expected.time);
    ASSERT_EQ(actual.cells.size(), expected.cells.size());
    for (std::size_t i = 0; i < actual.cells.size(); ++i)
    {
        const auto& a = actual.cells[i];
        const auto& e = expected.cells[i];
        EXPECT_EQ(a.phase_numbers, e.phase_numbers);
        EXPECT_EQ(a.mechanical_pressure, e.mechanical_pressure);
        vector_near(a.velocity, e.velocity, 0., 0.);
        EXPECT_EQ(a.eqmom_kinetic_drift_momentum, e.eqmom_kinetic_drift_momentum);
        ASSERT_TRUE(a.eqmom_shape[bubble_phase]);
        ASSERT_TRUE(e.eqmom_shape[bubble_phase]);
        const auto& ashape = *a.eqmom_shape[bubble_phase];
        const auto& eshape = *e.eqmom_shape[bubble_phase];
        EXPECT_EQ(ashape.extra_scalars, eshape.extra_scalars);
        EXPECT_EQ(ashape.omitted_count_segment, eshape.omitted_count_segment);
        EXPECT_EQ(ashape.omitted_mass_moment_segment, eshape.omitted_mass_moment_segment);
        for (std::size_t p = 0; p < a.phases.size(); ++p)
        {
            EXPECT_EQ(a.phases[p].moles, e.phases[p].moles);
            EXPECT_EQ(a.phases[p].internal_energy, e.phases[p].internal_energy);
            EXPECT_EQ(a.phases[p].absolute_pressure, e.phases[p].absolute_pressure);
            EXPECT_EQ(a.phases[p].temperature, e.phases[p].temperature);
        }
    }
}

TEST_F(LowMachEqmomNativeLoop, DonorOverdrawAndCompetingLawsRejectWithoutMutation)
{
    for (const bool overdraw : {false, true})
    {
        SCOPED_TRACE(overdraw);
        Problem p(grid({0., 1., 2.}), [](Vector) { return Seed{{{.25, .5}}, {}, {}, .5, .0625}; });
        p.initialize();
        const auto saved = p.flow->state();
        Coupler coupler(
            p.flow, p.reacting(
                        [&](const MixtureEqmomContext& ctx)
                        {
                            if (p.mesh->cell_centroid(static_cast<LO>(ctx.owned_cell)).z > 1.)
                                return EqmomEventBatch{};
                            if (overdraw)
                                return beta_birth(ctx); // Requires .125 mol, twice the available dissolved stock.
                            auto batch = dissolving_film(ctx);
                            batch.coalescence.constant = .125;
                            batch.film->values = [](const EqmomSecondaryPoint&, std::uint32_t)
                            {
                                ADD_FAILURE() << "Competing event laws must reject before evaluating the film.";
                                return EqmomFilmValues{};
                            };
                            return batch;
                        }));
        EXPECT_THROW((void) coupler.preview(dt), std::exception);
        check_state_equal(p.flow->state(), saved);
        EXPECT_EQ(p.flow->state().revision, saved.revision);
    }
}

void check_capillary_replay(const Problem& p, const Coupler::Trial& trial)
{
    const auto& batch = *trial.eqmom_source_receipt();
    const std::array counterpart{
        EqmomThermalCounterpartBinding{EqmomPhaseExchange::Dissolved, 0, p.liquid_enthalpy.get()}};
    const EqmomThermalReplayConfig config{*p.family, *p.gas, *p.surface, *p.gas_enthalpy, counterpart, {},
        p.options.eqmom_model.capillary_branch, p.options.eqmom_model.capillary_domain};
    double local_work = 0.;
    for (std::size_t c = 0; c < trial.state().cells.size(); ++c)
    {
        const auto& record = *batch.cells[c][bubble_phase];
        const auto& transport = trial.transport_snapshot().cells[c];
        const auto& endpoint = trial.state().cells[c];
        const auto& gas = endpoint.phases[bubble_phase];
        const double pressure = endpoint.phases[carrier_phase].absolute_pressure;
        const std::array others{PhaseThermalState{p.liquid, batch.pre_eqmom_moles[c][liquid_phase]},
            PhaseThermalState{p.gas, batch.pre_eqmom_moles[c][carrier_phase]}};
        const auto stock = [](const auto& input)
        { return EqmomFrozenThermalStock{input.population.number, input.moles, input.moments, input.quadrature}; };
        double advected_energy = 0., work_volume = 0.;
        for (const auto& phase : transport.phases)
        {
            advected_energy += phase.internal_energy;
            work_volume += phase.advected_material_volume;
        }
        const EqmomCellThermalInput input{stock(record.predecessor), stock(record.successor), others, record.replay,
            advected_energy, work_volume, {}};
        const auto expected = evaluate_eqmom_thermal_replay(config, input, pressure);
        const auto& final = expected.final;
        relative(final.total_volume_m3, trial.transport_snapshot().new_control_volumes[c]);
        relative(endpoint.phases[liquid_phase].temperature, final.temperature_K);
        relative(endpoint.phases[carrier_phase].temperature, final.temperature_K);
        if (record.successor.population.number > 0.)
            relative(gas.temperature, final.temperature_K);
        else
            EXPECT_EQ(gas.temperature, 0.);
        relative(gas.internal_energy, final.family.total_internal_energy_J, heat_capacity * gas.moles[1]);
        relative(endpoint.phases[liquid_phase].internal_energy, final.phases[0].internal_energy, heat_capacity);
        relative(endpoint.phases[carrier_phase].internal_energy, final.phases[1].internal_energy, heat_capacity);
        EXPECT_EQ(expected.external_energy_J, 0.);
        const double eps = 1e-5 * pressure;
        const auto plus = evaluate_eqmom_thermal_replay(config, input, pressure + eps);
        const auto minus = evaluate_eqmom_thermal_replay(config, input, pressure - eps);
        const double finite_difference = (plus.final.total_volume_m3 - minus.final.total_volume_m3) / (2 * eps);
        EXPECT_GT(final.compressibility_m3_per_Pa, 0.);
        relative(-final.compressibility_m3_per_Pa, finite_difference, 0., 2e-7);
        if (record.successor.population.number > 0.)
            EXPECT_LT(final.family.total_volume_m3, gas.moles[1] * gas.temperature / pressure);
        local_work += -pressure * (final.total_volume_m3 - work_volume);
    }
    relative(trial.diagnostics().flow.pressure_work, sum(*p.mesh, local_work),
        sum(*p.mesh, static_cast<double>(p.mesh->num_owned_cells())) * initial_pressure);
}

TEST_F(LowMachEqmomNativeLoop, ActiveCapillaryReplayClosesFixedAndMovingPressureRoots)
{
    for (const bool planar : {false, true})
    {
        SCOPED_TRACE(planar ? "closed prescribed planar" : "fixed");
        Problem p(
            grid({0., 1., 2.}), [](Vector) { return Seed{.liquid_moles = .5, .dissolved_moles = .25}; },
            Scheme::NativeImplicit, false, true);
        p.initialize();
        int source_calls = 0;
        auto controls = p.reacting(
            [&](const MixtureEqmomContext& ctx)
            {
                ++source_calls;
                EXPECT_GT(ctx.phase_volumes[liquid_phase], 0.);
                return ctx.accepted_time == 0. ? beta_birth(ctx) : dissolving_film(ctx);
            });
        if (planar)
            controls.planar_motion = std::make_shared<const MixturePlanarMotionProvider>(
                MixturePlanarMotionProvider{p.mesh, {}, "closed compression then expansion", 1,
                    [](double time, double) { return time == 0. ? 1.96875 : 2.015625; }});
        Coupler coupler(p.flow, controls);
        for (std::size_t step = 0; step < 2; ++step)
        {
            SCOPED_TRACE(step);
            const auto before = totals(p, p.flow->state());
            const auto old_epoch = p.mesh->geometry_epoch();
            source_calls = 0;
            const auto trial = coupler.preview(dt);
            EXPECT_EQ(p.mesh->geometry_epoch(), old_epoch);
            EXPECT_EQ(source_calls,
                trial.diagnostics().flow.source_evaluations * static_cast<int>(p.mesh->num_owned_cells()));
            if (planar && step == 0)
                EXPECT_GT(trial.diagnostics().flow.pressure_work, 0.);
            if (planar && step == 1)
                EXPECT_LT(trial.diagnostics().flow.pressure_work, 0.);
            check_capillary_replay(p, trial);
            check_source_balance(p, trial, before, 2. * dt);
            const int calls = source_calls;
            coupler.commit(trial);
            EXPECT_EQ(source_calls, calls);
        }
    }
}

TEST_F(LowMachEqmomNativeLoop, PrescribedPlanarPhysicalWallsCloseCapillaryMomentumAndMaterial)
{
    Problem p(
        grid({0., 1., 2.}), [](Vector) { return Seed{{{.25, .125}}, {}, {}, .5, .25}; }, Scheme::NativeImplicit, false,
        true);
    p.options.wall_momentum.policy = Flow::WallMomentumPolicy::PhysicalViscousWalls;
    for (const auto* patch : {"xmin", "xmax", "ymin", "ymax", "zmin", "zmax"})
        p.options.wall_momentum.patches[patch] = {};
    p.options.wall_momentum.patches["zmax"].condition = Flow::WallVelocityCondition::MovingCapNoSlip;
    p.options.wall_momentum.patches["ymax"] = {Flow::WallVelocityCondition::PrescribedTangentialWall, {.125, 0., 0.}};
    p.options.mixture_dynamic_viscosity = [](auto, auto) { return .05; };
    p.initialize();
    const auto before = totals(p, p.flow->state());
    Flow::PlanarMotion motion(p.mesh);
    const auto trial = p.flow->preview_ale(dt, motion, 2.015625);
    const auto& diagnostics = trial.diagnostics();
    EXPECT_GT(diagnostics.wall_viscous_impulse.x, 0.);
    EXPECT_GT(diagnostics.moving_wall_viscous_work_J, 0.);
    EXPECT_LT(diagnostics.pressure_work, 0.);
    const auto after = totals(p, trial.state());
    check_budget(before, after, diagnostics);
    check_no_sources(p, before, after);
    p.flow->commit_ale(trial, motion);
    EXPECT_EQ(p.flow->state().time, dt);
}

TEST_F(LowMachEqmomNativeLoop, BetaReductionIsOptInAndSeparatelyAuditsProjection)
{
    constexpr double first_cut = 2. + 0x1p-8, second_cut = first_cut + 0x1p-6, scale = .0625;
    auto first = beta(0., 1.);
    first.coordinate = EqmomCoordinateKind::CubeRootPhysicalMass;
    const std::vector<EqmomSegmentSpec> segments{first, beta(1., 2., 1, 1), beta(2., first_cut, 1, 2),
        beta(first_cut, second_cut, 1, 3), beta(second_cut, second_cut + 1., 1, 4),
        {second_cut + 1., infinity, EqmomKernelKind::ShiftedGamma, 1, 4, 5}};
    const auto seed = [](Vector)
    {
        Seed stock{.liquid_moles = .5, .dissolved_moles = .25};
        // A characteristic shift by -2 kg combines these individually resolved atoms into one cubic bin.
        for (const auto& [number, x] :
            {std::pair{.8125, 0x1p-8}, std::pair{.140625, 13. / 64.}, std::pair{.046875, 63. / 64.}})
            stock.bubbles.push_back({number * scale, 2. + x * x * x});
        stock.bubbles.push_back({scale, 4.});
        return stock;
    };
    for (const bool reduction : {false, true})
    {
        Problem p(grid({0., 1., 2.}), seed, Scheme::NativeImplicit, false, false, segments);
        if (reduction)
            p.options.eqmom_model.beta_reduction = EqmomBetaReductionPolicy::qualification();
        p.initialize();
        const auto accepted = p.flow->state();
        {
            Coupler inactive(p.flow, p.reacting([](const auto&) { return EqmomEventBatch{}; }));
            const auto unchanged = inactive.preview(dt);
            check_no_sources(p, totals(p, accepted), totals(p, unchanged.state()));
            const auto& projection = unchanged.diagnostics().flow.eqmom_beta_projection.at(bubble_phase);
            EXPECT_TRUE(std::ranges::all_of(projection.moments, [](double x) { return x == 0.; }));
        }
        auto controls = p.reacting(
            [](const MixtureEqmomContext& ctx)
            {
                EqmomEventBatch batch;
                batch.growth.emplace().rate = [](double, std::uint32_t tag, double t)
                { return tag < 5 && t < .5 * dt ? -4. / dt : 0.; };
                batch.growth->time_breaks_s = {ctx.accepted_time + .5 * dt};
                return batch;
            });
        controls.eqmom_substep_controls.emplace().max_halvings = 0;
        Coupler coupler(p.flow, controls);
        if (!reduction)
        {
            EXPECT_THROW((void) coupler.preview(dt), std::exception);
            check_state_equal(p.flow->state(), accepted);
            continue;
        }
        const auto trial = coupler.preview(dt);
        EqmomExpandedMoments projection{std::vector<double>(p.family->total_moment_width())};
        for (std::size_t c = 0; c < trial.state().cells.size(); ++c)
        {
            const auto& receipt = *trial.eqmom_source_receipt()->cells[c][bubble_phase];
            ASSERT_EQ(receipt.replay.size(), 2u);
            ASSERT_TRUE(receipt.replay.front()->beta_reduction);
            EXPECT_FALSE(receipt.replay.back()->beta_reduction);
            EXPECT_EQ(
                receipt.replay.front()->successor_moments.moments, receipt.replay.back()->predecessor_moments.moments);
            const auto physical = receipt.replay.front()->beta_reduction->physical_successor.segment(*p.family, 0);
            const auto reduced = receipt.replay.front()->successor_moments.segment(*p.family, 0);
            EXPECT_EQ(reduced[0], physical[0]);
            EXPECT_EQ(reduced[1], physical[1]);
            relative(reduced[3], physical[3], physical[0], 3e-12); // Native kg is order three in this cubic bin.
            EXPECT_GT(std::abs(reduced[2] - physical[2]), .001 * scale);
            EXPECT_GT(std::abs(reduced[4] - physical[4]), .001 * scale);
            const auto& cell = trial.state().cells[c];
            relative(*cell.phase_numbers[bubble_phase], 2 * scale);
            relative(cell.phases[bubble_phase].moles[1], accepted.cells[c].phases[bubble_phase].moles[1] - 2 * scale);
            EXPECT_EQ(
                invert_eqmom_moments(*p.family, moments(p, cell)).segments[0].status, EqmomInversionStatus::OneKernel);
            for (std::size_t k = 0; k < physical.size(); ++k)
                projection.moments[k] += reduced[k] - physical[k];
        }
        const auto& actual = trial.diagnostics().flow.eqmom_beta_projection.at(bubble_phase);
        ASSERT_EQ(actual.moments.size(), projection.moments.size());
        for (std::size_t k = 0; k < projection.moments.size(); ++k)
            relative(actual.moments[k], sum(*p.mesh, projection.moments[k]), scale);
        check_source_balance(p, trial, totals(p, accepted), scale);
    }
}

TEST_F(LowMachEqmomNativeLoop, RetainedPreviewSurvivesLaterRankLocalFailure)
{
    const auto seed = [](Vector point)
    {
        return Seed{
            point.z > 1. && point.z < 2. ? std::vector<QbmmAtom>{{.25, .5625}, {.125, 2.}} : std::vector<QbmmAtom>{},
            {}, {}, .5, .25};
    };
    Problem p(grid({0., 1., 2., 3.}), seed, Scheme::KineticEuler);
    Problem control(grid({0., 1., 2., 3.}), seed, Scheme::KineticEuler);
    for (auto* problem : {&p, &control})
    {
        problem->broaden_transport_seeds();
        problem->options.eqmom_slip_laws = {nullptr,
            std::make_shared<const Flow::EqmomNativeSlipLaw>(Flow::EqmomNativeSlipLaw{
                "middle donor splits", 1, problem->catalog->fingerprint(), sample_slip, sample_speed_bound}),
            nullptr};
        problem->initialize();
    }
    const int empties = sum(*p.mesh, static_cast<int>(p.mesh->num_owned_cells() == 0));
    EXPECT_EQ(empties, std::max(0, ranks() - 3));
    EXPECT_EQ(sum(*p.mesh, static_cast<int>(p.mesh->num_owned_cells())), 3);
    RecordProperty("empty_owners", empties);
    const auto original = p.flow->state();
    const auto original_epoch = p.mesh->geometry_epoch();
    const auto original_volumes = owned_volumes(*p.mesh);
    EXPECT_THROW((void) p.flow->serialize_qbmm_restart(), std::exception);
    bool fail = false;
    int local_failure = 0;
    const auto controls = [&](const Problem& problem, bool can_fail)
    {
        auto options = problem.reacting(
            [&, mesh = problem.mesh, can_fail](const MixtureEqmomContext& ctx)
            {
                const double z = mesh->cell_centroid(static_cast<LO>(ctx.owned_cell)).z;
                if (can_fail && fail && ctx.stage.corrector > 0 && z > 1. && z < 2.)
                {
                    ++local_failure;
                    throw std::domain_error("Injected late sectional source failure on the middle owner");
                }
                EqmomEventBatch events;
                constexpr double decay = .375 / dt;
                events.disappearance = EqmomDisappearanceLaw{
                    [](double, std::uint32_t) { return decay; }, {decay, decay}, EqmomPhaseExchange::Dissolved};
                return events;
            });
        options.eqmom_substep_controls.emplace().relative_tolerance = .01;
        options.planar_motion = std::make_shared<const MixturePlanarMotionProvider>(MixturePlanarMotionProvider{
            problem.mesh, {}, "rollback piston", 1, [](double, double) { return 3.015625; }});
        return options;
    };
    Coupler tested(p.flow, controls(p, true));
    Coupler uninterrupted(control.flow, controls(control, false));
    const auto checkpoint = tested.checkpoint();
    const auto retained = tested.preview(dt);
    int arrivals = 0;
    for (std::size_t c = 0; c < retained.state().cells.size(); ++c)
        if (*original.cells[c].phase_numbers[bubble_phase] == 0. &&
            *retained.state().cells[c].phase_numbers[bubble_phase] > 0.)
            ++arrivals;
    EXPECT_EQ(sum(*p.mesh, arrivals), 2);
    int retained_schedules = 0;
    for (const auto& row : retained.eqmom_source_receipt()->cells)
        retained_schedules += row[bubble_phase]->reused_substep_schedule;
    EXPECT_GT(sum(*p.mesh, retained_schedules), 0);
    auto verify_accepted_origin = [&]
    {
        check_state_equal(p.flow->state(), original);
        EXPECT_EQ(p.flow->state().revision, original.revision);
        EXPECT_EQ(p.mesh->geometry_epoch(), original_epoch);
        EXPECT_EQ(owned_volumes(*p.mesh), original_volumes);
    };
    verify_accepted_origin();
    fail = true;
    EXPECT_THROW((void) tested.preview(dt), std::exception);
    EXPECT_EQ(sum(*p.mesh, local_failure), 1);
    verify_accepted_origin();
    const auto expected = uninterrupted.preview(dt);
    uninterrupted.commit(expected);
    tested.commit(retained);
    check_state_equal(p.flow->state(), control.flow->state());
    EXPECT_GT(p.mesh->geometry_epoch(), original_epoch);
    EXPECT_EQ(owned_volumes(*p.mesh), owned_volumes(*control.mesh));
    EXPECT_EQ(tested.diagnostics().flow.pressure_work, uninterrupted.diagnostics().flow.pressure_work);
    tested.restore(checkpoint);
    check_state_equal(p.flow->state(), original);
    EXPECT_EQ(owned_volumes(*p.mesh), original_volumes);
    fail = false;
    const auto retry = tested.preview(dt);
    tested.commit(retry);
    check_state_equal(p.flow->state(), control.flow->state());
}
} // namespace
} // namespace SimpleFluid::Reacting
