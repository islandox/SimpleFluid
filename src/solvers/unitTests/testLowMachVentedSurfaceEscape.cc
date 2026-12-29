/** Independent vented-column thermodynamics, donor packets, and publication oracles. */
#include "MoM/details/EqmomPopulationStepper.hh"
#include "geometry/mesh/MultiRegionMesh.hh"
#include "solvers/LowMachEqmom.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "solvers/details/LowMachEqmomNativeSources.hh"
#include "solvers/details/LowMachFilmResponse.hh"
#include "solvers/details/LowMachVentedSurface.hh"
#include "solvers/unitTests/CoupledRestartTestSupport.hh"
#include "solvers/unitTests/QbmmRestartTestSupport.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_CommHelpers.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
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
using HeightCoupling = MixtureVentedSurfaceOptions::HeightCoupling;
constexpr std::size_t solution = 0, vapor = 1;
constexpr SpeciesId vapor_id = 3;
constexpr char family_name[] = "surface vapor";
constexpr char vapor_name[] = "V";
constexpr char cap[] = "zmax";
constexpr double ambient = 8., initial_temperature = 2., cv = 2., cp_liquid = 4., energy_reference = -.125;
constexpr double dt = .125, speed = .125;
constexpr ThermodynamicBounds bounds{.5, 12., .25, 128.};
constexpr std::array bubble_counts{.0625, .015625};
constexpr std::array mean_masses{.5625, 1.5};
constexpr double seeded_count = bubble_counts[0] + bubble_counts[1];
constexpr double seeded_kg = bubble_counts[0] * mean_masses[0] + bubble_counts[1] * mean_masses[1];

int ranks()
{
    return Tpetra::getDefaultComm()->getSize();
}

template<class T> T total(const Flow::Mesh& mesh, T local)
{
    T sum{};
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local, &sum);
    return sum;
}

Vector total(const Flow::Mesh& mesh, Vector local)
{
    return {total(mesh, local.x), total(mesh, local.y), total(mesh, local.z)};
}

void near(double actual, double expected, double scale, double tolerance = 2e-9)
{
    EXPECT_NEAR(actual, expected, tolerance * std::abs(scale));
}

void near(Vector actual, Vector expected, double scale, double tolerance = 2e-9)
{
    for (std::size_t d = 0; d < 3; ++d)
        near(actual.component(d), expected.component(d), scale, tolerance);
}

std::shared_ptr<Flow::Mesh> vessel(ArrReal z, ArrReal x, bool split_cap)
{
    const auto n = static_cast<std::size_t>(ranks());
    const std::size_t horizontal = split_cap && n >= 2 ? 2 : 1;
    Flow::Mesh::DistributionOptions distribution;
    distribution.allow_empty_partitions = true;
    distribution.orthogonal_partitions = std::array<std::size_t, 3>{horizontal, 1, n / horizontal};
    return std::make_shared<Flow::Mesh>(
        std::make_shared<Flow::Mesh::Cartesian>(Vec3D<ArrReal>{std::move(x), ArrReal{0., 1.}, std::move(z)}),
        distribution);
}

bool is_cap(const Flow::Mesh& mesh, LO face)
{
    return mesh.is_geometry_exterior_face(face) && mesh.boundary_batch_name(mesh.boundary_id(face)) == cap;
}

std::vector<double> accepted_flux(const Flow& flow)
{
    std::vector<double> out;
    for (const auto f : flow.volume_flux().owned_face_ids())
        out.push_back(flow.volume_flux().owned_value(f));
    return out;
}

std::vector<double> cell_volumes(const Flow::Mesh& mesh)
{
    std::vector<double> out;
    for (std::size_t c = 0; c < mesh.num_owned_cells(); ++c)
        out.push_back(mesh.cell_volume(static_cast<LO>(c)));
    return out;
}

struct Configuration
{
    double density = 8., expansion = 0., compressibility = 0.;
    double slip = 0., ordinary_gas_moles = 0.;
    bool stratified = false, walls = false, supplied_drift = false, capillary = false;
    bool seed_all_layers = false, reacting_vapor = false;
    std::optional<Scheme> scheme;
};

struct Vessel
{
    const std::shared_ptr<Flow::Mesh> mesh;
    const double height, area;
    const Configuration config;
    std::shared_ptr<const SpeciesCatalog> catalog;
    std::shared_ptr<const MixtureThermodynamics> liquid, gas;
    std::shared_ptr<const EqmomPopulationSchema> family;
    std::shared_ptr<Flow> flow;
    Flow::Options options;
    Flow::State initial;
    Vessel(
        ArrReal z, ArrReal x, bool split_cap, Configuration configuration = {}, std::shared_ptr<Flow::Mesh> input = {})
        : mesh(input ? std::move(input) : vessel(z, x, split_cap)), height(z.back()), area(x.back()),
          config(configuration)
    {
        catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
            {1, "L", 1., {{config.reacting_vapor ? "V" : "L", 1.}}, {SpeciesPhase::Liquid}},
            {2, "H", 1., {{"H", 1.}}, {SpeciesPhase::Liquid}},
            {vapor_id, vapor_name, 1., {{"V", 1.}},
                {SpeciesPhase::Dissolved, SpeciesPhase::Dispersed, SpeciesPhase::Resolved}}});
        gas = make_ideal_gas_mixture(catalog,
            std::vector<IdealGasCaloricSpecies>(3, {cv, initial_temperature, energy_reference}), bounds,
            EnergyConvention::IncludesFormationEnergy, 1.);
        liquid = make_linear_compressible_mixture_liquid(catalog, bounds,
            [settings = config](std::span<const double> n)
            {
                const double rho = settings.stratified ? (n[1] > .5 ? 4. : 2.) : settings.density;
                return LinearCompressibleMixtureLiquid{initial_temperature, ambient, rho, cp_liquid, settings.expansion,
                    settings.compressibility, energy_reference, settings.walls ? .04 : 0., 0.};
            });
        options.minimum_pressure = 2.;
        options.maximum_pressure = 32.;
        options.linear.preconditioner = LinearPreconditioner::None;
        options.linear.tolerance = 1e-12;
        if (config.reacting_vapor)
            options.qbmm_eos_law_identities = {
                ThermalLawIdentity{"reacting escape test liquid", 1, catalog->fingerprint()}, std::nullopt};
        options.phase_roles = {{Flow::PhaseRole::BulkLiquid, "pool"},
            {config.scheme ? Flow::PhaseRole::DispersedGas : Flow::PhaseRole::BulkGas,
                config.scheme ? family_name : "ordinary gas"}};
        if (config.scheme)
        {
            family = std::make_shared<const EqmomPopulationSchema>(catalog, catalog->fingerprint(), family_name,
                options.phase_roles[vapor], 1., std::vector<EqmomMassFraction>{{1, 0.}, {2, 0.}, {vapor_id, 1.}},
                std::vector<EqmomSegmentSpec>{
                    {.125, 1., EqmomKernelKind::Beta, 2, 4, 0}, {1., 2., EqmomKernelKind::Beta, 2, 4, 1}},
                EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::FiniteOutletRequired);
            options.eqmom_families = {nullptr, family};
            options.eqmom_model.scheme = *config.scheme;
            options.eqmom_model.use_supplied_drift = config.supplied_drift;
            if (*config.scheme == Scheme::KineticEuler && !config.supplied_drift)
                options.eqmom_slip_laws = {nullptr,
                    std::make_shared<const Flow::EqmomNativeSlipLaw>(Flow::EqmomNativeSlipLaw{"constant axial slip", 1,
                        catalog->fingerprint(), [drift = config.slip](const EqmomSlipSample&, const EqmomSolverCell&)
                        { return Vector{0., 0., drift}; }, [](std::size_t, const Vector& a) { return a.norm(); }})};
            if (config.capillary)
                options.eqmom_surface_tension_laws = {nullptr,
                    std::make_shared<const SurfaceTensionLaw>(make_constant_surface_tension_law(
                        .0625, "escape rejection tension", 1, bounds.minimum_temperature, bounds.maximum_temperature))};
        }
        if (config.walls)
        {
            options.wall_momentum.policy = Flow::WallMomentumPolicy::PhysicalViscousWalls;
            options.mixture_dynamic_viscosity = [](auto, auto) { return .04; };
            if (config.reacting_vapor)
                options.qbmm_mixture_viscosity_identity =
                    ThermalLawIdentity{"reacting escape test viscosity", 1, catalog->fingerprint()};
            for (const auto* name : {"xmin", "xmax", "ymin", "ymax", "zmin", cap})
                options.wall_momentum.patches[name] = {};
            options.wall_momentum.patches[cap].condition = Flow::WallVelocityCondition::MovingFreeSurfaceCap;
        }
        initial.thermodynamic_pressure = ambient;
        for (std::size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            const auto cell = static_cast<LO>(c);
            const double center = mesh->cell_centroid(cell).z;
            const double volume = mesh->cell_volume(cell);
            const bool bottom = center < 1.;
            const bool top = center > z[z.size() - 2];
            const double p = config.stratified ? ambient + (bottom ? .5 : .125) : ambient;
            const double density = config.stratified ? (bottom ? 4. : 2.) : config.density;
            const double gas_moles = config.scheme
                                         ? ((top || config.seed_all_layers) && !config.capillary ? seeded_kg : 0.)
                                         : config.ordinary_gas_moles;
            const double volume_gas = gas_moles * initial_temperature / p;
            const double liquid_mass = (volume - volume_gas) * density;
            const double solute = config.scheme ? .0625 : 0.;
            const double solvent = liquid_mass - solute;
            auto& state = initial.cells.emplace_back();
            state.mechanical_pressure = p - ambient;
            state.phases = {
                {liquid,
                    {config.stratified && bottom ? 0. : solvent, config.stratified && bottom ? solvent : 0., solute}, p,
                    liquid_mass * energy_reference, initial_temperature},
                {gas, {0., 0., gas_moles}, p, gas_moles * energy_reference, gas_moles > 0. ? initial_temperature : 0.}};
            if (!config.scheme)
                continue;
            const double count = gas_moles > 0. ? seeded_count : 0.;
            EqmomExpandedMoments moments{std::vector<double>(family->total_moment_width())};
            if (count > 0.)
                for (std::size_t bin = 0; bin < bubble_counts.size(); ++bin)
                {
                    const auto raw = moments.segment(*family, bin);
                    for (std::size_t k = 0; k < raw.size(); ++k)
                        raw[k] = bubble_counts[bin] / (1. + k);
                }
            const auto shape = eqmom_pack_moments(*family, count, state.phases[vapor].moles, moments);
            state.eqmom_shape = {std::nullopt, shape};
            state.phase_numbers = {std::nullopt, count};
            const Vector drift{0., 0., top ? config.slip : 0.};
            if (config.supplied_drift)
                state.drift_velocity = {Vector{}, drift};
        }
    }

    void initialize()
    {
        flow = std::make_shared<Flow>(mesh, std::vector{liquid, gas}, options);
        flow->initialize(initial);
    }

    MixtureVentedSurfaceOptions surface(bool escaping) const
    {
        MixtureVentedSurfaceOptions controls;
        controls.mesh = mesh;
        controls.top_boundary = cap;
        controls.ambient_pressure = ambient;
        controls.vessel = {.bottom_elevation = 0., .top_elevation = 2 * height, .cross_section_area = area};
        controls.coupling.minimum_absolute_pressure = 2.;
        controls.coupling.maximum_absolute_pressure = 32.;
        controls.escape_eqmom = escaping;
        return controls;
    }

    ReactingMixtureOptions reacting(MixtureVentedSurfaceOptions surface_options, double heat = 0.) const
    {
        ReactingMixtureOptions controls;
        controls.mechanism = std::make_shared<const ReactionMechanism>(
            catalog, std::vector<ReactionDefinition>{}, gas->energy_convention());
        controls.phases = {
            {SpeciesPhase::Liquid, {}, {SpeciesPhase::Liquid, SpeciesPhase::Liquid, SpeciesPhase::Dissolved}},
            {family ? SpeciesPhase::Dispersed : SpeciesPhase::Resolved, family ? family_name : "", {}}};
        controls.vented_surface = std::make_shared<const MixtureVentedSurfaceOptions>(std::move(surface_options));
        if (heat != 0.)
        {
            controls.source_identity = "vented vessel prescribed heat";
            controls.source = [heat](const CoupledReactionContext&, double)
            {
                ReactionSourceInput source;
                source.heat.integratedEnergy = heat;
                return source;
            };
        }
        if (config.stratified)
            controls.body_acceleration = Vector{0., 0., -.125};
        return controls;
    }
};

ReactingMixtureOptions reacting_vapor_controls(const Vessel& v, MixtureVentedSurfaceOptions surface)
{
    auto controls = v.reacting(std::move(surface));
    controls.mechanism = std::make_shared<const ReactionMechanism>(v.catalog,
        std::vector<ReactionDefinition>{{1, "liquid to dissolved vapor",
            {{1, SpeciesPhase::Liquid, -1., {}}, {vapor_id, SpeciesPhase::Dissolved, 1., {}}}, 0.}},
        v.gas->energy_convention());
    return controls;
}

class LowMachVentedSurfaceEscape : public testing::Test
{
    void SetUp() override
    {
        if (const auto* expected = std::getenv("SIMPLEFLUID_VENTED_SURFACE_RANKS"))
            ASSERT_EQ(ranks(), std::stoi(expected));
        RecordProperty("actual_mpi_ranks", ranks());
    }
};

struct Inventory
{
    std::array<double, 3> moles{};
    double mass = 0., energy = 0., count = 0.;
    Vector momentum{};
    std::vector<double> moments;
};

Inventory inventory(const Vessel& v, const Flow::State& state)
{
    Inventory result;
    if (v.family)
        result.moments.resize(v.family->total_moment_width());
    for (const auto& cell : state.cells)
    {
        double mass = 0.;
        for (const auto& phase : cell.phases)
        {
            result.energy += phase.internal_energy;
            for (std::size_t s = 0; s < phase.moles.size(); ++s)
            {
                result.moles[s] += phase.moles[s];
                mass += phase.moles[s]; // Every fixture species has molar mass 1 kg/mol.
            }
        }
        result.mass += mass;
        result.momentum = result.momentum + cell.velocity * mass;
        if (!v.family)
            continue;
        if (!cell.eqmom_kinetic_drift_momentum.empty() && cell.eqmom_kinetic_drift_momentum[vapor])
            result.momentum = result.momentum + *cell.eqmom_kinetic_drift_momentum[vapor];
        const double count = *cell.phase_numbers[vapor];
        result.count += count;
        const auto moments = eqmom_unpack_moments(*v.family, count, cell.phases[vapor].moles, *cell.eqmom_shape[vapor]);
        for (std::size_t k = 0; k < result.moments.size(); ++k)
            result.moments[k] += moments.moments[k];
    }
    for (double& m : result.moles)
        m = total(*v.mesh, m);
    for (double& m : result.moments)
        m = total(*v.mesh, m);
    result.mass = total(*v.mesh, result.mass);
    result.energy = total(*v.mesh, result.energy);
    result.count = total(*v.mesh, result.count);
    result.momentum = total(*v.mesh, result.momentum);
    return result;
}

double receiver_amount(const FreeSurfaceDiagnostics& d)
{
    const auto it = d.vented_gas_moles.find(vapor_name);
    return it == d.vented_gas_moles.end() ? 0. : it->second;
}

void check_open_budget(const Inventory& before, const Inventory& after, const Coupler::Diagnostics& d,
    const Flow::EqmomEscapeReceipt* escape = nullptr, double birth_count = 0.,
    std::span<const double> film_moments = {}, std::array<double, 3> chemical_change = {})
{
    const double lost_mass = escape ? escape->mass_kg : 0.;
    for (std::size_t s = 0; s < before.moles.size(); ++s)
    {
        const double lost_moles = escape ? escape->species_moles[s] : 0.;
        near(after.moles[s] + lost_moles, before.moles[s] + chemical_change[s], before.moles[s]);
    }
    near(after.mass + lost_mass, before.mass, before.mass);
    const double lost_energy = escape ? escape->internal_energy_J : 0.;
    near(after.energy + lost_energy, before.energy + d.external_heat + d.flow.pressure_work, before.mass * cv);
    const Vector lost_momentum = escape ? escape->physical_momentum : Vector{};
    near(after.momentum - before.momentum + lost_momentum,
        d.flow.external_impulse + d.flow.pressure_impulse + d.flow.wall_viscous_impulse, before.mass);
    if (!escape)
        return;
    near(after.count + escape->count, before.count + birth_count, before.count + birth_count);
    for (std::size_t k = 0; k < before.moments.size(); ++k)
    {
        const double created = film_moments.empty() ? (k < 5 ? birth_count / (1. + k) : 0.) : film_moments[k];
        near(after.moments[k] + escape->moments.moments[k], before.moments[k] + created, before.count + birth_count);
    }
}

void check_surface(const Vessel& v, const Coupler::Trial& trial, double pressure = ambient)
{
    ASSERT_TRUE(trial.diagnostics().vented_surface);
    const auto& control = *trial.diagnostics().vented_surface;
    ASSERT_TRUE(trial.diagnostics().flow.vented_surface);
    const auto& flow = *trial.diagnostics().flow.vented_surface;
    EXPECT_EQ(control.surface.headspace.pressure, pressure);
    near(control.geometry_elevation, flow.mesh_volume_m3 / v.area, v.height);
    near(flow.liquid_volume_m3 + flow.gas_volume_m3, flow.mesh_volume_m3, flow.mesh_volume_m3);
    near(flow.volume_residual_m3, 0., flow.mesh_volume_m3);
    near(flow.top_pressure_residual_pa, 0., pressure, 2e-11);
    int faces = 0;
    for (const auto f : v.flow->volume_flux().owned_face_ids())
        if (is_cap(*v.mesh, f))
        {
            ++faces;
            const auto& flux = trial.owned_phase_transport()[v.flow->volume_flux().owned_row(f)];
            EXPECT_EQ(flux.carrier_volume_flux, flux.mesh_volume_flux);
        }
    EXPECT_GT(total(*v.mesh, faces), 0);
}

void check_same(const Flow::State& a, const Flow::State& b, bool revision);
void check_same_surface(const MixtureVentedSurfaceDiagnostics& a, const MixtureVentedSurfaceDiagnostics& b);

void check_coupled_height_work(const Coupler::Trial& trial, int corrector_limit)
{
    const auto& diagnostics = trial.diagnostics();
    ASSERT_TRUE(diagnostics.vented_surface);
    const auto& surface = *diagnostics.vented_surface;
    const auto& heights = surface.height_timings;
    ASSERT_FALSE(heights.empty());
    EXPECT_EQ(heights.size(), static_cast<std::size_t>(surface.height_iterations));
    EXPECT_EQ(heights.back().elevation, surface.geometry_elevation);
    EXPECT_FALSE(heights.front().warm_started);
    int correctors = 0, sources = 0;
    for (const auto& height : heights)
    {
        EXPECT_GE(height.correctors, 1);
        EXPECT_EQ(height.correctors, height.source_evaluations);
        correctors += height.correctors;
        sources += height.source_evaluations;
    }
    EXPECT_LE(correctors, corrector_limit);
    EXPECT_EQ(diagnostics.correctors, correctors);
    EXPECT_EQ(diagnostics.flow.correctors, correctors);
    EXPECT_EQ(diagnostics.flow.source_evaluations, sources);
    EXPECT_GE(heights.back().source_evaluations, 2);
    EXPECT_EQ(
        trial.transport_snapshot().stage.corrector + 1, static_cast<std::size_t>(heights.back().source_evaluations));
    EXPECT_EQ(diagnostics.flow.gross_residual_evaluations.size(),
        static_cast<std::size_t>(heights.back().source_evaluations));
}

// A shifted gas distinguishes e(T,p_b) from e(T,p_carrier) even at uniform T.
// Solve the Young-Laplace radius cubic independently of the pressure solver.
constexpr double pressure_shift = .25, sigma0 = .0625, sigma_T = -.00390625;
struct BubblePoint
{
    double radius, volume, pressure, energy;
};

BubblePoint bubble_point(double mass, double t, double p)
{
    const double sigma = sigma0 + sigma_T * (t - initial_temperature);
    constexpr double sphere = 4. * std::numbers::pi / 3.;
    double lo = 0., hi = std::cbrt(mass * t / (sphere * (p + pressure_shift)));
    for (int i = 0; i < 64; ++i)
    {
        const double r = std::midpoint(lo, hi);
        if (sphere * r * r * ((p + pressure_shift) * r + 2. * sigma) < mass * t)
            lo = r;
        else
            hi = r;
    }
    const double r = std::midpoint(lo, hi), volume = sphere * r * r * r;
    return {r, volume, p + 2. * sigma / r,
        mass * (energy_reference + cv * (t - initial_temperature)) + pressure_shift * volume};
}

constexpr std::array signed_slip{speed, -.5 * speed};

void seed_intact(Vessel& v, ThermodynamicBounds gas_bounds = bounds)
{
    v.gas = std::make_shared<const MixtureThermodynamics>(v.catalog, gas_bounds, EOSKind::Gas,
        EnthalpyPressureDependence::PressureIndependent,
        [](double t, double p, std::span<const double> x)
        {
            const double volume = t / (p + pressure_shift), rho = 1. / volume;
            const double energy = energy_reference + cv * (t - initial_temperature) + pressure_shift * volume;
            return MixtureThermodynamicPoint{rho, energy, energy + p * volume,
                cv + pressure_shift / (p + pressure_shift), -pressure_shift * volume / (p + pressure_shift), -rho / t,
                1. / t, {p * x[0], p * x[1], p * x[2]}, {}};
        });
    const auto id = v.catalog->fingerprint();
    v.options.qbmm_eos_law_identities = {
        ThermalLawIdentity{"incompressible pool", 1, id}, ThermalLawIdentity{"pressure-dependent gas energy", 1, id}};
    v.options.eqmom_surface_tension_laws = {nullptr,
        std::make_shared<const SurfaceTensionLaw>(SurfaceTensionLaw{"linear surface tension", 1,
            bounds.minimum_temperature, bounds.maximum_temperature, false,
            [](double t) { return SurfaceTensionPoint{sigma0 + sigma_T * (t - initial_temperature), sigma_T}; }})};
    if (!v.config.supplied_drift)
        v.options.eqmom_slip_laws = {nullptr,
            std::make_shared<const Flow::EqmomNativeSlipLaw>(Flow::EqmomNativeSlipLaw{"two-speed intact outlet", 1, id,
                [](const EqmomSlipSample& sample, const EqmomSolverCell& cell)
                {
                    const auto expected =
                        bubble_point(sample.point.physical_mass_kg, sample.temperature_K, cell.carrier_pressure_pa);
                    near(sample.radius_m, expected.radius, expected.radius, 2.e-11);
                    near(sample.volume_m3, expected.volume, expected.volume, 2.e-11);
                    near(sample.absolute_pressure_pa, expected.pressure, expected.pressure, 2.e-11);
                    near(sample.internal_energy_J, expected.energy, expected.energy, 2.e-11);
                    return Vector{0., 0., signed_slip.at(sample.point.segment_index)};
                },
                [](size_t, const Vector& a) { return speed * a.norm(); }})};
    for (size_t c = 0; c < v.initial.cells.size(); ++c)
    {
        auto& cell = v.initial.cells[c];
        const auto lid = static_cast<LO>(c);
        auto& gas = cell.phases[vapor];
        gas.thermodynamics = v.gas;
        if (!v.config.seed_all_layers && v.mesh->cell_centroid(lid).z < v.height - .5)
            continue;
        double gas_volume = 0., gas_energy = 0.;
        EqmomExpandedMoments moments{std::vector<double>(v.family->total_moment_width())};
        for (size_t bin = 0; bin < bubble_counts.size(); ++bin)
        {
            const auto physical = bubble_point(mean_masses[bin], initial_temperature, ambient);
            gas_volume += bubble_counts[bin] * physical.volume;
            gas_energy += bubble_counts[bin] * physical.energy;
            auto raw = moments.segment(*v.family, bin);
            for (size_t k = 0; k < raw.size(); ++k)
                raw[k] = std::ldexp(bubble_counts[bin], -static_cast<int>(k));
        }
        const double mass = v.config.density * (v.mesh->cell_volume(lid) - gas_volume);
        auto& liquid = cell.phases[solution];
        liquid.moles.front() = mass - liquid.moles.back();
        liquid.internal_energy = mass * energy_reference;
        gas.moles.back() = seeded_kg;
        gas.internal_energy = gas_energy;
        gas.temperature = initial_temperature;
        cell.phase_numbers[vapor] = seeded_count;
        cell.eqmom_shape[vapor] = eqmom_pack_moments(*v.family, seeded_count, gas.moles, moments);
    }
}

MixtureVentedSurfaceOptions intact_surface(const Vessel& v)
{
    auto surface = v.surface(true);
    surface.eqmom_escape_policy = EqmomEscapePolicy::IntactBubbles;
    return surface;
}

TEST_F(LowMachVentedSurfaceEscape, WarmIntactGasUsesTheCarrierPressureDomain)
{
    Vessel v({0., 1.}, {0., 1.}, false, {.capillary = true, .scheme = Scheme::KineticEuler});
    auto gas_bounds = bounds;
    gas_bounds.minimum_pressure = ambient + .03125;
    for (const double m : mean_masses)
        ASSERT_GT(bubble_point(m, initial_temperature, ambient).pressure, gas_bounds.minimum_pressure);
    seed_intact(v, gas_bounds);
    v.initialize();
    auto surface = intact_surface(v);
    surface.warm_start_height_iterations = true;
    surface.collect_height_timings = true;
    Coupler controller(v.flow, v.reacting(surface, .5));
    const auto trial = controller.preview(dt);
    check_surface(v, trial);
    const auto& work = trial.diagnostics().vented_surface->height_timings;
    ASSERT_GT(work.size(), 1U);
    EXPECT_TRUE(work.back().warm_started);
    for (const auto& cell : trial.state().cells)
        EXPECT_LT(cell.phases[solution].absolute_pressure, gas_bounds.minimum_pressure);
    check_open_budget(inventory(v, v.flow->state()), inventory(v, trial.state()), trial.diagnostics(),
        &trial.diagnostics().flow.eqmom_escape.at(vapor).value());
}

TEST_F(LowMachVentedSurfaceEscape, IntactKineticEscapeCarriesLaplaceVolumeSignedGasEnergyAndImpulse)
{
    constexpr double heat = .5;
    Vessel v({0., 1.}, {0., 1.}, false, {.capillary = true, .scheme = Scheme::KineticEuler});
    seed_intact(v);
    v.initialize();
    EXPECT_EQ(total(*v.mesh, int(v.mesh->num_owned_cells() == 0)), ranks() - 1);
    auto surface = intact_surface(v);
    bool fail = false;
    surface.validate_preview = [&](const auto&)
    {
        if (fail && Tpetra::getDefaultComm()->getRank() == 0)
            throw std::runtime_error("Injected receiver rejection after intact escape.");
    };
    Coupler coupler(v.flow, v.reacting(surface, heat));
    const auto before = inventory(v, v.flow->state());
    const auto initial = coupler.checkpoint();
    const auto epoch = v.mesh->geometry_epoch();
    const auto trial = coupler.preview(dt);
    check_surface(v, trial);
    const auto& d = trial.diagnostics();
    const auto& outgoing = d.flow.eqmom_escape.at(vapor).value();
    const auto small = bubble_point(mean_masses[0], initial_temperature, ambient);
    const auto large = bubble_point(mean_masses[1], initial_temperature, ambient);
    const double n = dt * speed * bubble_counts[0], mass = n * mean_masses[0], volume = n * small.volume;
    near(outgoing.count, n, n);
    near(outgoing.mass_kg, mass, mass);
    near(outgoing.species_moles.at(2), mass, mass);
    near(outgoing.internal_energy_J, n * small.energy, n * small.energy);
    EXPECT_LT(outgoing.internal_energy_J, 0.);
    near(outgoing.material_volume_m3, volume, volume);
    EXPECT_LT(outgoing.material_volume_m3, mass * initial_temperature / ambient);
    near(outgoing.boundary_pressure_work_J, ambient * volume, ambient * volume);
    near(outgoing.exported_enthalpy_J, n * small.energy + ambient * volume, ambient * volume);
    near(outgoing.physical_momentum, {0., 0., speed * mass}, speed * mass);
    near(outgoing.drift_momentum, {0., 0., speed * mass}, speed * mass);
    for (size_t bin = 0; bin < bubble_counts.size(); ++bin)
    {
        const auto raw = outgoing.moments.segment(*v.family, bin);
        for (size_t k = 0; k < raw.size(); ++k)
            near(raw[k], bin == 0 ? std::ldexp(n, -static_cast<int>(k)) : 0., bin == 0 ? n : 0.);
    }
    const double liquid_mass =
        v.config.density * (1. - bubble_counts[0] * small.volume - bubble_counts[1] * large.volume);
    const auto retained_volume = [&](double t)
    {
        return (bubble_counts[0] - n) * bubble_point(mean_masses[0], t, ambient).volume +
               bubble_counts[1] * bubble_point(mean_masses[1], t, ambient).volume;
    };
    const double capacity = liquid_mass * cp_liquid + (seeded_kg - mass) * cv;
    double lo = initial_temperature, hi = initial_temperature + heat / capacity;
    for (int i = 0; i < 60; ++i)
    {
        const double t = std::midpoint(lo, hi);
        if (capacity * (t - initial_temperature) +
                (ambient + pressure_shift) * (retained_volume(t) - retained_volume(initial_temperature)) <
            heat)
            lo = t;
        else
            hi = t;
    }
    const double t = std::midpoint(lo, hi), level = liquid_mass / v.config.density + retained_volume(t);
    near(d.vented_surface->geometry_elevation, level, 1., 3.e-10);
    near(d.flow.vented_surface->gas_volume_m3, retained_volume(t), retained_volume(t));
    near(d.flow.pressure_work, -ambient * (level - 1. + volume), ambient * volume);
    for (const auto& cell : trial.state().cells)
    {
        near(cell.phases[vapor].temperature, t, t);
        near(cell.phases[vapor].absolute_pressure, ambient, ambient);
        near(cell.phases[vapor].internal_energy,
            (seeded_kg - mass) * (energy_reference + cv * (t - initial_temperature)) +
                pressure_shift * retained_volume(t),
            seeded_kg * cv * t);
    }
    check_open_budget(before, inventory(v, trial.state()), d, &outgoing);
    fail = true;
    EXPECT_THROW((void) coupler.preview(dt), std::exception);
    EXPECT_EQ(v.mesh->geometry_epoch(), epoch);
    EXPECT_EQ(coupler.diagnostics().vented_surface->receiver.at(vapor)->mass_kg, 0.);
    coupler.commit(trial);
    const auto& receiver = coupler.diagnostics().vented_surface->receiver.at(vapor).value();
    EXPECT_EQ(receiver.mass_kg, outgoing.mass_kg);
    EXPECT_EQ(receiver.internal_energy_J, outgoing.internal_energy_J);
    EXPECT_EQ(receiver.material_volume_m3, outgoing.material_volume_m3);
    EXPECT_EQ(receiver.physical_momentum, outgoing.physical_momentum);
    EXPECT_THROW(coupler.commit(trial), std::exception);
    EXPECT_EQ(coupler.diagnostics().vented_surface->receiver.at(vapor)->mass_kg, outgoing.mass_kg);
    coupler.restore(initial);
    EXPECT_EQ(coupler.diagnostics().vented_surface->receiver.at(vapor)->mass_kg, 0.);
    EXPECT_EQ(v.flow->state().time, 0.);
}

TEST_F(LowMachVentedSurfaceEscape, IntactGasVolumeHeatingUsesRetainedBubblesAtTheRateTemperature)
{
    constexpr double power_per_m3 = 8.;
    Vessel v({0., 1.}, {0., 1.}, false, {.capillary = true, .scheme = Scheme::KineticEuler});
    seed_intact(v);
    v.initialize();
    const auto before = inventory(v, v.flow->state());
    auto controls = v.reacting(intact_surface(v));
    controls.source_identity = "uniform heating per gas volume";
    int evaluations = 0;
    double last_volume = 0.;
    controls.source = [&](const CoupledReactionContext& context, double)
    {
        ++evaluations;
        const auto& phase = context.thermodynamic_trial.phases[vapor];
        const auto& environment = context.reaction.environment;
        const auto small = bubble_point(mean_masses[0], phase.temperature, phase.absolute_pressure);
        const auto large = bubble_point(mean_masses[1], phase.temperature, phase.absolute_pressure);
        const double retained = bubble_counts[0] * (1. - speed * dt);
        last_volume = retained * small.volume + bubble_counts[1] * large.volume;
        near(environment.gasVolume.value(), last_volume, last_volume, 2.e-11);
        near(phase.internal_energy, retained * small.energy + bubble_counts[1] * large.energy,
            seeded_kg * cv * phase.temperature, 2.e-11);
        ReactionSourceInput input;
        input.heat.rate = VolumetricHeatRate{power_per_m3, SourceVolumeBasis::GasVolume};
        return input;
    };
    int source_calls = 0;
    controls.eqmom_population = std::make_shared<const MixtureEqmomProvider>(MixtureEqmomProvider{
        {"intact rate sample", 1, v.catalog->fingerprint()}, [&](const MixtureEqmomContext& context)
        {
            ++source_calls;
            const auto& state = context.phases[vapor];
            const auto* sample = context.capillary;
            EXPECT_NE(sample, nullptr);
            if (!sample)
                return EqmomEventBatch{};
            EXPECT_EQ(sample->points.size(), context.quadrature.points.size());
            EXPECT_EQ(sample->total_volume_m3, context.phase_volumes[vapor]);
            EXPECT_EQ(sample->total_internal_energy_J, state.internal_energy);
            near(sample->total_volume_m3, last_volume, last_volume, 2.e-11);
            EXPECT_EQ(sample->d_surface_tension_dT_N_per_m_K, sigma_T);
            for (size_t i = 0; i < sample->points.size(); ++i)
            {
                const auto& point = context.quadrature.points.at(i);
                const auto& node = sample->points[i].node;
                EXPECT_EQ(sample->points[i].sample.segment_index, point.segment_index);
                EXPECT_EQ(node.mass_kg, point.physical_mass_kg);
                EXPECT_EQ(node.count, point.weight);
                const auto b = bubble_point(point.physical_mass_kg, state.temperature, state.absolute_pressure);
                near(node.radius_m, b.radius, b.radius, 2.e-11);
                near(node.absolute_pressure_pa, b.pressure, b.pressure, 2.e-11);
                near(node.laplace_pressure_pa, b.pressure - state.absolute_pressure, b.pressure, 2.e-11);
                near(node.internal_energy_J, b.energy, b.energy, 2.e-11);
            }
            return EqmomEventBatch{};
        }});
    Coupler coupler(v.flow, controls);
    const auto trial = coupler.preview(dt);
    const auto& d = trial.diagnostics();
    EXPECT_GT(total(*v.mesh, evaluations), 1);
    EXPECT_EQ(source_calls, evaluations);
    const double heat = power_per_m3 * dt * total(*v.mesh, last_volume);
    near(d.external_heat, heat, heat, 2.e-11);
    EXPECT_GT(heat, 0.);
    check_surface(v, trial);
    check_open_budget(before, inventory(v, trial.state()), d, &d.flow.eqmom_escape.at(vapor).value());
}

TEST_F(LowMachVentedSurfaceEscape, IntactSuppliedDriftExportsOnlyOutwardGasInBothRungeKuttaStages)
{
    using coupled_restart_test::canonical_v14_body;
    for (const auto scheme : {Scheme::KineticEuler, Scheme::RealizableLinearSSPRK2, Scheme::TvdMc})
        for (const double drift : {-speed, 0., speed})
        {
            SCOPED_TRACE(testing::Message() << "scheme=" << static_cast<int>(scheme) << " drift=" << drift);
            const Configuration config{.expansion = 1. / 64.,
                .compressibility = 1. / 128.,
                .slip = drift,
                .supplied_drift = true,
                .capillary = true,
                .scheme = scheme};
            Vessel v({0., 1., 2.}, {0., 1., 2.}, true, config);
            seed_intact(v);
            v.initialize();
            constexpr double heat = -.5;
            Coupler controller(v.flow, v.reacting(intact_surface(v), heat));
            const auto before = inventory(v, v.flow->state());
            const auto trial = controller.preview(dt);
            check_surface(v, trial);
            const auto& d = trial.diagnostics();
            const auto& out = d.flow.eqmom_escape.at(vapor).value();
            const auto level = d.vented_surface->geometry_elevation;
            EXPECT_LT(level, v.height);
            // The lower donor is vacant. Each cap row starts at unit height and sees only
            // the prescribed axial slip relative to the contracting, liquid-tight surface.
            const double first = dt * std::max(0., drift), second = first * (1. - first) * v.height / level;
            const double fraction = scheme == Scheme::KineticEuler ? first : .5 * (first + second);
            double volume = 0., energy = 0.;
            for (size_t bin = 0; bin < bubble_counts.size(); ++bin)
            {
                const auto b = bubble_point(mean_masses[bin], initial_temperature, ambient);
                const double n = v.area * fraction * bubble_counts[bin];
                volume += n * b.volume;
                energy += n * b.energy;
                const auto raw = out.moments.segment(*v.family, bin);
                for (size_t k = 0; k < raw.size(); ++k)
                    near(raw[k], std::ldexp(n, -static_cast<int>(k)), n);
            }
            const double mass = v.area * fraction * seeded_kg;
            near(out.count, v.area * fraction * seeded_count, mass);
            near(out.mass_kg, mass, mass);
            near(out.internal_energy_J, energy, energy);
            near(out.material_volume_m3, volume, volume);
            near(out.boundary_pressure_work_J, ambient * volume, ambient * volume);
            near(out.exported_enthalpy_J, energy + ambient * volume, ambient * volume);
            near(out.physical_momentum, {0., 0., drift * mass}, drift * mass);
            near(out.drift_momentum, {0., 0., drift * mass}, drift * mass);
            check_open_budget(before, inventory(v, trial.state()), d, &out);
            controller.commit(trial);
            const auto& received = controller.diagnostics().vented_surface->receiver.at(vapor).value();
            EXPECT_EQ(received.material_volume_m3, out.material_volume_m3);
            EXPECT_EQ(received.internal_energy_J, out.internal_energy_J);
            EXPECT_EQ(received.physical_momentum, out.physical_momentum);
            if (drift > 0. && scheme != Scheme::KineticEuler)
            {
                const auto image = controller.serialize_coupled_restart();
                Vessel fresh({0., 1., 2.}, {0., 1., 2.}, true, config);
                seed_intact(fresh);
                fresh.initialize();
                Coupler resumed(fresh.flow, fresh.reacting(intact_surface(fresh), heat));
                resumed.restore_coupled_restart(image);
                (void) resumed.advance(dt);
                (void) controller.advance(dt);
                EXPECT_EQ(canonical_v14_body(resumed.serialize_coupled_restart()),
                    canonical_v14_body(controller.serialize_coupled_restart()));
            }
        }
}

TEST_F(LowMachVentedSurfaceEscape, IntactOutletRequiresExplicitAndUniformSelection)
{
    Vessel v({0., 1.}, {0., 1.}, false, {.capillary = true, .scheme = Scheme::KineticEuler});
    seed_intact(v);
    v.initialize();
    const auto rejects = [&](MixtureVentedSurfaceOptions surface)
    {
        const auto epoch = v.mesh->geometry_epoch();
        EXPECT_THROW({ Coupler invalid(v.flow, v.reacting(surface)); }, std::exception);
        EXPECT_EQ(v.mesh->geometry_epoch(), epoch);
        EXPECT_EQ(v.flow->state().time, 0.);
    };
    rejects(v.surface(true));
    auto invalid = intact_surface(v);
    invalid.escape_eqmom = false;
    rejects(invalid);
    invalid = v.surface(true);
    invalid.eqmom_escape_policy = static_cast<EqmomEscapePolicy>(99);
    rejects(invalid);
    if (ranks() > 1)
    {
        invalid = intact_surface(v);
        if (Tpetra::getDefaultComm()->getRank() == ranks() - 1)
            invalid.eqmom_escape_policy = EqmomEscapePolicy::CapillaryFree;
        rejects(invalid);
    }
    Coupler valid(v.flow, v.reacting(intact_surface(v)));
    EXPECT_GT(valid.preview(dt).diagnostics().flow.eqmom_escape.at(vapor)->count, 0.);
}

TEST_F(LowMachVentedSurfaceEscape, IntactV14RestoresSignedReceiverAndContinuesBitwise)
{
    namespace restart = Testing::QbmmRestart;
    using coupled_restart_test::canonical_v14_body;
    const Configuration config{.capillary = true, .scheme = Scheme::KineticEuler};
    constexpr double heat = .5;
    Vessel live({0., 1.}, {0., 1.}, false, config);
    seed_intact(live);
    live.initialize();
    Coupler controller(live.flow, live.reacting(intact_surface(live), heat));
    const auto& comm = *live.mesh->owned_cell_map()->getComm();
    if (const auto* expected = std::getenv("SIMPLEFLUID_INTACT_RANKS"))
        EXPECT_EQ(comm.getSize(), std::stoi(expected));
    const auto continue_image = [&](Coupler& fresh, const auto& first, const auto& second)
    {
        fresh.restore_coupled_restart(first);
        const auto receipt = fresh.diagnostics().vented_surface->receiver.at(vapor).value();
        EXPECT_LT(receipt.internal_energy_J, 0.);
        EXPECT_GT(receipt.material_volume_m3, 0.);
        const auto after = fresh.advance(dt);
        const auto& increment = after.flow.eqmom_escape.at(vapor).value();
        const auto& accumulated = after.vented_surface->receiver.at(vapor).value();
        EXPECT_GT(increment.count, 0.);
        near(accumulated.internal_energy_J, receipt.internal_energy_J + increment.internal_energy_J,
            std::abs(receipt.internal_energy_J) + std::abs(increment.internal_energy_J), 5.e-15);
        near(accumulated.material_volume_m3, receipt.material_volume_m3 + increment.material_volume_m3,
            accumulated.material_volume_m3, 5.e-15);
        near(accumulated.physical_momentum, receipt.physical_momentum + increment.physical_momentum,
            receipt.physical_momentum.norm() + increment.physical_momentum.norm(), 5.e-15);
        EXPECT_EQ(canonical_v14_body(fresh.serialize_coupled_restart()), canonical_v14_body(second));
    };
    if (const char* input = std::getenv("SIMPLEFLUID_INTACT_READ"))
    {
        const auto first = restart::read_restart(comm, input, ".first");
        const auto second = restart::read_restart(comm, input, ".second");
        continue_image(controller, first, second);
        return;
    }
    (void) controller.advance(dt);
    const auto first = controller.serialize_coupled_restart();
    (void) controller.advance(dt);
    const auto second = controller.serialize_coupled_restart();
    if (const char* output = std::getenv("SIMPLEFLUID_INTACT_WRITE"))
    {
        restart::write_restart(comm, output, ".first", first);
        restart::write_restart(comm, output, ".second", second);
        return;
    }
    Vessel resumed({0., 1.}, {0., 1.}, false, config);
    seed_intact(resumed);
    resumed.initialize();
    Coupler fresh(resumed.flow, resumed.reacting(intact_surface(resumed), heat));
    continue_image(fresh, first, second);

    // A zero-tension family is admissible under both outlet contracts.
    // Isolate the configuration check by changing only the outlet convention.
    Vessel unchanged({0., 1.}, {0., 1.}, false, {.slip = speed, .scheme = Scheme::KineticEuler});
    unchanged.options.qbmm_eos_law_identities = {
        ThermalLawIdentity{"pool", 1, unchanged.catalog->fingerprint()}, std::nullopt};
    unchanged.initialize();
    std::vector<std::byte> image;
    {
        Coupler writer(unchanged.flow, unchanged.reacting(intact_surface(unchanged)));
        image = writer.serialize_coupled_restart();
    }
    Coupler other(unchanged.flow, unchanged.reacting(unchanged.surface(true)));
    const auto before = other.serialize_coupled_restart();
    EXPECT_THROW(other.restore_coupled_restart(image), std::exception);
    EXPECT_EQ(before, other.serialize_coupled_restart());
}

TEST_F(LowMachVentedSurfaceEscape, IntactReceiverRejectsInconsistentEnergyVolumeAndMomentumBeforeRestore)
{
    namespace wire = coupled_restart_io;
    Vessel v({0., 1.}, {0., 1.}, false, {.capillary = true, .scheme = Scheme::KineticEuler});
    seed_intact(v);
    v.initialize();
    Coupler controller(v.flow, v.reacting(intact_surface(v)));
    (void) controller.advance(dt);
    const auto retained = controller.preview(dt);
    const auto before = controller.serialize_coupled_restart();
    const auto epoch = v.mesh->geometry_epoch();
    const auto frame = coupled_restart_test::decode_envelope(before);
    // The final family ends with six scalar and six vector-component compensated sums.
    // Change the high word on EVERY rank and refresh both checksums so the inventory
    // comparison itself must reject the image, even on an empty owner.
    constexpr size_t stride = 2 * wire::word_size;
    ASSERT_GE(frame.vented.size(), 12 * stride);
    const auto* tail = frame.vented.last(12 * stride).data();
    const auto& receipt = controller.diagnostics().vented_surface->receiver.at(vapor).value();
    for (const auto [index, expected] : {std::pair{2, receipt.internal_energy_J},
             std::pair{3, receipt.material_volume_m3}, std::pair{8, receipt.physical_momentum.z}})
    {
        SCOPED_TRACE(index);
        const auto offset = static_cast<size_t>(tail - frame.body.data()) + index * stride;
        EXPECT_EQ(wire::Reader(frame.body.subspan(offset)).number(), expected);
        std::vector<std::byte> damaged(frame.body.begin(), frame.body.end());
        damaged.at(offset) ^= std::byte{1};
        Testing::QbmmRestart::append_restart_checksums(*v.mesh->owned_cell_map()->getComm(), damaged);
        EXPECT_THROW(controller.restore_coupled_restart(damaged), std::exception);
        EXPECT_EQ(v.mesh->geometry_epoch(), epoch);
        EXPECT_EQ(controller.serialize_coupled_restart(), before);
    }
    controller.commit(retained);
    EXPECT_EQ(v.flow->state().time, 2. * dt);
}

TEST_F(LowMachVentedSurfaceEscape, IntactLastStepEscapeMustMatchTheFamilyAndAmbientWorkOnRestore)
{
    namespace wire = coupled_restart_io;
    Vessel v({0., 1.}, {0., 1.}, false, {.capillary = true, .scheme = Scheme::KineticEuler});
    seed_intact(v);
    v.initialize();
    Coupler controller(v.flow, v.reacting(intact_surface(v)));
    (void) controller.advance(dt);
    const auto retained = controller.preview(dt);
    const auto before = controller.serialize_coupled_restart();
    const auto frame = coupled_restart_test::decode_envelope(before);
    const auto epoch = v.mesh->geometry_epoch();
    const auto& original = controller.diagnostics().flow.eqmom_escape.at(vapor).value();
    const auto encode = [](const Flow::EqmomEscapeReceipt& packet)
    {
        wire::Writer w;
        w.number(packet.count);
        w.double_vector(packet.moments.moments);
        w.double_vector(packet.species_moles);
        w.number(packet.mass_kg);
        w.number(packet.internal_energy_J);
        w.number(packet.material_volume_m3);
        w.vector(packet.physical_momentum);
        w.vector(packet.drift_momentum);
        w.number(packet.boundary_pressure_work_J);
        w.number(packet.exported_enthalpy_J);
        return w.bytes;
    };
    // Isolate the global last-step packet in the solver frame. The cumulative receiver
    // in the controller frame stays valid, and all ranks carry the same mutated values.
    const auto match = std::ranges::search(frame.solver, encode(original));
    ASSERT_FALSE(match.empty());
    const auto offset = std::to_address(match.begin()) - frame.body.data();
    const auto reject = [&](auto change)
    {
        auto packet = original;
        change(packet);
        const auto encoded = encode(packet);
        ASSERT_EQ(encoded.size(), match.size());
        std::vector<std::byte> damaged(frame.body.begin(), frame.body.end());
        std::ranges::copy(encoded, damaged.begin() + offset);
        Testing::QbmmRestart::append_restart_checksums(*v.mesh->owned_cell_map()->getComm(), damaged);
        EXPECT_THROW(controller.restore_coupled_restart(damaged), std::exception);
        EXPECT_EQ(v.mesh->geometry_epoch(), epoch);
        EXPECT_EQ(controller.serialize_coupled_restart(), before);
    };
    reject([](auto& packet) { packet.material_volume_m3 *= 2.; });
    reject([](auto& packet) { packet.boundary_pressure_work_J *= .5; });
    reject([](auto& packet) { packet.exported_enthalpy_J = packet.internal_energy_J; });
    reject([](auto& packet) { packet.count *= .5; });
    reject([](auto& packet) { packet.mass_kg = -packet.mass_kg; });
    reject(
        [](auto& packet)
        {
            packet.count = packet.mass_kg = packet.material_volume_m3 = packet.internal_energy_J = 0.;
            packet.boundary_pressure_work_J = packet.exported_enthalpy_J = 0.;
            std::ranges::fill(packet.species_moles, 0.);
            std::ranges::fill(packet.moments.moments, 0.);
            // A nonzero impulse alone cannot cross an idle cap.
        });
    reject(
        [](auto& packet)
        {
            packet.moments.moments.pop_back();
            packet.species_moles.push_back(0.);
        });
    controller.commit(retained);
    EXPECT_EQ(v.flow->state().time, 2. * dt);
}

TEST_F(LowMachVentedSurfaceEscape, IntactContinuousSupportMustFitTheInternalPressureBranch)
{
    Vessel v({0., 1.}, {0., 1.}, false, {.capillary = true, .scheme = Scheme::KineticEuler});
    seed_intact(v);
    constexpr double upper = 8.61;
    // The smallest point of the four-point uniform Beta rule fits. The
    // continuous lower endpoint does not. Checking only nodes would pass.
    const double smallest_sample = .125 + .875 * .06943184420297371;
    EXPECT_LT(bubble_point(smallest_sample, initial_temperature, ambient).pressure, upper);
    EXPECT_GT(bubble_point(.125, initial_temperature, ambient).pressure, upper);
    v.options.eqmom_model.capillary_branch.internal_pressure_interval = CaloricPressureInterval{ambient, upper};
    for (auto& cell : v.initial.cells)
    {
        EqmomExpandedMoments raw{std::vector<double>(v.family->total_moment_width())};
        // Four-point Gauss-Legendre rule for the uniform density on [0,1].
        constexpr std::array abscissae{.06943184420297371, .33000947820757187, .6699905217924281, .9305681557970262};
        constexpr std::array weights{.17392742256872693, .32607257743127307, .32607257743127307, .17392742256872693};
        double volume = 0., energy = 0.;
        for (size_t bin = 0; bin < bubble_counts.size(); ++bin)
        {
            auto block = raw.segment(*v.family, bin);
            for (size_t k = 0; k < block.size(); ++k)
                block[k] = bubble_counts[bin] / (k + 1.);
            for (size_t i = 0; i < weights.size(); ++i)
            {
                const double m = bin == 0 ? .125 + .875 * abscissae[i] : 1. + abscissae[i];
                const auto point = bubble_point(m, initial_temperature, ambient);
                volume += bubble_counts[bin] * weights[i] * point.volume;
                energy += bubble_counts[bin] * weights[i] * point.energy;
            }
        }
        const double mass = (1. - volume) * v.config.density;
        cell.phases[solution].moles[0] = mass - cell.phases[solution].moles[2];
        cell.phases[solution].internal_energy = mass * energy_reference;
        cell.phases[vapor].internal_energy = energy;
        cell.eqmom_shape[vapor] = eqmom_pack_moments(*v.family, seeded_count, cell.phases[vapor].moles, raw);
    }
    const auto epoch = v.mesh->geometry_epoch();
    EXPECT_THROW(v.initialize(), std::exception);
    EXPECT_EQ(v.mesh->geometry_epoch(), epoch);
    v.options.eqmom_model.capillary_branch.internal_pressure_interval = CaloricPressureInterval{ambient, 12.};
    v.initialize();
    Coupler qualified(v.flow, v.reacting(intact_surface(v)));
    EXPECT_GT(qualified.preview(dt).diagnostics().flow.eqmom_escape.at(vapor)->mass_kg, 0.);
}

TEST_F(LowMachVentedSurfaceEscape, SignedDissolvedSourceSurvivesCheckpointAndRejectsResealedGrossChanges)
{
    namespace wire = coupled_restart_io;
    constexpr double initial = .0625;
    for (double extent : {.015625, -.015625})
    {
        SCOPED_TRACE(extent);
        Vessel v({0., 1.}, {0., 1.}, false, {.reacting_vapor = true});
        for (auto& cell : v.initial.cells)
        {
            cell.phases[solution].moles[0] -= initial;
            cell.phases[solution].moles[2] = initial;
        }
        v.initialize();
        auto controls = reacting_vapor_controls(v, v.surface(false));
        controls.source_identity = "signed dissolved vapor extent";
        controls.source = [extent](const CoupledReactionContext&, double)
        {
            ReactionSourceInput input;
            input.integratedExtents = {{1, extent}};
            return input;
        };
        Coupler controller(v.flow, controls);
        (void) controller.advance(dt);
        const auto saved = controller.checkpoint();
        const auto image = controller.serialize_coupled_restart();
        const auto check = [&](int steps)
        {
            const auto& d = controller.diagnostics().vented_surface->surface;
            const double net = steps * extent;
            // All amounts in this closed, single-cell balance are exact dyadic fractions.
            EXPECT_EQ(d.dissolved_gas_moles.at(vapor_name), initial + net);
            EXPECT_EQ(d.net_source_gas_moles.value().at(vapor_name), net);
            EXPECT_EQ((net > 0 ? d.generated_gas_moles : d.consumed_gas_moles).at(vapor_name), std::abs(net));
            EXPECT_TRUE((net > 0 ? d.consumed_gas_moles : d.generated_gas_moles).empty());
        };
        check(1);
        (void) controller.advance(dt);
        check(2);
        controller.restore(saved);
        check(1);
        const auto retained = controller.preview(dt);
        const auto before = controller.serialize_coupled_restart();
        const auto frame = coupled_restart_test::decode_envelope(image);
        // Last species, then the empty family table. Refresh both checksums so
        // the receiver must reconcile each compensated total with its report.
        const auto tail = frame.vented.last(7 * wire::word_size);
        for (size_t word : {0u, 2u, 4u})
        {
            std::vector<std::byte> damaged(frame.body.begin(), frame.body.end());
            damaged.at((tail.data() - frame.body.data()) + word * wire::word_size) ^= std::byte{1};
            Testing::QbmmRestart::append_restart_checksums(*v.mesh->owned_cell_map()->getComm(), damaged);
            EXPECT_THROW(controller.restore_coupled_restart(damaged), std::exception);
            EXPECT_EQ(controller.serialize_coupled_restart(), before);
        }
        // Change both reports and both accumulators consistently. Only
        // physical closure against the unchanged dissolved stock can catch it.
        if (extent > 0.)
        {
            wire::Writer report, replacement;
            report.text(vapor_name);
            report.number(extent);
            replacement.number(2 * extent);
            std::vector<std::byte> damaged(frame.body.begin(), frame.body.end());
            auto remaining = frame.vented;
            for (int i = 0; i < 2; ++i)
            {
                const auto entry = std::ranges::search(remaining, report.bytes);
                ASSERT_FALSE(entry.empty());
                const auto end = std::to_address(entry.end());
                std::ranges::copy(replacement.bytes, damaged.begin() + (end - frame.body.data()) - wire::word_size);
                remaining = remaining.subspan(end - remaining.data());
            }
            for (size_t word : {0u, 2u})
                std::ranges::copy(
                    replacement.bytes, damaged.begin() + (tail.data() - frame.body.data()) + word * wire::word_size);
            Testing::QbmmRestart::append_restart_checksums(*v.mesh->owned_cell_map()->getComm(), damaged);
            EXPECT_THROW(controller.restore_coupled_restart(damaged), std::exception);
            EXPECT_EQ(controller.serialize_coupled_restart(), before);
        }
        controller.commit(retained);
        check(2);
        controller.restore_coupled_restart(image);
        check(1);
        (void) controller.advance(dt);
        check(2);
    }
}

TEST_F(LowMachVentedSurfaceEscape, RestartBindsEffectiveLinearPoliciesByEquation)
{
    using coupled_restart_test::canonical_v14_body;
    const Configuration settings{.expansion = 1. / 64., .compressibility = 1. / 128., .reacting_vapor = true};
    const auto checkpoint = [&](bool momentum, bool carrier, bool explicit_defaults, std::span<const std::byte> other)
    {
        Vessel v({0., 1.}, {0., 1., 2.}, true, settings);
        auto advection = v.options.linear;
        advection.backend = LinearSolverBackend::BiCGStab;
        if (momentum || explicit_defaults)
            v.options.momentum_linear = momentum ? advection : v.options.linear;
        if (carrier || explicit_defaults)
            v.options.carrier_transport_linear = carrier ? advection : v.options.linear;
        if (explicit_defaults && Tpetra::getDefaultComm()->getRank() == 0)
            v.options.momentum_linear->absolute_tolerance = -0.;
        v.initialize();
        Coupler controller(v.flow, v.reacting(v.surface(false), .125));
        (void) controller.advance(dt);
        const auto saved = controller.serialize_coupled_restart();
        if (!other.empty())
        {
            const auto epoch = v.mesh->geometry_epoch();
            const auto retained = controller.preview(dt);
            EXPECT_THROW(controller.restore_coupled_restart(other), std::exception);
            EXPECT_EQ(v.mesh->geometry_epoch(), epoch);
            EXPECT_EQ(controller.serialize_coupled_restart(), saved);
            controller.commit(retained);
        }
        controller.restore_coupled_restart(saved);
        EXPECT_EQ(v.flow->state().time, dt);
        return saved;
    };
    const auto base = checkpoint(false, false, false, {});
    const auto redundant = checkpoint(false, false, true, {});
    EXPECT_EQ(canonical_v14_body(base), canonical_v14_body(redundant));
    const auto momentum = checkpoint(true, false, false, base);
    const auto carrier = checkpoint(false, true, false, momentum);
    (void) checkpoint(false, false, false, carrier);
}

TEST_F(LowMachVentedSurfaceEscape, SignedHeatingChangesHeightAtFixedAmbientPressure)
{
    for (const bool dense : {false, true})
        for (const double sign : {-1., 1.})
        {
            SCOPED_TRACE(testing::Message() << "dense=" << dense << " sign=" << sign);
            const Configuration settings{.density = dense ? 1024. : 8.,
                .expansion = 1. / 64.,
                .compressibility = 1. / 128.,
                .ordinary_gas_moles = dense ? 0x1p-10 : 0.};
            Vessel v({0., 1.}, {0., 1., 2.}, true, settings);
            v.initialize();
            const double temperature_change = sign * (dense ? 0x1p-17 : .125);
            const double n_gas = settings.ordinary_gas_moles;
            const double v_gas = n_gas * initial_temperature / ambient;
            const double n_liquid = settings.density * (1. - v_gas);
            // At fixed p, the total enthalpy slope is the sum of the liquid and ideal-gas Cp.
            const double heat = (n_liquid * cp_liquid + n_gas * (cv + 1.)) * temperature_change;
            const double predicted_change =
                (1. - v_gas) * settings.expansion * temperature_change + n_gas * temperature_change / ambient;
            const double duration = dense ? 0x1p-15 : dt;
            const auto before = inventory(v, v.flow->state());
            const auto old_geometry = cell_volumes(*v.mesh);
            const auto old_flux = accepted_flux(*v.flow);
            Coupler coupler(v.flow, v.reacting(v.surface(false), heat));
            const auto trial = coupler.preview(duration);
            check_surface(v, trial);
            const auto& surface = *trial.diagnostics().vented_surface;
            EXPECT_GT((surface.geometry_elevation - v.height) * sign, 0.);
            near(surface.geometry_elevation, v.height + predicted_change, v.height, 5e-10);
            EXPECT_GT(surface.height_iterations, 1);
            EXPECT_TRUE(surface.height_timings.empty());
            EXPECT_EQ(receiver_amount(surface.surface), 0.);
            for (const auto& cell : trial.state().cells)
            {
                near(cell.phases[solution].temperature, initial_temperature + temperature_change, initial_temperature);
                near(cell.phases[solution].absolute_pressure, ambient, ambient);
            }
            near(trial.diagnostics().flow.pressure_work, -ambient * predicted_change * v.area, ambient * v.area);
            check_open_budget(before, inventory(v, trial.state()), trial.diagnostics());
            EXPECT_EQ(cell_volumes(*v.mesh), old_geometry);
            EXPECT_EQ(accepted_flux(*v.flow), old_flux);
            EXPECT_EQ(v.flow->state().time, 0.);
            coupler.commit(trial);
            EXPECT_EQ(v.flow->state().time, duration);
            EXPECT_EQ(coupler.diagnostics().vented_surface->geometry_elevation, surface.geometry_elevation);
        }
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardSignedHeatingUsesFreshStockAtEveryHeight)
{
    const Configuration settings{.expansion = 1. / 64., .compressibility = 1. / 128.};
    for (const double temperature_change : {-.125, .125})
    {
        SCOPED_TRACE(temperature_change);
        Vessel v({0., 1.}, {0., 1.}, false, settings);
        v.initialize();
        const auto accepted = v.flow->state();
        const auto before = inventory(v, accepted);
        const auto old_volumes = cell_volumes(*v.mesh);
        const auto old_flux = accepted_flux(*v.flow);
        const auto old_epoch = v.mesh->geometry_epoch();
        EXPECT_EQ(total(*v.mesh, int(accepted.cells.empty())), ranks() - 1);
        auto surface = v.surface(false);
        surface.height_coupling = HeightCoupling::CoupledPicard;
        surface.collect_height_timings = true;

        const double heat = settings.density * cp_liquid * temperature_change;
        auto options = v.reacting(surface, heat);
        std::vector<double> source_volumes;
        options.source = [&](const CoupledReactionContext& context, double)
        {
            source_volumes.push_back(context.reaction.environment.bulkVolume);
            const auto& stock = context.transported.phases[solution];
            const auto& old = accepted.cells[context.owned_cell].phases[solution];
            EXPECT_EQ(stock.moles, old.moles);
            EXPECT_EQ(stock.internal_energy, old.internal_energy);
            ReactionSourceInput source;
            source.heat.integratedEnergy = heat;
            return source;
        };
        const int corrector_limit = std::min(v.options.maximum_correctors, options.maximum_correctors);
        Coupler controller(v.flow, std::move(options));
        const auto trial = controller.preview(dt);
        check_surface(v, trial);
        check_coupled_height_work(trial, corrector_limit);
        const auto& diagnostics = trial.diagnostics();
        const auto& result = *diagnostics.vented_surface;
        const auto& heights = result.height_timings;
        ASSERT_GE(heights.size(), 2u);
        EXPECT_EQ(heights.front().elevation, v.height);
        EXPECT_EQ(heights.front().correctors, 1);
        EXPECT_GT((heights[1].elevation - v.height) * temperature_change, 0.);
        EXPECT_TRUE(heights[1].warm_started);
        if (accepted.cells.empty())
            EXPECT_TRUE(source_volumes.empty());
        else
        {
            std::size_t visit = 0;
            for (const auto& height : heights)
                for (int evaluation = 0; evaluation < height.source_evaluations; ++evaluation)
                {
                    if (visit < source_volumes.size())
                        near(source_volumes[visit], height.elevation * v.area, v.height * v.area, 2e-12);
                    ++visit;
                }
            EXPECT_EQ(visit, source_volumes.size());
        }

        // At uniform ambient pressure, Q = m*cp*dT and the liquid specific volume is linear in T.
        const double displacement = v.height * settings.expansion * temperature_change;
        near(result.geometry_elevation, v.height + displacement, v.height, 5e-10);
        near(diagnostics.external_heat, heat, heat, 2e-12);
        near(diagnostics.flow.pressure_work, -ambient * v.area * displacement, ambient * v.area);
        EXPECT_LE(diagnostics.flow.maximum_occupancy_error, v.options.volume_relative_tolerance);
        EXPECT_LE(diagnostics.flow.maximum_continuity_residual,
            v.options.continuity_tolerance * std::max(1., diagnostics.flow.vented_surface->physical_continuity_scale));
        for (const auto& cell : trial.state().cells)
        {
            near(cell.phases[solution].temperature, initial_temperature + temperature_change, initial_temperature);
            near(cell.phases[solution].absolute_pressure, ambient, ambient);
        }
        const auto& transport = trial.transport_snapshot();
        EXPECT_EQ(transport.old_control_volumes, old_volumes);
        double local_cap_sweep = 0.;
        for (const auto f : v.flow->volume_flux().owned_face_ids())
            if (is_cap(*v.mesh, f))
                local_cap_sweep +=
                    dt * trial.owned_phase_transport()[v.flow->volume_flux().owned_row(f)].mesh_volume_flux;
        near(total(*v.mesh, local_cap_sweep), v.area * displacement, v.area * v.height, 5e-10);
        check_open_budget(before, inventory(v, trial.state()), diagnostics);
        check_same(v.flow->state(), accepted, true);
        EXPECT_EQ(cell_volumes(*v.mesh), old_volumes);
        EXPECT_EQ(accepted_flux(*v.flow), old_flux);
        EXPECT_EQ(v.mesh->geometry_epoch(), old_epoch);
        controller.commit(trial);
        EXPECT_EQ(cell_volumes(*v.mesh), transport.new_control_volumes);
        EXPECT_EQ(v.flow->state().time, dt);
        EXPECT_EQ(controller.diagnostics().correctors, diagnostics.correctors);
    }
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardRelativeLevelUsesTheLargerDepth)
{
    // A deliberate tolerance boundary: at fixed ambient pressure 4 J gives a depth
    // increment of 1/512 m. Only the model depth is large enough for the relative gate.
    constexpr double displacement = 1. / 512., relative = .00195;
    static_assert(displacement > relative && displacement < relative * (1. + displacement));
    Vessel v({0., 1.}, {0., 1.}, false, {.expansion = 1. / 64., .compressibility = 1. / 128.});
    v.options.volume_relative_tolerance = .003;
    v.options.continuity_tolerance = .02;
    v.initialize();
    auto surface = v.surface(false);
    surface.height_coupling = HeightCoupling::CoupledPicard;
    surface.maximum_height_iterations = 1;
    surface.coupling.volume_relative_tolerance = .003;
    surface.level_absolute_tolerance = 0.;
    surface.level_relative_tolerance = relative;
    Coupler controller(v.flow, v.reacting(surface, 4.));
    const auto trial = controller.preview(dt);
    const auto& final = trial.diagnostics().vented_surface.value();
    EXPECT_EQ(final.height_iterations, 1);
    near(final.surface.pool_level, 1. + displacement, v.height, 1e-12);
    EXPECT_EQ(final.geometry_elevation, v.height);
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardMovesForContinuityWithinTheLevelAndVolumeLimits)
{
    // The heated unit column expands less than either geometric tolerance,
    // yet its uncorrected volume rate exceeds the physical continuity limit.
    constexpr double expansion = 1. / 64., displacement = 0x1p-34;
    Vessel v({0., 1.}, {0., 1.}, false, {.expansion = expansion, .compressibility = 1. / 128.});
    v.initialize();
    auto surface = v.surface(false);
    ASSERT_LT(displacement, surface.level_absolute_tolerance);
    ASSERT_LT(displacement, surface.coupling.volume_absolute_tolerance + surface.coupling.volume_relative_tolerance);
    ASSERT_LT(displacement, v.options.volume_relative_tolerance);
    ASSERT_GT(displacement / dt, v.options.continuity_tolerance);
    surface.height_coupling = HeightCoupling::CoupledPicard;
    surface.collect_height_timings = true;
    auto controls = v.reacting(surface, v.config.density * cp_liquid * displacement / expansion);
    controls.maximum_correctors = 3;
    Coupler controller(v.flow, std::move(controls));
    const auto trial = controller.preview(dt);
    const auto& diagnostics = trial.diagnostics();
    const auto& work = diagnostics.vented_surface->height_timings;
    ASSERT_EQ(work.size(), 2u);
    EXPECT_EQ(work.front().source_evaluations, 1);
    EXPECT_EQ(work.back().source_evaluations, 2);
    EXPECT_NEAR(work.back().elevation, 1. + displacement, 8. * std::numeric_limits<double>::epsilon());
    EXPECT_LE(diagnostics.flow.maximum_continuity_residual, v.options.continuity_tolerance);
    check_surface(v, trial);
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardEnforcesHeightAndSharedCorrectorBudgets)
{
    struct Limits
    {
        int height, flow, reacting, expected_evaluations;
    };
    for (const auto [height_limit, flow_limit, reacting_limit, expected_evaluations] :
        {Limits{1, 20, 20, 1}, Limits{20, 2, 20, 2}, Limits{20, 20, 2, 2}, Limits{2, 3, 3, 3}})
    {
        SCOPED_TRACE(testing::Message() << "height=" << height_limit << " flow=" << flow_limit
                                        << " reacting=" << reacting_limit);
        Vessel v({0., 1.}, {0., 1.}, false, {.expansion = 1. / 64., .compressibility = 1. / 128.});
        v.options.maximum_correctors = flow_limit;
        v.initialize();
        const auto accepted = v.flow->state();
        const auto old_volumes = cell_volumes(*v.mesh);
        const auto old_flux = accepted_flux(*v.flow);
        const auto old_epoch = v.mesh->geometry_epoch();
        auto surface = v.surface(false);
        surface.height_coupling = HeightCoupling::CoupledPicard;
        surface.maximum_height_iterations = height_limit;
        int validations = 0;
        surface.validate_preview = [&](const auto&) { ++validations; };
        auto options = v.reacting(surface, 4.);
        options.maximum_correctors = reacting_limit;
        std::vector<double> source_volumes;
        options.source = [&](const CoupledReactionContext& context, double)
        {
            source_volumes.push_back(context.reaction.environment.bulkVolume);
            ReactionSourceInput source;
            source.heat.integratedEnergy = 4.;
            return source;
        };
        Coupler controller(v.flow, std::move(options));
        const auto old_surface = *controller.diagnostics().vented_surface;
        if (expected_evaluations == 3)
        {
            const auto trial = controller.preview(dt);
            EXPECT_EQ(trial.diagnostics().correctors, 3);
            EXPECT_EQ(trial.diagnostics().vented_surface->height_iterations, 2);
            EXPECT_TRUE(trial.diagnostics().vented_surface->height_timings.empty());
            EXPECT_EQ(total(*v.mesh, static_cast<int>(source_volumes.size())), 3);
            EXPECT_EQ(validations, 1);
            continue;
        }
        EXPECT_THROW((void) controller.preview(dt), std::exception);
        EXPECT_EQ(total(*v.mesh, static_cast<int>(source_volumes.size())), expected_evaluations);
        EXPECT_EQ(total(*v.mesh, validations), 0);
        if (!source_volumes.empty())
        {
            EXPECT_EQ(source_volumes.front(), v.area * v.height);
            if (expected_evaluations > 1)
                EXPECT_GT(source_volumes.back(), source_volumes.front());
        }
        check_same(v.flow->state(), accepted, true);
        check_same_surface(*controller.diagnostics().vented_surface, old_surface);
        EXPECT_EQ(cell_volumes(*v.mesh), old_volumes);
        EXPECT_EQ(accepted_flux(*v.flow), old_flux);
        EXPECT_EQ(v.mesh->geometry_epoch(), old_epoch);
    }
}

constexpr double column_pressure = 101325., column_temperature = 298., column_density = 1500.;
constexpr double column_height = .6, column_heat_capacity = 2250., column_expansion = 4e-4;
constexpr ThermodynamicBounds column_bounds{149., 1531., .5 * column_pressure, 1.5 * column_pressure};
constexpr std::array column_steps{.005, .005, .005, .005, .001, .001, .0001, .0001, .0001};
constexpr std::size_t column_first_cut = 4, column_deceleration = 7, column_heat_jump = 8;

double column_heat_density(double start_time)
{
    // The breakpoints lie between the prescribed fine-step starts, so the source
    // selects the same rates from the restored clock and the uninterrupted clock.
    // A stationary trial at the first cut asks the rising column to lose nearly
    // .32 m/s in 1 ms. The physical load changes at 100 us are much smaller.
    const double expansion_speed = start_time < .02205 ? .32 : start_time < .02215 ? .280 : .360;
    return column_density * column_heat_capacity * expansion_speed / (column_expansion * column_height);
}

struct CompressibleColumn
{
    Vessel vessel{{0., .15, .30, .45, column_height}, {0., 1.}, false};
    std::unique_ptr<Coupler> controller;
    const HeightCoupling height_coupling;
    bool saw_pressure_retry = false;

    explicit CompressibleColumn(bool warm, int budget = 20, HeightCoupling coupling = HeightCoupling::Nested)
        : height_coupling(coupling)
    {
        constexpr double compressibility = 2e-10;
        vessel.liquid = make_linear_compressible_mixture_liquid(vessel.catalog, column_bounds,
            [](std::span<const double>)
            {
                return LinearCompressibleMixtureLiquid{column_temperature, column_pressure, column_density,
                    column_heat_capacity, column_expansion, compressibility, 0., 0., 0.};
            });
        vessel.gas =
            make_ideal_gas_mixture(vessel.catalog, std::vector<IdealGasCaloricSpecies>(3, {cv, column_temperature, 0.}),
                column_bounds, EnergyConvention::IncludesFormationEnergy);
        vessel.options.minimum_pressure = column_bounds.minimum_pressure;
        vessel.options.maximum_pressure = column_bounds.maximum_pressure;
        vessel.options.qbmm_eos_law_identities = {
            ThermalLawIdentity{"compressible timestep column liquid", 1, vessel.catalog->fingerprint()}, std::nullopt};
        vessel.initial.thermodynamic_pressure = column_pressure;
        const auto volumes = cell_volumes(*vessel.mesh);
        for (std::size_t c = 0; c < volumes.size(); ++c)
            vessel.initial.cells[c].phases = {
                {vessel.liquid, {column_density * volumes[c], 0., 0.}, column_pressure, 0., column_temperature},
                {vessel.gas, {0., 0., 0.}, column_pressure, 0., 0.}};
        vessel.initialize();

        auto surface = vessel.surface(false);
        surface.maximum_height_iterations = budget;
        surface.ambient_pressure = column_pressure;
        surface.coupling.minimum_absolute_pressure = column_bounds.minimum_pressure;
        surface.coupling.maximum_absolute_pressure = column_bounds.maximum_pressure;
        surface.collect_height_timings = true;
        surface.height_coupling = height_coupling;
        surface.warm_start_height_iterations = warm;
        auto options = vessel.reacting(std::move(surface));
        options.source_identity = "compressible timestep column heat per reference volume";
        options.source = [volumes](const CoupledReactionContext& context, double duration)
        {
            ReactionSourceInput source;
            source.heat.integratedEnergy =
                column_heat_density(context.reaction.environment.time) * duration * volumes[context.owned_cell];
            return source;
        };
        controller = std::make_unique<Coupler>(vessel.flow, std::move(options));
    }

    void advance(std::size_t begin, std::size_t end)
    {
        for (std::size_t step = begin; step < end; ++step)
        {
            SCOPED_TRACE(testing::Message() << "column step=" << step << " dt=" << column_steps[step]);
            const auto& state = vessel.flow->state();
            const auto before = inventory(vessel, state);
            const double duration = column_steps[step];
            const double deposited_heat = column_heat_density(state.time) * duration * column_height * vessel.area;
            const double old_elevation = controller->diagnostics().vented_surface->geometry_elevation;
            const auto& flux = vessel.flow->volume_flux();
            double local_cap_flux = 0.;
            for (const auto f : flux.owned_face_ids())
                if (is_cap(*vessel.mesh, f))
                    local_cap_flux += flux.owned_value(f);
            const double previous_speed = total(*vessel.mesh, local_cap_flux) / vessel.area;
            std::optional<Coupler::Trial> trial;
            ASSERT_NO_THROW(trial.emplace(controller->preview(duration)));
            check_surface(vessel, *trial, column_pressure);
            const auto& diagnostics = trial->diagnostics();
            const auto& surface = *diagnostics.vented_surface;
            const auto cap_speed = (surface.geometry_elevation - old_elevation) / duration;
            EXPECT_GT(cap_speed, 0.);
            if (step == column_deceleration || step == column_heat_jump)
                EXPECT_GT((cap_speed - previous_speed) * (step == column_heat_jump ? 1. : -1.), 0.);
            EXPECT_EQ(surface.height_timings.size(), static_cast<std::size_t>(surface.height_iterations));
            ASSERT_FALSE(surface.height_timings.empty());
            near(surface.height_timings.front().elevation, old_elevation + duration * previous_speed, column_height,
                2e-14);
            EXPECT_FALSE(surface.height_timings.front().warm_started);
            if (height_coupling == HeightCoupling::CoupledPicard)
            {
                check_coupled_height_work(*trial, ReactingMixtureOptions{}.maximum_correctors);
                const auto& heights = surface.height_timings;
                for (std::size_t i = 1; i + 1 < heights.size(); ++i)
                    if (!heights[i + 1].warm_started &&
                        heights[i + 1].elevation == std::midpoint(heights[i - 1].elevation, heights[i].elevation))
                    {
                        EXPECT_EQ(heights[i].correctors, 1);
                        saw_pressure_retry = true;
                    }
            }
            else
            {
                if (step == column_deceleration || step == column_heat_jump)
                {
                    // The direct volume update overshoots the pressure domain on the
                    // first projection. A retry must bisect toward the feasible height.
                    const auto& heights = surface.height_timings;
                    ASSERT_GE(heights.size(), 3u);
                    EXPECT_EQ(heights[1].correctors, 1);
                    EXPECT_EQ(heights[2].elevation, std::midpoint(heights[0].elevation, heights[1].elevation));
                    EXPECT_FALSE(heights[2].warm_started);
                }
                EXPECT_LE(surface.height_iterations, 6);
            }
            near(diagnostics.external_heat, deposited_heat, deposited_heat, 2e-12);
            EXPECT_EQ(receiver_amount(surface.surface), 0.);
            for (const auto& cell : trial->state().cells)
            {
                const auto& liquid = cell.phases[solution];
                EXPECT_GT(liquid.temperature, column_bounds.minimum_temperature);
                EXPECT_LT(liquid.temperature, column_bounds.maximum_temperature);
                EXPECT_GT(liquid.absolute_pressure, column_bounds.minimum_pressure);
                EXPECT_LT(liquid.absolute_pressure, column_bounds.maximum_pressure);
            }
            check_open_budget(before, inventory(vessel, trial->state()), diagnostics);
            controller->commit(*trial);
        }
    }
};

TEST_F(LowMachVentedSurfaceEscape, CompressibleColumnSurvivesTimestepCuts)
{
    for (bool warm : {false, true})
    {
        SCOPED_TRACE(testing::Message() << "warm=" << warm);
        CompressibleColumn column(warm);
        column.advance(0, column_steps.size());
    }
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardCompressibleColumnBacktracksAfterPressureRejection)
{
    CompressibleColumn column(false, 20, HeightCoupling::CoupledPicard);
    ASSERT_NO_FATAL_FAILURE(column.advance(0, column_steps.size()));
    EXPECT_TRUE(column.saw_pressure_retry);
}

TEST_F(LowMachVentedSurfaceEscape, CompressibleColumnCannotPublishAnInfeasibleHeight)
{
    // Starting from rest at this heating rate would require an excessive
    // acceleration in 100 microseconds. The second attempt exhausts the budget.
    for (bool warm : {false, true})
    {
        CompressibleColumn column(warm, 2);
        const auto before = column.controller->serialize_coupled_restart();
        const auto epoch = column.vessel.mesh->geometry_epoch();
        EXPECT_THROW((void) column.controller->preview(.0001), std::domain_error);
        EXPECT_EQ(column.vessel.mesh->geometry_epoch(), epoch);
        EXPECT_EQ(column.controller->serialize_coupled_restart(), before);
    }
}

TEST_F(LowMachVentedSurfaceEscape, CompressibleColumnV14ContinuesAcrossTimestepCut)
{
    namespace restart = Testing::QbmmRestart;
    using coupled_restart_test::canonical_v14_body;
    const auto* input = std::getenv("SIMPLEFLUID_COLUMN_V14_READ");
    const auto* output = std::getenv("SIMPLEFLUID_COLUMN_V14_WRITE");
    if (const auto* expected = std::getenv("SIMPLEFLUID_COLUMN_V14_RANKS"))
        ASSERT_EQ(ranks(), std::stoi(expected));
    for (bool warm : {false, true})
    {
        SCOPED_TRACE(testing::Message() << "warm=" << warm);
        CompressibleColumn column(warm);
        const auto& comm = *column.vessel.mesh->owned_cell_map()->getComm();
        const char* first_stage = warm ? ".warm.first" : ".cold.first";
        const char* last_stage = warm ? ".warm.last" : ".cold.last";
        const auto continue_image = [&](CompressibleColumn& fresh, const auto& first, const auto& last)
        {
            fresh.controller->restore_coupled_restart(first);
            ASSERT_NO_FATAL_FAILURE(fresh.advance(column_first_cut, column_steps.size()));
            EXPECT_EQ(canonical_v14_body(fresh.controller->serialize_coupled_restart()), canonical_v14_body(last));
        };
        if (input)
        {
            const auto first = restart::read_restart(comm, input, first_stage);
            const auto last = restart::read_restart(comm, input, last_stage);
            ASSERT_NO_FATAL_FAILURE(continue_image(column, first, last));
            continue;
        }
        ASSERT_NO_FATAL_FAILURE(column.advance(0, column_first_cut));
        const auto first = column.controller->serialize_coupled_restart();
        ASSERT_NO_FATAL_FAILURE(column.advance(column_first_cut, column_steps.size()));
        const auto last = column.controller->serialize_coupled_restart();
        if (output)
        {
            restart::write_restart(comm, output, first_stage, first);
            restart::write_restart(comm, output, last_stage, last);
        }
        else
        {
            CompressibleColumn fresh(warm);
            ASSERT_NO_FATAL_FAILURE(continue_image(fresh, first, last));
        }
    }
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardV14BindsPolicyAndContinuesAcrossTimestepCut)
{
    namespace restart = Testing::QbmmRestart;
    using coupled_restart_test::canonical_v14_body;
    const auto* input = std::getenv("SIMPLEFLUID_COUPLED_HEIGHT_V14_READ");
    const auto* output = std::getenv("SIMPLEFLUID_COUPLED_HEIGHT_V14_WRITE");
    if (const auto* expected = std::getenv("SIMPLEFLUID_COUPLED_HEIGHT_V14_RANKS"))
        ASSERT_EQ(ranks(), std::stoi(expected));

    constexpr Configuration settings{.expansion = 1. / 64., .compressibility = 1. / 128.};
    constexpr double first_rate = 32., next_rate = -16.;
    constexpr double cut = dt / 4.;
    const auto initialize = [](Vessel& v)
    {
        v.options.qbmm_eos_law_identities = {
            ThermalLawIdentity{"vented column liquid", 1, v.catalog->fingerprint()}, std::nullopt};
        v.initialize();
    };
    const auto configure = [=](const Vessel& v, HeightCoupling coupling)
    {
        auto surface = v.surface(false);
        surface.height_coupling = coupling;
        surface.collect_height_timings = true;
        auto options = v.reacting(std::move(surface));
        options.source_identity = "vented column time-dependent heat";
        options.source = [=](const CoupledReactionContext& context, double duration)
        {
            ReactionSourceInput source;
            source.heat.integratedEnergy =
                (context.reaction.environment.time == 0. ? first_rate : next_rate) * duration;
            return source;
        };
        return options;
    };
    const auto continue_after_cut = [=](Vessel& v, Coupler& controller)
    {
        const double old_elevation = controller.diagnostics().vented_surface->geometry_elevation;
        const double displacement = old_elevation - v.height;
        EXPECT_GT(displacement, 0.);
        const auto trial = controller.preview(cut);
        check_surface(v, trial);
        check_coupled_height_work(trial, ReactingMixtureOptions{}.maximum_correctors);
        const auto& surface = *trial.diagnostics().vented_surface;
        ASSERT_FALSE(surface.height_timings.empty());
        near(surface.height_timings.front().elevation, old_elevation + displacement * cut / dt, v.height, 2e-14);
        EXPECT_LT(surface.geometry_elevation, old_elevation);
        const double heat = first_rate * dt + next_rate * cut;
        const double expected = v.height * (1. + settings.expansion * heat / (settings.density * cp_liquid));
        near(surface.geometry_elevation, expected, v.height, 5e-10);
        controller.commit(trial);
        EXPECT_EQ(v.flow->state().time, dt + cut);
    };

    Vessel v({0., 1.}, {0., 1.}, false, settings);
    initialize(v);
    const auto& comm = *v.mesh->owned_cell_map()->getComm();
    if (comm.getSize() > 1)
    {
        const auto mode = comm.getRank() == comm.getSize() - 1 ? HeightCoupling::CoupledPicard : HeightCoupling::Nested;
        EXPECT_THROW((void) Coupler(v.flow, configure(v, mode)), std::invalid_argument);
    }
    EXPECT_THROW((void) Coupler(v.flow, configure(v, static_cast<HeightCoupling>(-1))), std::invalid_argument);
    Coupler controller(v.flow, configure(v, HeightCoupling::CoupledPicard));
    if (input)
    {
        controller.restore_coupled_restart(restart::read_restart(comm, input, ".first"));
        ASSERT_NO_FATAL_FAILURE(continue_after_cut(v, controller));
        EXPECT_EQ(canonical_v14_body(controller.serialize_coupled_restart()),
            canonical_v14_body(restart::read_restart(comm, input, ".last")));
        return;
    }

    {
        Vessel baseline({0., 1.}, {0., 1.}, false, settings);
        initialize(baseline);
        const auto default_mode = baseline.surface(false).height_coupling;
        EXPECT_EQ(default_mode, HeightCoupling::Nested);
        Coupler nested(baseline.flow, configure(baseline, default_mode));
        const auto nested_image = nested.serialize_coupled_restart();
        const auto coupled_image = controller.serialize_coupled_restart();
        EXPECT_NE(canonical_v14_body(coupled_image), canonical_v14_body(nested_image));
        EXPECT_THROW(controller.restore_coupled_restart(nested_image), std::exception);
        EXPECT_THROW(nested.restore_coupled_restart(coupled_image), std::exception);
        EXPECT_EQ(controller.serialize_coupled_restart(), coupled_image);
        EXPECT_EQ(nested.serialize_coupled_restart(), nested_image);
    }
    controller.commit(controller.preview(dt));
    const auto first = controller.serialize_coupled_restart();
    ASSERT_NO_FATAL_FAILURE(continue_after_cut(v, controller));
    const auto last = controller.serialize_coupled_restart();
    if (output)
    {
        restart::write_restart(comm, output, ".first", first);
        restart::write_restart(comm, output, ".last", last);
    }
    else
    {
        Vessel fresh({0., 1.}, {0., 1.}, false, settings);
        initialize(fresh);
        Coupler restored(fresh.flow, configure(fresh, HeightCoupling::CoupledPicard));
        restored.restore_coupled_restart(first);
        ASSERT_NO_FATAL_FAILURE(continue_after_cut(fresh, restored));
        EXPECT_EQ(canonical_v14_body(restored.serialize_coupled_restart()), canonical_v14_body(last));
    }
}

TEST_F(LowMachVentedSurfaceEscape, WarmHeightPreviewsRetainFreshInventoryAndRollback)
{
    const Configuration settings{.expansion = 1. / 64., .compressibility = 1. / 128.};
    for (const double temperature_change : {-.125, .125})
    {
        SCOPED_TRACE(temperature_change);
        Vessel v({0., 1.}, {0., 1.}, false, settings), cold({0., 1.}, {0., 1.}, false, settings);
        v.initialize();
        cold.initialize();
        const auto& comm = *v.mesh->owned_cell_map()->getComm();
        const bool empty = v.mesh->num_owned_cells() == 0;
        EXPECT_EQ(total(*v.mesh, int(empty)), comm.getSize() - 1);

        struct SourceVisit
        {
            double volume, first_temperature, last_temperature;
        };
        std::vector<SourceVisit> warmed, fresh;
        bool reject = false;
        bool reject_source = false;
        int source_failures = 0;
        int local_rejections = 0;
        const double heat = settings.density * cp_liquid * temperature_change;
        const auto controls = [&](const Vessel& fixture, bool warm, std::vector<SourceVisit>& visits)
        {
            auto surface = fixture.surface(false);
            surface.collect_height_timings = true;
            surface.warm_start_height_iterations = warm;
            surface.validate_preview = [&, warm](const MixtureVentedSurfaceDiagnostics& candidate)
            {
                if (reject && warm && comm.getRank() == comm.getSize() - 1 && !candidate.height_timings.empty() &&
                    candidate.height_timings.back().warm_started)
                {
                    ++local_rejections;
                    throw std::runtime_error("Reject warmed height candidate on one rank");
                }
            };
            auto options = fixture.reacting(std::move(surface), heat);
            options.source = [&visits, heat, &reject_source, &source_failures](
                                 const CoupledReactionContext& context, double)
            {
                const double volume = context.reaction.environment.bulkVolume;
                const double temperature = context.reaction.environment.temperature;
                if (visits.empty() || volume != visits.back().volume)
                    visits.push_back({volume, temperature, temperature});
                else
                    visits.back().last_temperature = temperature;
                if (reject_source && visits.size() == 2)
                {
                    ++source_failures;
                    throw std::runtime_error("Reject the first source evaluation on the second height");
                }
                ReactionSourceInput output;
                output.heat.integratedEnergy = heat;
                return output;
            };
            return options;
        };

        Coupler tested(v.flow, controls(v, true, warmed));
        Coupler reference(cold.flow, controls(cold, false, fresh));
        const auto old_flow = v.flow->state();
        const auto old_surface = *tested.diagnostics().vented_surface;
        const auto old_volumes = cell_volumes(*v.mesh);
        const auto old_flux = accepted_flux(*v.flow);
        const auto old_epoch = v.mesh->geometry_epoch();
        const auto before = inventory(v, old_flow);
        const auto unchanged = [&]
        {
            check_same(v.flow->state(), old_flow, true);
            check_same_surface(*tested.diagnostics().vented_surface, old_surface);
            EXPECT_EQ(cell_volumes(*v.mesh), old_volumes);
            EXPECT_EQ(accepted_flux(*v.flow), old_flux);
            EXPECT_EQ(v.mesh->geometry_epoch(), old_epoch);
        };

        const auto check_source_visits = [&](const Coupler::Trial& trial, bool warm, const auto& visits)
        {
            const auto& surface = trial.diagnostics().vented_surface.value();
            const auto& timings = surface.height_timings;
            EXPECT_EQ(timings.size(), static_cast<std::size_t>(surface.height_iterations));
            ASSERT_GT(timings.size(), 1U);
            if (empty)
                EXPECT_TRUE(visits.empty());
            else
                ASSERT_EQ(visits.size(), timings.size());
            for (std::size_t i = 0; i < timings.size(); ++i)
            {
                const bool seeded = warm && i != 0;
                EXPECT_EQ(timings[i].warm_started, seeded);
                EXPECT_GE(timings[i].source_evaluations, 2);
                if (empty)
                    continue;
                const auto& source = visits[i];
                near(source.volume, v.area * timings[i].elevation, v.area * v.height, 2e-12);
                if (seeded)
                {
                    near(source.first_temperature, visits[i - 1].last_temperature, initial_temperature);
                    EXPECT_GT((source.first_temperature - initial_temperature) / temperature_change, .5);
                }
                else
                    EXPECT_DOUBLE_EQ(source.first_temperature, old_flow.cells.front().phases[solution].temperature);
            }
        };

        const auto retained = tested.preview(dt);
        const auto fresh_trial = reference.preview(dt);
        check_source_visits(retained, true, warmed);
        check_source_visits(fresh_trial, false, fresh);
        check_surface(v, retained);
        check_surface(cold, fresh_trial);
        const auto& surface = retained.diagnostics().vented_surface.value();
        const auto& snapshot = retained.transport_snapshot();
        const double displacement = settings.expansion * temperature_change;
        near(surface.geometry_elevation, v.height + displacement, v.height, 5e-10);
        near(surface.geometry_elevation, fresh_trial.diagnostics().vented_surface->geometry_elevation, v.height, 5e-10);
        near(retained.diagnostics().flow.pressure_work, -ambient * v.area * displacement, ambient * v.area);
        EXPECT_EQ(receiver_amount(surface.surface), 0.);
        EXPECT_EQ(snapshot.old_control_volumes, old_volumes);
        for (std::size_t c = 0; c < snapshot.cells.size(); ++c)
        {
            const auto& transported = snapshot.cells[c].phases[solution];
            const auto& old = old_flow.cells[c].phases[solution];
            EXPECT_EQ(transported.moles, old.moles);
            EXPECT_DOUBLE_EQ(transported.internal_energy, old.internal_energy);
            const auto& after = retained.state().cells[c].phases[solution];
            const auto& fresh_after = fresh_trial.state().cells[c].phases[solution];
            near(after.temperature, initial_temperature + temperature_change, initial_temperature);
            near(after.temperature, fresh_after.temperature, initial_temperature);
            near(after.internal_energy, fresh_after.internal_energy, settings.density * cp_liquid);
            near(after.absolute_pressure, ambient, ambient);
        }
        double local_swept = 0.;
        for (const auto face : v.flow->volume_flux().owned_face_ids())
        {
            const auto& flux = retained.owned_phase_transport()[v.flow->volume_flux().owned_row(face)];
            EXPECT_DOUBLE_EQ(flux.carrier_volume_flux, flux.mesh_volume_flux);
            EXPECT_TRUE(std::ranges::all_of(flux.relative_phase_volume_flux, [](double q) { return q == 0.; }));
            if (!is_cap(*v.mesh, face))
                EXPECT_DOUBLE_EQ(flux.mesh_volume_flux, 0.);
            local_swept += dt * flux.mesh_volume_flux;
        }
        const double swept_volume = total(*v.mesh, local_swept);
        const double cell_volume_change = total(
            *v.mesh, std::accumulate(snapshot.new_control_volumes.begin(), snapshot.new_control_volumes.end(), 0.) -
                         std::accumulate(old_volumes.begin(), old_volumes.end(), 0.));
        near(swept_volume, cell_volume_change, v.area * v.height, 2e-12);
        EXPECT_GT(swept_volume * temperature_change, 0.);
        check_open_budget(before, inventory(v, retained.state()), retained.diagnostics());
        unchanged();

        warmed.clear();
        const auto repeated = tested.preview(dt);
        check_source_visits(repeated, true, warmed);
        check_same(repeated.state(), retained.state(), false);
        unchanged();

        warmed.clear();
        reject_source = true;
        EXPECT_THROW((void) tested.preview(dt), std::exception);
        reject_source = false;
        EXPECT_EQ(total(*v.mesh, source_failures), 1);
        unchanged();

        warmed.clear();
        reject = true;
        EXPECT_THROW((void) tested.preview(dt), std::exception);
        EXPECT_EQ(total(*v.mesh, local_rejections), 1);
        unchanged();
        tested.commit(retained);
        check_same(v.flow->state(), retained.state(), false);
        check_same_surface(*tested.diagnostics().vented_surface, surface);
        EXPECT_EQ(cell_volumes(*v.mesh), snapshot.new_control_volumes);
    }
}

TEST_F(LowMachVentedSurfaceEscape, WarmHeightPredictsColumnAccelerationAndRejectsOutOfDomainPressure)
{
    // At the first (stationary) height every cell receives the same specific heat input.
    // The compatible flow is at rest. The next trial changes the cap speed by dh/dt.
    struct Load
    {
        double change, duration;
        bool narrow_gas = false;
    };
    for (const auto [change, duration, narrow_gas] :
        {Load{.125, dt}, Load{-.125, dt}, Load{-.125, dt / 4}, Load{.125, dt, true}})
    {
        SCOPED_TRACE(testing::Message() << "dT=" << change << " duration=" << duration << " narrow gas=" << narrow_gas);
        const Configuration config{.expansion = 1. / 64., .compressibility = 1. / 128.};
        Vessel v({0., 1., 2.}, {0., 1.}, false, config);
        auto gas_bounds = bounds;
        if (narrow_gas)
        {
            // The predicted pressure at the lower cell is valid for liquid but would prevent
            // thermal recovery of gas arriving in a previously vacant slot.
            gas_bounds.maximum_pressure = ambient + .5;
            v.gas = make_ideal_gas_mixture(v.catalog,
                std::vector<IdealGasCaloricSpecies>(3, {cv, initial_temperature, energy_reference}), gas_bounds,
                EnergyConvention::IncludesFormationEnergy, 1.);
            for (auto& cell : v.initial.cells)
                cell.phases[vapor].thermodynamics = v.gas;
        }
        v.initialize();
        auto surface = v.surface(false);
        surface.warm_start_height_iterations = true;
        surface.collect_height_timings = true;
        const double heat = config.density * cp_liquid * change;
        auto options = v.reacting(surface, heat);
        struct Sample
        {
            double volume, speed, pressure;
            double last_speed = 0., last_gauge = 0., last_temperature = 0.;
            double first_temperature = 0.;
        };
        std::vector<std::vector<Sample>> visits(v.mesh->num_owned_cells());
        options.source = [&](const CoupledReactionContext& context, double)
        {
            auto& history = visits[context.owned_cell];
            const auto& state = context.thermodynamic_trial;
            const auto volume = context.reaction.environment.bulkVolume;
            if (history.empty() || history.back().volume != volume)
                history.push_back({.volume = volume,
                    .speed = state.velocity.z,
                    .pressure = state.phases[solution].absolute_pressure,
                    .first_temperature = state.phases[solution].temperature});
            history.back().last_speed = state.velocity.z;
            history.back().last_gauge = state.mechanical_pressure;
            history.back().last_temperature = state.phases[solution].temperature;
            ReactionSourceInput input;
            input.heat.integratedEnergy = heat;
            return input;
        };
        Coupler controller(v.flow, std::move(options));
        const auto trial = controller.preview(duration);
        check_surface(v, trial);
        const auto& work = trial.diagnostics().vented_surface->height_timings;
        ASSERT_GT(work.size(), 2U);
        const double dh = work[1].elevation - v.height;
        EXPECT_GT(dh * change, 0.);
        // Integrate rho*a(z) from z/H=1/4 to 3/4. The upper cell pins the cap gauge.
        const double bottom_increment = config.density * v.height * dh / (4. * duration * duration);
        const bool admissible = ambient + bottom_increment >= bounds.minimum_pressure &&
                                ambient + bottom_increment <= gas_bounds.maximum_pressure;
        EXPECT_EQ(admissible, duration == dt && !narrow_gas);
        EXPECT_TRUE(work[1].warm_started);
        const double weight = (work[2].elevation - v.height) / dh;
        ASSERT_GT(weight, 0.);
        ASSERT_LT(weight, 1.);
        for (size_t c = 0; c < visits.size(); ++c)
        {
            ASSERT_GT(visits[c].size(), 2U);
            const double fraction = v.mesh->cell_centroid(static_cast<LO>(c)).z / v.height;
            const auto& sample = visits[c][1];
            near(sample.speed, admissible ? fraction * dh / duration : 0., std::abs(dh / duration));
            near(sample.pressure, ambient + (admissible && fraction < .5 ? bottom_increment : 0.), ambient);
            // The first height was stationary. The third lies between the two converged samples.
            // Source inputs at their last evaluations agree with the endpoints to corrector accuracy.
            const auto& bracketed = visits[c][2];
            near(bracketed.speed, weight * sample.last_speed, std::abs(dh / duration));
            near(bracketed.pressure, ambient + weight * sample.last_gauge, ambient);
            near(bracketed.first_temperature, sample.last_temperature, initial_temperature);
        }
    }
}

TEST_F(LowMachVentedSurfaceEscape, WarmHeightPolicyAgreesAcrossRanksAndBindsRestart)
{
    Vessel v({0., 1.}, {0., 1.}, false), other({0., 1.}, {0., 1.}, false);
    for (auto* fixture : {&v, &other})
    {
        fixture->options.qbmm_eos_law_identities = {
            ThermalLawIdentity{"warm height test liquid", 1, fixture->catalog->fingerprint()}, std::nullopt};
        fixture->initialize();
    }
    const auto& comm = *v.mesh->owned_cell_map()->getComm();
    if (comm.getSize() > 1)
    {
        auto disagree = v.surface(false);
        disagree.warm_start_height_iterations = comm.getRank() == comm.getSize() - 1;
        EXPECT_THROW((void) Coupler(v.flow, v.reacting(std::move(disagree))), std::invalid_argument);
    }
    auto warm_options = v.surface(false);
    warm_options.warm_start_height_iterations = true;
    Coupler warm(v.flow, v.reacting(std::move(warm_options)));
    Coupler cold(other.flow, other.reacting(other.surface(false)));
    const auto warm_image = warm.serialize_coupled_restart();
    const auto cold_image = cold.serialize_coupled_restart();
    EXPECT_THROW(warm.restore_coupled_restart(cold_image), std::exception);
    EXPECT_THROW(cold.restore_coupled_restart(warm_image), std::exception);
    EXPECT_EQ(warm.serialize_coupled_restart(), warm_image);
    EXPECT_EQ(cold.serialize_coupled_restart(), cold_image);
    EXPECT_NO_THROW(cold.restore_coupled_restart(cold_image));
    EXPECT_EQ(coupled_restart_test::canonical_v14_body(cold.serialize_coupled_restart()),
        coupled_restart_test::canonical_v14_body(cold_image));
}

TEST_F(LowMachVentedSurfaceEscape, StratifiedHydrostaticColumnRetainsTheTopDatum)
{
    for (const bool viscous : {false, true})
    {
        SCOPED_TRACE(viscous);
        Vessel v({0., 1., 2.}, {0., 1.}, false, {.stratified = true, .walls = viscous});
        v.initialize();
        const auto before = inventory(v, v.flow->state());
        Coupler coupler(v.flow, v.reacting(v.surface(false)));
        const auto trial = coupler.preview(dt);
        check_surface(v, trial);
        near(trial.diagnostics().vented_surface->geometry_elevation, 2., 2., 2e-11);
        for (std::size_t c = 0; c < trial.state().cells.size(); ++c)
        {
            const auto& cell = trial.state().cells[c];
            // Integrate two constant densities from the top face. The interface contributes one
            // metre of rho=2 to the bottom pressure and each cell center adds its own half metre.
            const bool lower = v.mesh->cell_centroid(static_cast<LO>(c)).z < 1.;
            const double hydrostatic_offset = lower ? .125 * (2. + .5 * 4.) : .125 * .5 * 2.;
            near(cell.phases[solution].absolute_pressure, ambient + hydrostatic_offset, ambient, 2e-11);
            near(cell.velocity, {}, 1., 2e-11);
        }
        near(trial.diagnostics().flow.wall_viscous_impulse, {}, 1., 2e-11);
        check_open_budget(before, inventory(v, trial.state()), trial.diagnostics());
    }
}

struct Integrator
{
    const char* name;
    Scheme scheme;
    bool supplied;
};

class VentedEscapeIntegrator : public LowMachVentedSurfaceEscape, public testing::WithParamInterface<Integrator>
{
};

void check_packet(const EqmomSolverPacket& packet, double fraction, double slip)
{
    const double mass = fraction * seeded_kg;
    ASSERT_EQ(packet.moments.moments.size(), 10u);
    ASSERT_EQ(packet.species_moles.size(), 3u);
    for (std::size_t bin = 0; bin < bubble_counts.size(); ++bin)
        for (std::size_t k = 0; k < 5; ++k)
        {
            SCOPED_TRACE(testing::Message() << "bin " << bin << " order " << k);
            const double expected = bubble_counts[bin] * fraction / (1. + k);
            near(packet.moments.moments[5 * bin + k], expected, expected, 1e-9);
        }
    EXPECT_EQ(packet.species_moles[0], 0.);
    EXPECT_EQ(packet.species_moles[1], 0.);
    near(packet.species_moles[2], mass, mass, 1e-9);
    near(packet.mass_kg, mass, mass, 1e-9);
    near(packet.internal_energy_J, mass * energy_reference, mass * energy_reference, 1e-9);
    near(packet.material_volume_m3, mass * initial_temperature / ambient, mass, 1e-9);
    near(Vector{packet.momentum[0], packet.momentum[1], packet.momentum[2]}, {0., 0., mass * slip}, mass * slip, 1e-9);
    near(Vector{packet.drift_momentum[0], packet.drift_momentum[1], packet.drift_momentum[2]}, {0., 0., mass * slip},
        mass * slip, 1e-9);
}

TEST_P(VentedEscapeIntegrator, FaceAndReceiverUseOnlyOutwardSlipRelativeToTheSweptCap)
{
    const auto integrator = GetParam();
    for (const double slip : {-speed, 0., speed})
    {
        SCOPED_TRACE(testing::Message() << "slip=" << slip);
        Vessel v({0., 1., 2.}, {0., 1., 2.}, true,
            {.expansion = 1. / 64.,
                .compressibility = 1. / 128.,
                .slip = slip,
                .supplied_drift = integrator.supplied,
                .scheme = integrator.scheme});
        v.initialize();
        // Heating drives the cap up against inward slip. Cooling drives it down against outward
        // slip. The material escape rate still uses the velocity relative to this moving cap.
        const double heat = slip < 0. ? .5 : slip > 0. ? -.5 : 0.;
        Coupler coupler(v.flow, v.reacting(v.surface(true), heat));
        const auto before = inventory(v, v.flow->state());
        const auto trial = coupler.preview(dt);
        check_surface(v, trial);
        const auto& surface = *trial.diagnostics().vented_surface;
        if (slip != 0.)
            EXPECT_LT((surface.geometry_elevation - v.height) * slip, 0.);
        ASSERT_TRUE(trial.diagnostics().flow.eqmom_escape.at(vapor));
        const auto& escaped = *trial.diagnostics().flow.eqmom_escape[vapor];
        const double first_fraction = std::max(0., slip) * dt;
        const bool kinetic = integrator.scheme == Scheme::KineticEuler;
        // Initial bubbles occupy only the cap row. Outgoing slip on the lower incidence points into
        // that row, whose upstream cell is in exact vacuum. Cap-center SSPRK2 stage 2 therefore
        // starts with the old stock less stage 1's cap debit and uses the trial bulk volume.
        const double second_fraction = first_fraction * (1. - first_fraction) * v.height / surface.geometry_elevation;
        const double fraction = kinetic ? first_fraction : .5 * (first_fraction + second_fraction);
        for (const auto f : v.flow->volume_flux().owned_face_ids())
            if (is_cap(*v.mesh, f))
            {
                const auto& face = trial.owned_phase_transport()[v.flow->volume_flux().owned_row(f)];
                ASSERT_TRUE(face.eqmom_flux.at(vapor));
                check_packet(face.eqmom_flux[vapor]->forward, fraction, slip);
                check_packet(face.eqmom_flux[vapor]->backward, 0., 0.);
            }
        const double expected_mass = v.area * fraction * seeded_kg;
        const double expected_count = v.area * fraction * seeded_count;
        near(escaped.mass_kg, expected_mass, expected_mass, 1e-9);
        near(escaped.count, expected_count, expected_count, 1e-9);
        near(escaped.boundary_pressure_work_J, ambient * escaped.material_volume_m3, expected_mass, 1e-9);
        near(escaped.exported_enthalpy_J, escaped.internal_energy_J + ambient * escaped.material_volume_m3,
            expected_mass, 1e-9);
        near(receiver_amount(surface.surface), expected_mass, expected_mass, 1e-9);
        EXPECT_EQ(receiver_amount(coupler.diagnostics().vented_surface->surface), 0.);
        if (slip > 0.)
        {
            EXPECT_GT(escaped.count, 0.);
            EXPECT_LT(escaped.internal_energy_J, 0.);
        }
        check_open_budget(before, inventory(v, trial.state()), trial.diagnostics(), &escaped);
        coupler.commit(trial);
        EXPECT_EQ(receiver_amount(coupler.diagnostics().vented_surface->surface), receiver_amount(surface.surface));
        const auto& receiver = *coupler.diagnostics().vented_surface->receiver.at(vapor);
        EXPECT_EQ(receiver.moments.moments, escaped.moments.moments);
        EXPECT_EQ(receiver.species_moles, escaped.species_moles);
        EXPECT_EQ(receiver.physical_momentum, escaped.physical_momentum);
        for (const auto f : v.flow->volume_flux().owned_face_ids())
            if (is_cap(*v.mesh, f))
                EXPECT_EQ(v.flow->volume_flux().owned_value(f),
                    trial.owned_phase_transport()[v.flow->volume_flux().owned_row(f)].mesh_volume_flux);
        EXPECT_THROW(coupler.commit(trial), std::exception);
        EXPECT_EQ(receiver_amount(coupler.diagnostics().vented_surface->surface), receiver_amount(surface.surface));
    }
}

INSTANTIATE_TEST_SUITE_P(Integrators, VentedEscapeIntegrator,
    testing::Values(Integrator{"KineticSamples", Scheme::KineticEuler, false},
        Integrator{"KineticDrift", Scheme::KineticEuler, true},
        Integrator{"RealizabilityOnly", Scheme::RealizableLinearSSPRK2, true},
        Integrator{"TvdMc", Scheme::TvdMc, true}),
    [](const testing::TestParamInfo<Integrator>& info) { return info.param.name; });

TEST_F(LowMachVentedSurfaceEscape, PortableRestartRetainsSubUlpHeadspaceEscapeCredit)
{
    Vessel live({0., 1., 2.}, {0., 1.}, false, {.compressibility = 1. / 128., .scheme = Scheme::KineticEuler});
    Vessel resumed({0., 1., 2.}, {0., 1.}, false, {.compressibility = 1. / 128., .scheme = Scheme::KineticEuler});
    double slip = speed;
    const auto prepare = [&](Vessel& v)
    {
        const auto fingerprint = v.catalog->fingerprint();
        v.options.qbmm_eos_law_identities = {ThermalLawIdentity{"escape test liquid", 1, fingerprint}, std::nullopt};
        v.options.eqmom_slip_laws[vapor] = std::make_shared<const Flow::EqmomNativeSlipLaw>(Flow::EqmomNativeSlipLaw{
            "programmed test slip", 1, fingerprint, [&](const EqmomSlipSample&, const EqmomSolverCell&)
            { return Vector{0., 0., slip}; }, [](std::size_t, const Vector& a) { return a.norm(); }});
        v.initialize();
    };
    prepare(live);
    prepare(resumed);
    Coupler uninterrupted(live.flow, live.reacting(live.surface(true)));
    Coupler restarted(resumed.flow, resumed.reacting(resumed.surface(true)));

    const double baseline = receiver_amount(uninterrupted.advance(dt).vented_surface->surface);
    ASSERT_GT(baseline, 0.);
    const double next = std::nextafter(baseline, std::numeric_limits<double>::infinity());
    const double ulp = next - baseline;
    // Drive two small deliveries in the same binade. Each is below half an ULP, but their sum rounds up.
    slip = speed * (.375 * ulp / baseline);
    const auto first = uninterrupted.advance(dt);
    const auto check_sub_ulp_credit = [&](const Coupler::Diagnostics& diagnostics)
    {
        const double credit = diagnostics.flow.eqmom_escape.at(vapor)->species_moles[2];
        EXPECT_GT(credit, .25 * ulp);
        EXPECT_LT(credit, .5 * ulp);
        return credit;
    };
    check_sub_ulp_credit(first);
    EXPECT_EQ(receiver_amount(first.vented_surface->surface), baseline);
    restarted.restore_coupled_restart(uninterrupted.serialize_coupled_restart());
    EXPECT_EQ(receiver_amount(restarted.diagnostics().vented_surface->surface), baseline);

    const auto continued = uninterrupted.advance(dt);
    const auto restored = restarted.advance(dt);
    EXPECT_EQ(check_sub_ulp_credit(restored), check_sub_ulp_credit(continued));
    EXPECT_EQ(receiver_amount(continued.vented_surface->surface), next);
    EXPECT_EQ(receiver_amount(restored.vented_surface->surface), next);
    EXPECT_EQ(restored.vented_surface->receiver.at(vapor)->species_moles[2], next);
}

TEST_F(LowMachVentedSurfaceEscape, FullRingKineticTransportCrossesAxialFacesAndEscapes)
{
    constexpr double pi = std::numbers::pi;
    constexpr double cap_area = 3. * pi;
    constexpr std::size_t sectors = 4;
    const ArrReal z{0., 1., 2.};
    auto cylinder = std::make_shared<Flow::Mesh::Cylindrical>(
        Vec3D<ArrReal>{ArrReal{1., 2.}, {0., .5 * pi, pi, 1.5 * pi, 2. * pi}, z});
    ASSERT_TRUE(cylinder->is_theta_periodic());
    const std::size_t theta_partitions = ranks() > 1 ? 2 : 1;
    const auto mesh = std::make_shared<Flow::Mesh>(cylinder,
        Flow::Mesh::DistributionOptions{.orthogonal_partitions = std::array<std::size_t, 3>{1, theta_partitions,
                                            static_cast<std::size_t>(ranks()) / theta_partitions}});
    Vessel v(z, {0., cap_area}, false, {.slip = speed, .seed_all_layers = true, .scheme = Scheme::KineticEuler}, mesh);
    v.initialize();
    Coupler coupler(v.flow, v.reacting(v.surface(true)));
    const auto before = inventory(v, v.flow->state());
    const auto old_epoch = mesh->geometry_epoch();
    const auto trial = coupler.preview(dt);
    check_surface(v, trial);
    EXPECT_EQ(mesh->geometry_epoch(), old_epoch);
    EXPECT_EQ(trial.diagnostics().flow.kinetic_substeps, 1);
    EXPECT_LT(trial.diagnostics().vented_surface->geometry_elevation, v.height);

    int axial_faces = 0, cap_faces = 0, seam_faces = 0;
    for (const auto f : v.flow->volume_flux().owned_face_ids())
    {
        const auto& face = trial.owned_phase_transport()[v.flow->volume_flux().owned_row(f)];
        EXPECT_TRUE(face.eqmom_flux.at(vapor));
        if (!face.eqmom_flux[vapor])
            continue;
        const auto& flux = *face.eqmom_flux[vapor];
        if (is_cap(*mesh, f))
        {
            ++cap_faces;
            check_packet(flux.forward, speed * dt, speed);
            check_packet(flux.backward, 0., 0.);
        }
        else if (mesh->is_interior_face(f))
        {
            const auto area = mesh->face_area_vector(f);
            if (area.z != 0.)
            {
                ++axial_faces;
                const double rate = face.carrier_volume_flux - face.mesh_volume_flux + speed * area.z;
                const double fraction = dt * std::abs(rate) / (cap_area / sectors);
                EXPECT_GT(fraction, 0.);
                check_packet(rate > 0. ? flux.forward : flux.backward, fraction, speed);
                check_packet(rate > 0. ? flux.backward : flux.forward, 0., 0.);
            }
            else
            {
                const auto center = mesh->face_centroid(f);
                if (center.x > 0. && std::abs(center.y) < 1e-12)
                {
                    ++seam_faces;
                    if (ranks() > 1)
                    {
                        const auto neighbor = mesh->opposite_or_periodic_neighbor_cell(f, mesh->owner_cell(f));
                        EXPECT_GE(neighbor, static_cast<LO>(mesh->num_owned_cells()));
                    }
                    near(flux.forward.mass_kg + flux.backward.mass_kg, 0., speed * dt * seeded_kg);
                }
            }
        }
    }
    EXPECT_EQ(total(*mesh, axial_faces), sectors);
    EXPECT_EQ(total(*mesh, cap_faces), sectors);
    EXPECT_EQ(total(*mesh, seam_faces), 2);

    ASSERT_TRUE(trial.diagnostics().flow.eqmom_escape.at(vapor));
    const auto& escaped = *trial.diagnostics().flow.eqmom_escape[vapor];
    const double expected_mass = sectors * speed * dt * seeded_kg;
    near(escaped.mass_kg, expected_mass, expected_mass);
    near(escaped.count, sectors * speed * dt * seeded_count, sectors * speed * dt * seeded_count);
    check_open_budget(before, inventory(v, trial.state()), trial.diagnostics(), &escaped);
    EXPECT_EQ(receiver_amount(coupler.diagnostics().vented_surface->surface), 0.);
    coupler.commit(trial);
    near(receiver_amount(coupler.diagnostics().vented_surface->surface), expected_mass, expected_mass);
    const auto& receiver = *coupler.diagnostics().vented_surface->receiver.at(vapor);
    EXPECT_EQ(receiver.moments.moments, escaped.moments.moments);
    EXPECT_EQ(receiver.physical_momentum, escaped.physical_momentum);
}

void check_active_birth_and_film(bool warm)
{
    constexpr double rate = .0625, film_coefficient = .5, equilibrium = .125;
    constexpr double extent = .0078125;
    constexpr std::array chemistry{
        std::array{2 * extent, -extent}, std::array{0., 0.}, std::array{extent, -3 * extent}};
    const Configuration config{.slip = speed, .walls = true, .reacting_vapor = true, .scheme = Scheme::KineticEuler};
    const auto initialize = [warm](Vessel& vessel)
    {
        if (warm)
        {
            auto advective = vessel.options.linear;
            advective.backend = LinearSolverBackend::BiCGStab;
            advective.preconditioner = LinearPreconditioner::ILU0;
            vessel.options.momentum_linear = advective;
            vessel.options.carrier_transport_linear = advective;
        }
        vessel.initialize();
    };
    Vessel v({0., 1., 2.}, {0., 1.}, false, config);
    initialize(v);
    const auto& comm = *v.mesh->owned_cell_map()->getComm();
    const auto layer = [](const Flow::Mesh& mesh, size_t cell)
    { return mesh.cell_centroid(static_cast<LO>(cell)).z < 1. ? 0u : 1u; };
    const auto options = [&](const Vessel& test_vessel, MixtureVentedSurfaceOptions surface)
    {
        surface.collect_height_timings = warm;
        surface.warm_start_height_iterations = warm;
        auto controls = reacting_vapor_controls(test_vessel, std::move(surface));
        controls.source_identity = "opposed layerwise vapor production and consumption";
        controls.source = [mesh = test_vessel.mesh, layer, chemistry](const CoupledReactionContext& context, double)
        {
            ReactionSourceInput input;
            const auto step =
                std::min(static_cast<size_t>(context.reaction.environment.time / dt), chemistry.size() - 1);
            input.integratedExtents = {{1, chemistry[step][layer(*mesh, context.owned_cell)]}};
            return input;
        };
        const auto fingerprint = test_vessel.catalog->fingerprint();
        const auto solution_enthalpy = std::make_shared<const PartialMolarEnthalpyLaw>(
            PartialMolarEnthalpyLaw{{"analytic incompressible pool enthalpy", 1, fingerprint}, bounds,
                [](double t, double p, std::span<const double>)
                {
                    return PartialMolarEnthalpyPoint{
                        std::vector(3, energy_reference + cp_liquid * (t - initial_temperature) + p / 8.),
                        std::vector(3, cp_liquid), std::vector(3, .125)};
                }});
        controls.eqmom_population = std::make_shared<const MixtureEqmomProvider>(MixtureEqmomProvider{
            {"dissolved vapor feeds surface emission", 1, fingerprint},
            [mesh = test_vessel.mesh, layer](const MixtureEqmomContext& context)
            {
                EqmomEventBatch events;
                if (context.accepted_time < 2 * dt)
                    events.birth_kernels.push_back(make_eqmom_beta_birth_for_mean_mass(context.family, rate,
                        mean_masses[0], {EqmomBetaBirthWidthBasis::AbsoluteLocal, .5}, EqmomPhaseExchange::Dissolved));
                else if (layer(*mesh, context.owned_cell) == 0)
                    events.film = EqmomImplicitFilm{vapor_id, context.phase_volumes[solution],
                        [](const EqmomSecondaryPoint& point, std::uint32_t)
                        { return EqmomFilmValues{film_coefficient * point.local_coordinate, 1., equilibrium}; }};
                return events;
            },
            solution_enthalpy});
        return controls;
    };
    bool reject = false;
    int rejections = 0;
    const auto validate = [&](const MixtureVentedSurfaceDiagnostics& candidate)
    {
        EXPECT_GT(receiver_amount(candidate.surface), 0.);
        if (reject && comm.getRank() == comm.getSize() - 1)
        {
            ++rejections;
            throw std::runtime_error("Injected late failure with active vented gas accounting.");
        }
    };
    auto surface = v.surface(true);
    surface.validate_preview = validate;
    Coupler coupler(v.flow, options(v, std::move(surface)));
    const double initial_gas = inventory(v, v.flow->state()).moles[2];
    const auto gas_amount = [](const GasMolesBySpecies& amounts)
    {
        const auto it = amounts.find(vapor_name);
        return it == amounts.end() ? 0. : it->second;
    };
    double vented = 0., generated = 0., consumed = 0., net = 0.;
    std::vector<std::byte> first_image;
    for (size_t step = 0; step < chemistry.size(); ++step)
    {
        SCOPED_TRACE(step);
        const auto before = inventory(v, v.flow->state());
        const auto trial = coupler.preview(dt);
        check_surface(v, trial);
        if (warm)
        {
            const auto& work = trial.diagnostics().vented_surface->height_timings;
            ASSERT_GT(work.size(), 1U);
            EXPECT_FALSE(work.front().warm_started);
            EXPECT_TRUE(work.back().warm_started);
            EXPECT_GE(work.back().correctors, 2);
        }
        const auto& escaped = *trial.diagnostics().flow.eqmom_escape.at(vapor);
        EXPECT_GT(escaped.mass_kg, 0.);
        const auto after = inventory(v, trial.state());
        const bool film = step == 2;
        const double count = film ? 0. : 2 * rate * dt;
        near(trial.diagnostics().population_births[vapor], count, count);
        std::vector<double> changes;
        if (film)
            changes.resize(v.family->total_moment_width());
        double local_generated = 0., local_consumed = 0., local_dissolved = 0., local_submerged = 0.;
        for (size_t c = 0; c < trial.state().cells.size(); ++c)
        {
            const auto cell_layer = layer(*v.mesh, c);
            const auto& transported = trial.transport_snapshot().cells[c].phases;
            const auto& final = trial.state().cells[c].phases;
            double transfer = film ? 0. : rate * dt * mean_masses[0];
            if (film && cell_layer == 0)
            {
                const double liquid_volume =
                    std::accumulate(transported[solution].moles.begin(), transported[solution].moles.end(), 0.) / 8.;
                const double delta_mass_per_coordinate =
                    dt * film_coefficient * (final[solution].moles[2] / liquid_volume - equilibrium);
                const auto raw = eqmom_unpack_moments(*v.family, *transported[vapor].population_number,
                    transported[vapor].moles, *transported[vapor].eqmom_shape);
                for (std::size_t bin = 0; bin < v.family->segments().size(); ++bin)
                {
                    const auto& segment = v.family->segments()[bin];
                    const auto moments = raw.segment(*v.family, bin);
                    // Film frequency is proportional to local coordinate. Implicit solution concentration
                    // scales each occupied bin toward its lower cut without changing the count.
                    const double factor =
                        1. + delta_mass_per_coordinate / (segment.upper_mass_kg - segment.lower_mass_kg);
                    EXPECT_TRUE(factor > 0. && factor < 1.);
                    transfer += delta_mass_per_coordinate * moments[1];
                    for (std::size_t k = 1; k < moments.size(); ++k)
                        changes[v.family->moment_offset(bin) + k] += moments[k] * (std::pow(factor, k) - 1.);
                }
            }
            const double dissolved_change = chemistry[step][cell_layer] - transfer;
            near(final[solution].moles[2] - transported[solution].moles[2], dissolved_change, extent);
            near(final[vapor].moles[2] - transported[vapor].moles[2], transfer, extent);
            local_generated += std::max(dissolved_change, 0.) + std::max(transfer, 0.);
            local_consumed += std::max(-dissolved_change, 0.) + std::max(-transfer, 0.);
            local_dissolved += final[solution].moles[2];
            local_submerged += final[vapor].moles[2];
        }
        for (double& change : changes)
            change = total(*v.mesh, change);
        const double step_net = chemistry[step][0] + chemistry[step][1];
        check_open_budget(before, after, trial.diagnostics(), &escaped, count, changes, {-step_net, 0., step_net});
        generated += total(*v.mesh, local_generated);
        consumed += total(*v.mesh, local_consumed);
        net += step_net;
        vented += escaped.species_moles[2];
        const auto& candidate = trial.diagnostics().vented_surface->surface;
        ASSERT_TRUE(candidate.net_source_gas_moles);
        EXPECT_EQ(candidate.generated_gas_moles.size(), 1u);
        EXPECT_EQ(candidate.consumed_gas_moles.size(), 1u);
        near(gas_amount(candidate.generated_gas_moles), generated, generated);
        near(gas_amount(candidate.consumed_gas_moles), consumed, consumed);
        near(gas_amount(*candidate.net_source_gas_moles), net, extent);
        const double dissolved = total(*v.mesh, local_dissolved);
        const double submerged = total(*v.mesh, local_submerged);
        near(gas_amount(candidate.dissolved_gas_moles), dissolved, dissolved);
        near(gas_amount(candidate.submerged_gas_moles), submerged, submerged);
        near(receiver_amount(candidate), vented, vented);
        near(dissolved + submerged + vented, initial_gas + net, initial_gas);
        if (step == 1)
        {
            const auto prior = coupler.serialize_coupled_restart();
            const auto epoch = v.mesh->geometry_epoch();
            reject = true;
            EXPECT_THROW((void) coupler.preview(dt), std::exception);
            reject = false;
            EXPECT_EQ(total(*v.mesh, rejections), 1);
            EXPECT_EQ(v.mesh->geometry_epoch(), epoch);
            EXPECT_EQ(coupler.serialize_coupled_restart(), prior);
        }
        coupler.commit(trial);
        const auto& accepted = coupler.diagnostics().vented_surface->surface;
        EXPECT_EQ(accepted.generated_gas_moles, candidate.generated_gas_moles);
        EXPECT_EQ(accepted.consumed_gas_moles, candidate.consumed_gas_moles);
        EXPECT_EQ(accepted.net_source_gas_moles, candidate.net_source_gas_moles);
        EXPECT_EQ(accepted.vented_gas_moles, candidate.vented_gas_moles);
        if (step == 0)
            first_image = coupler.serialize_coupled_restart();
    }

    Vessel resumed({0., 1., 2.}, {0., 1.}, false, config);
    initialize(resumed);
    auto resumed_surface = resumed.surface(true);
    resumed_surface.validate_preview = validate;
    Coupler fresh(resumed.flow, options(resumed, std::move(resumed_surface)));
    fresh.restore_coupled_restart(first_image);
    const auto restored = fresh.serialize_coupled_restart();
    EXPECT_TRUE(std::ranges::equal(coupled_restart_test::decode_envelope(restored).vented,
        coupled_restart_test::decode_envelope(first_image).vented));
    (void) fresh.advance(dt);
    (void) fresh.advance(dt);
    EXPECT_EQ(coupled_restart_test::canonical_v14_body(fresh.serialize_coupled_restart()),
        coupled_restart_test::canonical_v14_body(coupler.serialize_coupled_restart()));
}

TEST_F(LowMachVentedSurfaceEscape, ActiveBirthAndFilmWithEscapeAndStressFreeViscousCap)
{
    check_active_birth_and_film(false);
}

TEST_F(LowMachVentedSurfaceEscape, WarmSplitSolvesRetainActiveBirthFilmAndEscape)
{
    check_active_birth_and_film(true);
}

struct NucleatingColumn
{
    static constexpr double interval = 1e-4, depth = .08, area = .1, pressure = 101325., temperature = 300.;
    static constexpr double rho = 1000., cp = 4200., expansion = 2.5e-4, compressibility = 4.5e-10;
    static constexpr double molar_mass = .028, gas_constant = 8.31446261815324, reference_energy = 6e5;
    static constexpr double cooling = -160., birth_pressure = pressure - 120., birth_width = 1.;
    static constexpr double maximum_birth_rate = 30000., nucleus_mass = 1e-9;
    static constexpr int corrector_budget = 20;
    static constexpr ThermodynamicBounds thermo_domain{285., 315., 50000., 200000.};
    const std::shared_ptr<Flow::Mesh> mesh;
    const std::shared_ptr<const SpeciesCatalog> catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{1, "L", molar_mass, {{"L", 1.}}, {SpeciesPhase::Liquid}},
            {vapor_id, vapor_name, molar_mass, {{"V", 1.}},
                {SpeciesPhase::Dissolved, SpeciesPhase::Dispersed, SpeciesPhase::Resolved}}});
    std::shared_ptr<const EqmomPopulationSchema> family;
    std::shared_ptr<Flow> flow;
    MixtureVentedSurfaceOptions surface;
    std::unique_ptr<Coupler> controller;
    std::vector<double> onset_pressures;
    struct SwitchingProbe
    {
        std::array<std::vector<double>, 2> pressures;
        bool reject_candidate = false;
        int rejections = 0;
    };
    struct FilmSample
    {
        double pressure, mass_upper_bound;
    };
    std::vector<FilmSample> film_samples;

    enum class Activation
    {
        Standard,
        NearThreshold,
        Alternating,
        TraceFilm,
        AdaptiveFilm,
        Sectional
    };
    // The nucleus and both seed masses lie at local coordinate x=1/2.
    static constexpr double small_mass = 1.e-17, medium_mass = 64. * small_mass, large_mass = 8192. * small_mass;
    static constexpr double tail_cut = 2. * medium_mass - 1.5 * small_mass, tail_scale = 2. * (large_mass - tail_cut);
    static constexpr double tension = .07, henry = 1.e-8;
    static constexpr std::array<double, 3> seed_counts{0., 32768., 1024.};
    static double bubble_pressure(double m, double t, double p)
    {
        // Independently solve (p R + 2 sigma) R^2 = 3 m R_g T / (4 pi M).
        const double rhs = 3. * m * gas_constant * t / (4. * std::numbers::pi * molar_mass);
        double lo = 0., hi = std::cbrt(rhs / p);
        for (int i = 0; i < 64; ++i)
        {
            const double r = std::midpoint(lo, hi);
            if ((p * r + 2. * tension) * r * r < rhs)
                lo = r;
            else
                hi = r;
        }
        return p + 2. * tension / std::midpoint(lo, hi);
    }

    static double transfer_area(std::uint32_t tag) { return tag == 2 ? 1.e-8 : 1.e-10; }

    static EqmomImplicitFilm sectional_film(double liquid_volume, double t, double p)
    {
        // Transfer area is prescribed by regime. The two occupied sizes
        // compete for one dissolved pool at different Laplace pressures.
        using Law = eqmom_source_detail::FrozenMassFilmLaw;
        const Law law(
            +[](double m, std::uint32_t tag, double temperature_K, double pressure_pa)
            { return EqmomFilmValues{.1, transfer_area(tag), henry * bubble_pressure(m, temperature_K, pressure_pa)}; },
            t, p);
        return {vapor_id, liquid_volume,
            law.with_pressure_partial(
                [=](double m, std::uint32_t tag)
                {
                    return Law::PressurePartial{.1 * transfer_area(tag),
                        vented_detail::ideal_henry_derivative(henry, p, bubble_pressure(m, t, p))};
                })};
    }

    static constexpr double close_pressure = pressure - 171., close_width = 5.;
    static constexpr double film_birth_pressure = pressure - 125., film_birth_width = 5.;
    static ArrReal repeated_edges(size_t columns)
    {
        ArrReal edges(columns + 1);
        for (size_t i = 0; i <= columns; ++i)
            edges[i] = area * static_cast<double>(i);
        return edges;
    }
    explicit NucleatingColumn(HeightCoupling coupling, double rate = maximum_birth_rate, bool grow = false,
        Activation law = Activation::Standard, bool split = false, SwitchingProbe* probe = nullptr, size_t columns = 1,
        double initial_heat = 0.)
        : mesh(vessel({0., .02, .04, .06, depth}, split ? ArrReal{0., area / 2., area} : repeated_edges(columns),
              split || columns > 1))
    {
        const bool trace_film = law == Activation::TraceFilm;
        const bool sectional = law == Activation::Sectional;
        const auto fingerprint = catalog->fingerprint();
        const auto liquid = make_linear_compressible_mixture_liquid(catalog, thermo_domain,
            [](std::span<const double>)
            {
                return LinearCompressibleMixtureLiquid{
                    temperature, pressure, rho, cp, expansion, compressibility, reference_energy, 0., 0.};
            });
        auto gas_domain = thermo_domain;
        if (sectional)
            gas_domain.maximum_pressure = 1.e6; // Includes the Laplace pressure of the smallest allowed nucleus.
        const auto gas = make_ideal_gas_mixture(catalog,
            std::vector<IdealGasCaloricSpecies>(2, {2.5 * gas_constant, temperature, molar_mass * reference_energy}),
            gas_domain, EnergyConvention::IncludesFormationEnergy, gas_constant);
        Flow::Options options;
        options.minimum_pressure = thermo_domain.minimum_pressure;
        options.maximum_pressure = thermo_domain.maximum_pressure;
        options.linear.preconditioner = LinearPreconditioner::None;
        options.linear.tolerance = 1e-12;
        options.phase_roles = {{Flow::PhaseRole::BulkLiquid, "pool"}, {Flow::PhaseRole::DispersedGas, family_name}};
        std::vector<EqmomSegmentSpec> segments{{.5 * nucleus_mass, 1.5 * nucleus_mass, EqmomKernelKind::Beta, 2, 4, 0}};
        if (law == Activation::AdaptiveFilm)
            segments.front().primary_nodes = 1;
        if (sectional)
        {
            segments = {{.5 * small_mass, 1.5 * small_mass, EqmomKernelKind::Beta, 1, 4, 0},
                {1.5 * small_mass, tail_cut, EqmomKernelKind::Beta, 1, 4, 1},
                {tail_cut, std::numeric_limits<double>::infinity(), EqmomKernelKind::ShiftedGamma, 2, 4, 2}};
            options.eqmom_surface_tension_laws = {
                nullptr, std::make_shared<const SurfaceTensionLaw>(
                             make_constant_surface_tension_law(tension, "sectional column tension", 1,
                                 thermo_domain.minimum_temperature, thermo_domain.maximum_temperature))};
            options.eqmom_model.capillary_domain = {false, true};
            surface.eqmom_escape_policy = EqmomEscapePolicy::IntactBubbles;
        }
        family =
            std::make_shared<const EqmomPopulationSchema>(catalog, fingerprint, family_name, options.phase_roles[vapor],
                sectional ? tail_scale : nucleus_mass, std::vector<EqmomMassFraction>{{1, 0.}, {vapor_id, 1.}},
                std::move(segments), EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum,
                sectional ? EqmomUpperBoundaryPolicy::Unbounded : EqmomUpperBoundaryPolicy::FiniteOutletRequired);
        options.eqmom_families = {nullptr, family};
        options.eqmom_model.scheme = Scheme::KineticEuler;
        options.eqmom_slip_laws = {
            nullptr, std::make_shared<const Flow::EqmomNativeSlipLaw>(Flow::EqmomNativeSlipLaw{"entrained nuclei", 1,
                         fingerprint, [](const EqmomSlipSample&, const EqmomSolverCell&) { return Vector{}; },
                         [grow, trace_film, sectional](std::size_t, const Vector&)
                         { return grow || trace_film || sectional ? .05 : 0.; }})};
        options.qbmm_eos_law_identities = {
            ThermalLawIdentity{"linear compressible pool", 1, fingerprint}, std::nullopt};

        Flow::State initial;
        initial.thermodynamic_pressure = pressure;
        for (std::size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            const double volume = mesh->cell_volume(static_cast<LO>(c));
            const double z = mesh->cell_centroid(static_cast<LO>(c)).z;
            const bool nucleating = z > .04 && z < .06;
            double count = trace_film && nucleating ? 1.e-6 : 0.;
            double gas_mass = count * nucleus_mass;
            double gas_volume = gas_mass / molar_mass * gas_constant * temperature / pressure;
            if (sectional && nucleating)
            {
                for (size_t r : {1u, 2u})
                {
                    const double m = r == 1 ? medium_mass : large_mass;
                    count += seed_counts[r];
                    gas_mass += seed_counts[r] * m;
                    gas_volume += seed_counts[r] * m * gas_constant * temperature /
                                  (molar_mass * bubble_pressure(m, temperature, pressure));
                }
            }
            const double gas_moles = gas_mass / molar_mass;
            const double liquid_mass = rho * (volume - gas_volume);
            const double dissolved = (sectional ? .01 : 1.) * volume;
            auto& cell = initial.cells.emplace_back();
            cell.phases = {{liquid, {liquid_mass / molar_mass - dissolved, dissolved}, pressure,
                               liquid_mass * reference_energy, temperature},
                {gas, {0., gas_moles}, pressure, gas_mass * reference_energy, count > 0. ? temperature : 0.}};
            cell.phase_numbers = {std::nullopt, count};
            EqmomExpandedMoments moments{std::vector<double>(family->total_moment_width())};
            for (size_t r = 0; r < family->segments().size(); ++r)
            {
                const auto raw = moments.segment(*family, r);
                const double n = sectional && nucleating ? seed_counts[r] : count;
                for (std::size_t k = 0; k < raw.size(); ++k)
                    raw[k] = std::ldexp(n, -static_cast<int>(k));
            }
            cell.eqmom_shape = {std::nullopt, eqmom_pack_moments(*family, count, cell.phases[vapor].moles, moments)};
        }
        flow = std::make_shared<Flow>(mesh, std::vector{liquid, gas}, options);
        flow->initialize(initial);

        surface.mesh = mesh;
        surface.top_boundary = cap;
        surface.ambient_pressure = pressure;
        surface.vessel = {.bottom_elevation = 0.,
            .top_elevation = 2 * depth,
            .cross_section_area = area * static_cast<double>(columns)};
        surface.coupling.minimum_absolute_pressure = thermo_domain.minimum_pressure;
        surface.coupling.maximum_absolute_pressure = thermo_domain.maximum_pressure;
        surface.escape_eqmom = true;
        surface.collect_height_timings = true;
        surface.height_coupling = coupling;
        surface.warm_start_height_iterations = true;
        if (probe)
            surface.validate_preview = [probe, rank = mesh->owned_cell_map()->getComm()->getRank()](
                                           const MixtureVentedSurfaceDiagnostics&)
            {
                if (probe->reject_candidate && rank == 0)
                {
                    ++probe->rejections;
                    throw std::runtime_error("Rejected converged nucleating surface");
                }
            };

        ReactingMixtureOptions reacting;
        reacting.mechanism = std::make_shared<const ReactionMechanism>(
            catalog, std::vector<ReactionDefinition>{}, gas->energy_convention());
        reacting.phases = {{SpeciesPhase::Liquid, {}, {SpeciesPhase::Liquid, SpeciesPhase::Dissolved}},
            {SpeciesPhase::Dispersed, family_name, {}}};
        reacting.maximum_correctors = corrector_budget;
        if (law == Activation::AdaptiveFilm)
            reacting.eqmom_substep_controls.emplace().relative_tolerance = .02;
        reacting.vented_surface = std::make_shared<const MixtureVentedSurfaceOptions>(surface);
        reacting.source_identity = "delayed heat extraction in the lower cell";
        reacting.source = [mesh = mesh, split, initial_heat](const CoupledReactionContext& context, double)
        {
            ReactionSourceInput input;
            if (mesh->cell_centroid(static_cast<LO>(context.owned_cell)).z < .02)
            {
                if (context.reaction.environment.time >= interval)
                    input.heat.integratedEnergy = split ? cooling / 2. : cooling;
                else if (initial_heat != 0.)
                    input.heat.integratedEnergy = initial_heat;
            }
            return input;
        };
        const auto enthalpy = std::make_shared<const PartialMolarEnthalpyLaw>(
            PartialMolarEnthalpyLaw{{"partial molar enthalpy of the linear pool", 1, fingerprint}, thermo_domain,
                [liquid](double t, double p, std::span<const double> fractions)
                {
                    const auto point = liquid->evaluate(t, p, fractions);
                    const double dh_dp = (1. - expansion * temperature - compressibility * (p - pressure)) / rho;
                    return PartialMolarEnthalpyPoint{std::vector(2, molar_mass * point.enthalpy),
                        std::vector(2, molar_mass * cp), std::vector(2, molar_mass * dh_dp)};
                }});
        reacting.eqmom_population = std::make_shared<const MixtureEqmomProvider>(MixtureEqmomProvider{
            {grow ? "nucleation followed by pressure-sensitive growth"
                  : "pressure threshold for dissolved gas nucleation",
                static_cast<std::uint64_t>(rate) + 100000 * static_cast<std::uint64_t>(law), fingerprint},
            [this, rate, grow, law, trace_film, probe](const MixtureEqmomContext& context)
            {
                EqmomEventBatch events;
                // Pressure signals travel from the cooled base to the nucleating layer.
                const auto center = mesh->cell_centroid(static_cast<LO>(context.owned_cell));
                if (!(center.z > .04 && center.z < .06))
                    return events;
                const double p = context.phases[solution].absolute_pressure;
                if (context.accepted_time >= interval)
                {
                    auto& samples = probe ? probe->pressures[center.x > area / 2.] : onset_pressures;
                    samples.push_back(p);
                }
                if (law == Activation::Sectional)
                {
                    if (context.accepted_time < interval)
                        return events;
                    events.film =
                        sectional_film(context.phase_volumes[solution], context.phases[solution].temperature, p);
                    if (p < film_birth_pressure)
                    {
                        const double activation = -std::expm1((p - film_birth_pressure) / film_birth_width);
                        events.birth_atoms.push_back({rate * activation, small_mass, EqmomPhaseExchange::Dissolved});
                    }
                    return events;
                }
                if (law == Activation::AdaptiveFilm)
                {
                    // Only a forming sweep populates this otherwise dry cell.
                    // Fresh substeps resolve uptake on the newborns.
                    if (context.accepted_time >= interval && p < film_birth_pressure)
                    {
                        const double activation = -std::expm1((p - film_birth_pressure) / film_birth_width);
                        events.birth_atoms.push_back({rate * activation, nucleus_mass, EqmomPhaseExchange::Dissolved});
                        using Law = eqmom_source_detail::FrozenMassFilmLaw;
                        const Law film(+[](double, std::uint32_t) { return EqmomFilmValues{.0002, 1., .5}; });
                        events.film = EqmomImplicitFilm{vapor_id, context.phase_volumes[solution],
                            film.with_pressure_partial([](double, std::uint32_t)
                                { return Law::PressurePartial{.0002, 0., EqmomFilmValues{.0002, 1., .5}}; })};
                    }
                    return events;
                }
                if (trace_film)
                {
                    if (context.accepted_time < interval)
                        return events;
                    if (p < film_birth_pressure)
                    {
                        const double activation = -std::expm1((p - film_birth_pressure) / film_birth_width);
                        events.birth_atoms.push_back({rate * activation, nucleus_mass, EqmomPhaseExchange::Dissolved});
                    }
                    else
                    {
                        // Existing bubbles still take up dissolved gas above the birth threshold.
                        constexpr double equilibrium = .5;
                        const double coefficient = 1.e-6 * std::exp(-.015 * (p - film_birth_pressure));
                        const double volume = context.phase_volumes[solution];
                        const double concentration =
                            context.material.amount(*catalog, vapor_id, SpeciesPhase::Dissolved) / volume;
                        // Area <= 1 m² per bubble and the implicit solve reduces this driving difference.
                        const double mass_upper_bound = context.population.number * context.time_step * coefficient *
                                                        (concentration - equilibrium) * molar_mass;
                        film_samples.push_back({p, mass_upper_bound});
                        events.film = EqmomImplicitFilm{vapor_id, volume,
                            [coefficient](const EqmomSecondaryPoint& point, std::uint32_t)
                            { return EqmomFilmValues{coefficient, 1. - point.local_coordinate, equilibrium}; }};
                    }
                    return events;
                }
                if (grow && context.accepted_time >= 2. * interval)
                {
                    // Existing bubbles approach the upper support mass without
                    // changing count. The growth rate falls with pressure.
                    const double k = 1000. * std::exp(-.015 * (p - pressure));
                    events.growth = EqmomGrowthLaw{.affine = {{0, nucleus_mass, .5 * k * nucleus_mass, -k}}};
                    return events;
                }
                const double threshold = law == Activation::Standard ? birth_pressure : close_pressure;
                const double width = law == Activation::Standard ? birth_width : close_width;
                if (p < threshold)
                {
                    const double activation = -std::expm1((p - threshold) / width);
                    const double factor = law == Activation::Alternating && context.stage.corrector % 2 ? 1.000001 : 1.;
                    events.birth_kernels.push_back(
                        make_eqmom_beta_birth_for_mean_mass(context.family, factor * rate * activation, nucleus_mass,
                            {EqmomBetaBirthWidthBasis::AbsoluteLocal, .5}, EqmomPhaseExchange::Dissolved));
                }
                return events;
            },
            enthalpy});
        controller = std::make_unique<Coupler>(flow, std::move(reacting));
    }

    struct Inventory
    {
        double dissolved_moles, gas_moles, count, energy, solvent_moles;
    };

    Inventory inventory(const Flow::State& state) const
    {
        Inventory local{};
        for (const auto& cell : state.cells)
        {
            local.dissolved_moles += cell.phases[solution].moles[1];
            local.gas_moles += cell.phases[vapor].moles[1];
            local.count += *cell.phase_numbers[vapor];
            local.energy += cell.phases[solution].internal_energy + cell.phases[vapor].internal_energy;
            local.solvent_moles += cell.phases[solution].moles[0];
        }
        return {total(*mesh, local.dissolved_moles), total(*mesh, local.gas_moles), total(*mesh, local.count),
            total(*mesh, local.energy), total(*mesh, local.solvent_moles)};
    }
};

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardStationaryContactsKeepTheirVacantNeighbors)
{
    using Column = NucleatingColumn;
    // Replication gives nonidentical binary spacings at the same exact
    // rest state. Only the third layer contains gas.
    for (const auto& [copies, sectional] : {std::pair{1u, false}, std::pair{4u, false}, std::pair{4u, true}})
    {
        SCOPED_TRACE(copies);
        SCOPED_TRACE(sectional);
        Column column(HeightCoupling::CoupledPicard, sectional ? 1.7e13 : 70000., false,
            sectional ? Column::Activation::Sectional : Column::Activation::TraceFilm, false, nullptr, copies);
        const auto initial = column.flow->state();
        const auto cold = column.controller->preview(Column::interval);
        check_coupled_height_work(cold, Column::corrector_budget);
        const auto& diagnostics = cold.diagnostics();
        EXPECT_EQ(diagnostics.flow.source_evaluations, 2);
        EXPECT_EQ(diagnostics.population_births[vapor], 0.);
        const auto& linear = diagnostics.flow.pressure_linear;
        EXPECT_TRUE(linear.converged);
        EXPECT_EQ(linear.iterations, 0);
        EXPECT_LE(linear.achieved_tolerance, column.flow->options().linear.tolerance);
        for (const auto& frame : diagnostics.vented_surface->height_timings)
            EXPECT_EQ(frame.pressure.krylov_passes, 0u);
        // The independently recovered maximum residual bounds the L2
        // norm on all rows, including the grounded one.
        const auto maximum = diagnostics.flow.vented_surface->compatible_continuity_residual;
        EXPECT_GE(linear.rhs_norm, maximum);
        EXPECT_LE(
            linear.rhs_norm, std::sqrt(4. * copies) * maximum * (1. + 8. * std::numeric_limits<double>::epsilon()));
        EXPECT_EQ(linear.column_statistics.size(), 1u);
        if (!linear.column_statistics.empty())
        {
            EXPECT_TRUE(linear.column_statistics[0].skipped_zero);
            EXPECT_EQ(linear.column_statistics[0].true_residual_norm, linear.rhs_norm);
        }
        EXPECT_EQ(diagnostics.vented_surface->geometry_elevation, Column::depth);
        EXPECT_TRUE(vented_detail::satisfies_flow_gates(column.flow->options(), diagnostics.flow));
        for (size_t c = 0; c < initial.cells.size(); ++c)
        {
            const auto& before = initial.cells[c];
            const auto& after = cold.state().cells[c];
            EXPECT_EQ(after.velocity, Vector{});
            EXPECT_EQ(after.mechanical_pressure, 0.);
            EXPECT_EQ(after.phase_numbers, before.phase_numbers);
            EXPECT_EQ(after.eqmom_shape, before.eqmom_shape);
            for (size_t a = 0; a < before.phases.size(); ++a)
            {
                EXPECT_EQ(after.phases[a].moles, before.phases[a].moles);
                EXPECT_EQ(after.phases[a].temperature, before.phases[a].temperature);
                EXPECT_EQ(after.phases[a].absolute_pressure, before.phases[a].absolute_pressure);
                EXPECT_NEAR(after.phases[a].internal_energy, before.phases[a].internal_energy,
                    8. * std::numeric_limits<double>::epsilon() * std::abs(before.phases[a].internal_energy));
            }
        }
        column.controller->commit(cold);
        for (const auto rate : accepted_flux(*column.flow))
            EXPECT_EQ(rate, 0.);
        const auto before = column.inventory(column.flow->state());
        // Cooling turns on at the next step. Exercise the ordinary nonzero solve.
        const auto active = column.controller->preview(Column::interval);
        check_coupled_height_work(active, Column::corrector_budget);
        const auto& cooled = active.diagnostics();
        EXPECT_GT(cooled.population_births[vapor], 0.);
        EXPECT_TRUE(vented_detail::satisfies_flow_gates(column.flow->options(), cooled.flow));
        const auto after = column.inventory(active.state());
        near(before.dissolved_moles - after.dissolved_moles, after.gas_moles - before.gas_moles,
            after.gas_moles - before.gas_moles);
        near(after.count - before.count, cooled.population_births[vapor], cooled.population_births[vapor]);
        near(after.energy - before.energy, copies * Column::cooling + cooled.flow.pressure_work,
            copies * Column::cooling);
    }
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardSubUlpHeatOnOneOwnerStillUsesThePressureSolver)
{
    using Column = NucleatingColumn;
    // Heat reaches only the bottom cell. Rounding the liquid stock alone
    // would miss the drive and admit the stationary pressure guess.
    constexpr double heat = 0x1p-40;
    Column column(HeightCoupling::CoupledPicard, 1.7e13, false, Column::Activation::Sectional, false, nullptr, 1, heat);
    const auto initial = column.flow->state();
    for (size_t c = 0; c < initial.cells.size(); ++c)
        if (column.mesh->cell_centroid(static_cast<LO>(c)).z < .02)
        {
            const auto energy = initial.cells[c].phases[solution].internal_energy;
            EXPECT_EQ(energy + heat, energy);
        }
    const auto trial = column.controller->preview(Column::interval);
    check_coupled_height_work(trial, Column::corrector_budget);
    const auto& diagnostics = trial.diagnostics();
    EXPECT_EQ(diagnostics.external_heat, heat);
    EXPECT_TRUE(vented_detail::satisfies_flow_gates(column.flow->options(), diagnostics.flow));
    size_t passes = 0;
    for (const auto& frame : diagnostics.vented_surface->height_timings)
        passes += frame.pressure.krylov_passes;
    EXPECT_GE(passes, static_cast<size_t>(diagnostics.flow.source_evaluations));
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardNucleatingColumnIsInvariantUnderCapSubdivision)
{
    using Column = NucleatingColumn;
    // Two identical half-area columns have the same vertical response as
    // one full column. The cap mode now spans multiple pressure rows.
    Column whole(HeightCoupling::CoupledPicard);
    Column split(
        HeightCoupling::CoupledPicard, Column::maximum_birth_rate / 2., false, Column::Activation::Standard, true);
    whole.controller->advance(Column::interval);
    split.controller->advance(Column::interval);
    const auto first = whole.controller->preview(Column::interval);
    const auto second = split.controller->preview(Column::interval);
    check_coupled_height_work(first, Column::corrector_budget);
    check_coupled_height_work(second, Column::corrector_budget);
    const auto& a = first.diagnostics();
    const auto& b = second.diagnostics();
    ASSERT_GT(a.population_births[vapor], 0.);
    near(b.vented_surface->geometry_elevation, a.vented_surface->geometry_elevation, Column::depth);
    near(b.population_births[vapor], a.population_births[vapor], a.population_births[vapor]);
    EXPECT_TRUE(vented_detail::satisfies_flow_gates(split.flow->options(), b.flow));
}

void record_pressure_work(const MixtureVentedSurfaceDiagnostics& surface)
{
    int passes = 0;
    double projection = 0.;
    for (const auto& frame : surface.height_timings)
    {
        passes += static_cast<int>(frame.pressure.krylov_passes);
        projection += frame.projection_seconds;
    }
    testing::Test::RecordProperty("height_iterations", surface.height_iterations);
    testing::Test::RecordProperty("pressure_krylov_passes", passes);
    testing::Test::RecordProperty("projection_microseconds", std::to_string(1.e6 * projection));
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardSwitchingCellsResetAfterRejectedPreview)
{
    using Column = NucleatingColumn;
    // Two half-area columns share a moving cap. On multiple ranks the two
    // nucleating cells have distinct owners. Cooling at the base drives onset.
    constexpr double rate = 37500. / 2.;
    Column::SwitchingProbe probe;
    Column column(HeightCoupling::CoupledPicard, rate, false, Column::Activation::Standard, true, &probe);
    const auto lead = column.controller->advance(Column::interval);
    EXPECT_EQ(lead.population_births[vapor], 0.);
    const auto before = column.inventory(column.flow->state());
    const auto saved = column.controller->serialize_coupled_restart();
    const auto epoch = column.mesh->geometry_epoch();
    const auto volumes = cell_volumes(*column.mesh);
    const auto flux = accepted_flux(*column.flow);
    const auto unchanged = [&]
    {
        EXPECT_EQ(column.controller->serialize_coupled_restart(), saved);
        EXPECT_EQ(column.mesh->geometry_epoch(), epoch);
        EXPECT_EQ(cell_volumes(*column.mesh), volumes);
        EXPECT_EQ(accepted_flux(*column.flow), flux);
    };

    const auto retained = column.controller->preview(Column::interval);
    unchanged();
    check_coupled_height_work(retained, Column::corrector_budget);
    const auto& stats = retained.diagnostics();
    const auto& surface = *stats.vented_surface;
    const int evaluations = stats.flow.source_evaluations;
    RecordProperty("source_evaluations", evaluations);
    RecordProperty("height_iterations", surface.height_iterations);
    double projection = 0.;
    int passes = 0;
    for (const auto& height : surface.height_timings)
    {
        projection += height.projection_seconds;
        passes += static_cast<int>(height.pressure.krylov_passes);
    }
    RecordProperty("projection_microseconds", std::to_string(1.e6 * projection));
    // With this small unpreconditioned batched solve each ordinary
    // projection costs one pass. A crossing must incur additional
    // pressure work without any new calls to the birth law.
    EXPECT_GT(passes, evaluations);
    RecordProperty("pressure_krylov_passes", passes);
    EXPECT_GT(surface.height_iterations, 1);
    EXPECT_TRUE(vented_detail::satisfies_flow_gates(column.flow->options(), stats.flow));
    EXPECT_LE(stats.flow.maximum_event_residual, 1.);
    EXPECT_LE(stats.flow.maximum_source_residual, 1.);
    EXPECT_LE(stats.flow.maximum_thermal_residual, 1.);

    const auto& comm = *column.mesh->owned_cell_map()->getComm();
    const auto agree = [&]<class T>(T value)
    {
        T minimum{}, maximum{};
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &value, &minimum);
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 1, &value, &maximum);
        EXPECT_EQ(minimum, maximum);
    };
    agree(evaluations);
    agree(surface.height_iterations);
    agree(surface.geometry_elevation);
    agree(stats.population_births[vapor]);

    // Each cell must actually turn on, turn off, then supply a fresh birth
    // packet at its final rate pressure. No projection may call the provider.
    const auto samples = probe.pressures;
    double local_births = 0.;
    for (const auto& pressures : samples)
    {
        EXPECT_EQ(total(*column.mesh, int(!pressures.empty())), 1);
        if (pressures.empty())
            continue;
        EXPECT_EQ(pressures.size(), static_cast<std::size_t>(evaluations));
        EXPECT_GE(pressures.front(), Column::birth_pressure);
        bool active = false, switched_off = false;
        for (const double p : pressures)
        {
            switched_off |= active && p >= Column::birth_pressure;
            active = p < Column::birth_pressure;
        }
        EXPECT_TRUE(switched_off);
        EXPECT_TRUE(active);
        local_births -=
            rate * Column::interval * std::expm1((pressures.back() - Column::birth_pressure) / Column::birth_width);
    }
    const double births = total(*column.mesh, local_births);
    const auto after = column.inventory(retained.state());
    EXPECT_GT(births, 0.);
    near(stats.population_births[vapor], births, births);
    near(after.count, births, births);
    near(after.gas_moles * Column::molar_mass, births * Column::nucleus_mass, births * Column::nucleus_mass);
    near(before.dissolved_moles - after.dissolved_moles, after.gas_moles, after.gas_moles);
    near(after.solvent_moles, before.solvent_moles, before.solvent_moles);
    near(after.energy - before.energy, Column::cooling + stats.flow.pressure_work, Column::cooling);
    EXPECT_EQ(stats.flow.eqmom_escape[vapor].value().mass_kg, 0.);

    // Reject only after the complete response history has been populated.
    probe.pressures = {};
    probe.reject_candidate = true;
    EXPECT_THROW((void) column.controller->preview(Column::interval), std::exception);
    probe.reject_candidate = false;
    EXPECT_EQ(total(*column.mesh, probe.rejections), 1);
    EXPECT_EQ(probe.pressures, samples);
    unchanged();

    probe.pressures = {};
    const auto repeated = column.controller->preview(Column::interval);
    EXPECT_EQ(probe.pressures, samples);
    EXPECT_EQ(repeated.diagnostics().flow.source_evaluations, evaluations);
    check_same(repeated.state(), retained.state(), true);
    check_same_surface(*repeated.diagnostics().vented_surface, surface);
    unchanged();
    column.controller->commit(retained);
    check_same(column.flow->state(), retained.state(), false);
    check_same_surface(*column.controller->diagnostics().vented_surface, surface);
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardVentedDiagonalRetainsFaceWhenStorageDominates)
{
    constexpr double face = 0x1p-54;
    const vented_detail::FrozenPressureDiagonal diagonal{0, face};
    EXPECT_EQ(diagonal.with_storage(1.), 1.);
    const double endpoint = diagonal.with_storage(face);
    EXPECT_EQ(endpoint, 2. * face);
    EXPECT_EQ(.5 + .5 * face / endpoint, .75);
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardBoundsCapDeferralAndInvalidatesFallback)
{
    vented_detail::CoupledStep step;
    step.screening = 1.;
    step.cap.fraction = .25;
    step.support_changed = true;
    step.previous_projection = 4.;
    EXPECT_TRUE(step.defer_sweep(1, 3., 1., true));
    EXPECT_TRUE(step.support_changed);
    EXPECT_FALSE(step.stable_response);
    EXPECT_TRUE(step.defer_sweep(2, 2.5, 1., true));
    EXPECT_FALSE(step.defer_sweep(3, 2., 1., true));
    step.stable_response = true;
    EXPECT_TRUE(step.may_defer_sweep(0, 1.75));
    EXPECT_FALSE(step.may_defer_sweep(0, 2.));
    EXPECT_TRUE(step.defer_sweep(0, 1.75, 1., true));
    EXPECT_FALSE(step.stable_response);
    EXPECT_FALSE(step.defer_sweep(1, 1.75, 1., true));
    EXPECT_FALSE(step.defer_sweep(2, 1.8, 1., true));
    EXPECT_FALSE(step.defer_sweep(3, 1.7, 1., false));
    step.refresh_cap = [](auto&, double) {};
    EXPECT_FALSE(step.defer_sweep(4, 1.6, 1., true));
    step.cap.pressure_per_rate = {1.};
    step.active_compliance = {2.};
    step.invalidate_sensitivity();
    EXPECT_FALSE(step.refresh_cap);
    EXPECT_TRUE(step.cap.pressure_per_rate.empty());
    EXPECT_TRUE(step.active_compliance.empty());
    EXPECT_EQ(step.cap.fraction, 0.);
    EXPECT_FALSE(step.defer_sweep(5, 1.5, 1., true));
    step.reset_pressure_response();
    EXPECT_EQ(step.deferred_sweeps, 0);
    EXPECT_EQ(step.previous_projection, 0.);
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardSettlesAfterCancellationOnTheFirstProjection)
{
    // Unit area and volumes in units of the movement threshold. The
    // settled column has dr/dh = -1/f. Two relaxing pressure modes cancel
    // the first projection after each move, then expose the previous sweep.
    constexpr double fraction = .225;
    vented_detail::CoupledStep step;
    step.screening = 4.;
    step.cap.fraction = fraction;
    step.previous_projection = 4.;
    double last_sweep = fraction * step.previous_projection;
    double height = last_sweep / 2.;
    for (int frame = 1; frame <= 3; ++frame)
    {
        const double settled = -height / fraction;
        double slow = 1., fast = 1.;
        for (int i = 0; i < 16; ++i)
        {
            const double projected = (1. - slow) * settled - (31. / 16.) * (slow - fast) * last_sweep / fraction;
            const bool move = std::abs(settled) > 1. && std::abs(projected) > 1.;
            const bool deferred = step.defer_sweep(i, projected, 1., move);
            if (i == 0)
                EXPECT_FALSE(deferred);
            if (frame == 1 && i == 1)
                EXPECT_TRUE(deferred);
            if (move && !deferred)
            {
                last_sweep = fraction * projected;
                height += last_sweep;
                break;
            }
            if (std::abs(settled) <= 1. && std::abs(projected) <= 1. && std::abs(projected - settled) < .01)
            {
                EXPECT_EQ(frame, 2);
                return;
            }
            slow *= .5;
            fast *= .125;
        }
    }
    FAIL() << "Restaging repeatedly restarted the pressure modes";
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardDryShutoffRetainsResponseAcrossFreshFilmPartitions)
{
    using Column = NucleatingColumn;
    Column column(HeightCoupling::CoupledPicard, 37500., false, Column::Activation::AdaptiveFilm);
    column.controller->advance(Column::interval);
    const auto before = column.inventory(column.flow->state());
    const auto saved = column.controller->serialize_coupled_restart();
    const auto trial = column.controller->preview(Column::interval);
    check_coupled_height_work(trial, Column::corrector_budget);
    const auto& d = trial.diagnostics();
    RecordProperty("source_evaluations", d.flow.source_evaluations);
    record_pressure_work(*d.vented_surface);
    bool formed = false, shutoff = false, returned = false;
    for (double p : column.onset_pressures)
    {
        const bool on = p < Column::film_birth_pressure;
        returned |= shutoff && on;
        shutoff |= formed && !on;
        formed |= on;
    }
    EXPECT_EQ(total(*column.mesh, int(returned)), 1);
    int refined = 0;
    for (const auto& row : trial.eqmom_source_receipt()->cells)
        if (row[vapor] && row[vapor]->births > 0. && row[vapor]->replay.size() > 2)
            ++refined;
    EXPECT_EQ(total(*column.mesh, refined), 1);
    const auto after = column.inventory(trial.state());
    EXPECT_GT(after.gas_moles * Column::molar_mass, after.count * Column::nucleus_mass);
    near(after.count, d.population_births[vapor], after.count);
    near(before.dissolved_moles - after.dissolved_moles, after.gas_moles, after.gas_moles);
    near(after.energy - before.energy, Column::cooling + d.flow.pressure_work, Column::cooling);
    EXPECT_TRUE(vented_detail::satisfies_flow_gates(column.flow->options(), d.flow));
    EXPECT_EQ(column.controller->serialize_coupled_restart(), saved);
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardSectionalBirthFilmAndCapillaryInventory)
{
    using Column = NucleatingColumn;
    constexpr double rate = 1.7e13;
    Column column(HeightCoupling::CoupledPicard, rate, false, Column::Activation::Sectional);
    column.controller->advance(Column::interval);
    const auto before = column.inventory(column.flow->state());
    const auto checkpoint = column.controller->serialize_coupled_restart();
    const auto epoch = column.mesh->geometry_epoch();
    const auto trial = column.controller->preview(Column::interval);
    check_coupled_height_work(trial, Column::corrector_budget);
    const auto& d = trial.diagnostics();
    const auto& surface = *d.vented_surface;
    RecordProperty("source_evaluations", d.flow.source_evaluations);
    record_pressure_work(surface);
    EXPECT_TRUE(vented_detail::satisfies_flow_gates(column.flow->options(), d.flow));
    EXPECT_EQ(column.controller->serialize_coupled_restart(), checkpoint);
    EXPECT_EQ(column.mesh->geometry_epoch(), epoch);
    EXPECT_EQ(d.flow.eqmom_escape.at(vapor)->mass_kg, 0.);
    const auto pressures = column.onset_pressures;
    if (!pressures.empty())
        EXPECT_EQ(pressures.size(), static_cast<size_t>(d.flow.source_evaluations));
    bool active = false, shutoff = false;
    for (const double p : pressures)
    {
        shutoff |= active && p >= Column::film_birth_pressure;
        active = p < Column::film_birth_pressure;
    }
    EXPECT_EQ(total(*column.mesh, int(shutoff)), 1);
    EXPECT_EQ(total(*column.mesh, int(active)), 1);
    const double local_births =
        active ? -Column::interval * rate *
                     std::expm1((pressures.back() - Column::film_birth_pressure) / Column::film_birth_width)
               : 0.;
    const double births = total(*column.mesh, local_births);
    ASSERT_GT(births, 0.);
    const auto after = column.inventory(trial.state());
    near(d.population_births[vapor], births, births);
    near(after.count - before.count, births, births);
    // Recover physical kg from the independent count and first raw moment
    // of each segment. Only the initially empty segment receives births.
    std::array<double, 3> mass{};
    for (const auto& cell : trial.state().cells)
    {
        const auto raw = eqmom_unpack_moments(
            *column.family, *cell.phase_numbers[vapor], cell.phases[vapor].moles, *cell.eqmom_shape[vapor]);
        for (size_t r = 0; r < mass.size(); ++r)
        {
            const auto& spec = column.family->segments()[r];
            const auto block = raw.segment(*column.family, r);
            const double width = r == 2 ? Column::tail_scale : spec.upper_mass_kg - spec.lower_mass_kg;
            mass[r] += spec.lower_mass_kg * block[0] + width * block[1];
        }
    }
    for (auto& kg : mass)
        kg = total(*column.mesh, kg);
    near(mass[0], births * Column::small_mass, mass[0]);
    EXPECT_GT(mass[1], Column::seed_counts[1] * Column::medium_mass);
    EXPECT_GT(mass[2], Column::seed_counts[2] * Column::large_mass);
    near(after.gas_moles * Column::molar_mass, mass[0] + mass[1] + mass[2], after.gas_moles * Column::molar_mass);
    near(before.dissolved_moles - after.dissolved_moles, after.gas_moles - before.gas_moles,
        after.gas_moles - before.gas_moles);
    near(after.solvent_moles, before.solvent_moles, before.solvent_moles);
    near(after.energy - before.energy, Column::cooling + d.flow.pressure_work, Column::cooling);
    column.onset_pressures.clear();
    const auto replay = column.controller->preview(Column::interval);
    EXPECT_EQ(column.onset_pressures, pressures);
    check_same(replay.state(), trial.state(), true);
    check_same_surface(*replay.diagnostics().vented_surface, surface);
    EXPECT_EQ(column.controller->serialize_coupled_restart(), checkpoint);
    EXPECT_EQ(column.mesh->geometry_epoch(), epoch);
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardCapRateUsesOnlyRepresentableUnclippedProposals)
{
    vented_detail::CoupledStep step;
    step.area = 2.;
    step.lower = .5;
    step.upper = 1.5;
    step.cap.fraction = .5;
    EXPECT_EQ(step.represented_cap_rate(1., 1., .25), 0.);
    step.screening = 1.;
    // A one-unit defect gives a quarter-unit height change and a
    // two-unit volume rate at this time step.
    EXPECT_EQ(step.represented_cap_rate(1., 1., .25), 2.);
    EXPECT_EQ(step.represented_cap_rate(1., -1., .25), -2.);
    EXPECT_EQ(step.represented_cap_rate(1., 3., .25), 0.);
    EXPECT_EQ(step.represented_cap_rate(1., -3., .25), 0.);
    EXPECT_EQ(step.represented_cap_rate(1., std::numeric_limits<double>::epsilon(), .25), 0.);
    // The rounded product is half an ulp but a fused update
    // would round up to the next representable elevation.
    constexpr auto epsilon = std::numeric_limits<double>::epsilon();
    step.cap.fraction = std::nextafter(1., 0.);
    EXPECT_EQ(step.represented_cap_rate(1., epsilon * (1. + epsilon), .25), 0.);
    step.screening = 0.;
    EXPECT_EQ(step.represented_cap_rate(1., 1., .25), 0.);
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardScreenedStepRespectsDirectionAndBothBounds)
{
    using vented_detail::extend_screened_step;
    for (const double sign : {-1., 1.})
    {
        // Halving a residual gives a secant step equal to the previous height change.
        const auto extend = [sign](double screened, double previous, double change)
        { return sign * extend_screened_step(sign * screened, sign, sign, sign * previous, sign * change); };
        EXPECT_EQ(extend(.5, 2., .75), .75);
        EXPECT_EQ(extend(.25, 2., .75), .5);
        EXPECT_EQ(extend(.75, 2., 2.), 1.);
        EXPECT_EQ(extend(.5, 2., .25), .5);
        EXPECT_EQ(extend(.5, 2., -.75), .5);
        EXPECT_EQ(extend(.5, -2., .75), .5);
        EXPECT_EQ(extend(.5, 1., .75), .5);
        EXPECT_EQ(extend(.5, .5, .75), .5);
    }
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardNucleationClosesAfterActivationAndPressureReversals)
{
    using Column = NucleatingColumn;
    for (const double rate : {15000., 25000., 32000., 32500., 35000., 37500., 49500.})
    {
        SCOPED_TRACE(rate);
        Column column(HeightCoupling::CoupledPicard, rate);
        const auto lead = column.controller->advance(Column::interval);
        EXPECT_EQ(lead.population_births[vapor], 0.);
        const auto before = column.inventory(column.flow->state());
        const auto checkpoint = column.controller->serialize_coupled_restart();
        const auto trial = column.controller->preview(Column::interval);
        check_coupled_height_work(trial, Column::corrector_budget);
        EXPECT_EQ(column.controller->serialize_coupled_restart(), checkpoint);
        const auto& diagnostics = trial.diagnostics();
        RecordProperty("correctors_at_" + std::to_string(static_cast<int>(rate)), diagnostics.flow.source_evaluations);
        if (rate < Column::maximum_birth_rate)
            EXPECT_LT(diagnostics.flow.source_evaluations, 7);

        const auto& pressures = column.onset_pressures;
        bool seen_birth = false, switched_off = false;
        for (const double pressure : pressures)
        {
            switched_off |= seen_birth && pressure >= Column::birth_pressure;
            seen_birth |= pressure < Column::birth_pressure;
        }
        if (rate > Column::maximum_birth_rate)
            EXPECT_EQ(total(*column.mesh, int(switched_off)), 1);
        const bool active = !pressures.empty() && pressures.back() < Column::birth_pressure;
        const double births = active ? -Column::interval * rate *
                                           std::expm1((pressures.back() - Column::birth_pressure) / Column::birth_width)
                                     : 0.;
        const auto after = column.inventory(trial.state());
        EXPECT_GT(after.count, 0.);
        near(after.count, total(*column.mesh, births), after.count);
        near(after.count, diagnostics.population_births[vapor], after.count);
        near(after.gas_moles * Column::molar_mass, after.count * Column::nucleus_mass,
            after.count * Column::nucleus_mass);
        near(before.dissolved_moles - after.dissolved_moles, after.gas_moles, after.gas_moles);
        near(after.gas_moles + after.dissolved_moles, before.dissolved_moles, before.dissolved_moles);
        near(after.solvent_moles, before.solvent_moles, before.solvent_moles);
        near(after.energy - before.energy, Column::cooling + diagnostics.flow.pressure_work, Column::cooling);
        EXPECT_EQ(diagnostics.flow.eqmom_escape.at(vapor).value().mass_kg, 0.);
        EXPECT_TRUE(vented_detail::satisfies_flow_gates(column.flow->options(), diagnostics.flow));
        EXPECT_LE(diagnostics.flow.maximum_event_residual, 1.);
        EXPECT_LE(diagnostics.flow.maximum_source_residual, 1.);
    }
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardNucleationClosesAcrossFallingPressureWithTraceFilm)
{
    using Column = NucleatingColumn;
    constexpr double birth_rate = 70000.;
    Column column(HeightCoupling::CoupledPicard, birth_rate, false, Column::Activation::TraceFilm);
    const auto lead = column.controller->advance(Column::interval);
    EXPECT_EQ(lead.population_births[vapor], 0.);
    const auto before = column.inventory(column.flow->state());
    const auto saved = column.controller->serialize_coupled_restart();
    const auto epoch = column.mesh->geometry_epoch();

    const auto trial = column.controller->preview(Column::interval);
    const auto& diagnostics = trial.diagnostics();
    RecordProperty("source_evaluations", diagnostics.flow.source_evaluations);
    record_pressure_work(*diagnostics.vented_surface);
    check_coupled_height_work(trial, Column::corrector_budget);
    EXPECT_EQ(column.controller->serialize_coupled_restart(), saved);
    EXPECT_EQ(column.mesh->geometry_epoch(), epoch);
    EXPECT_TRUE(vented_detail::satisfies_flow_gates(column.flow->options(), diagnostics.flow));
    EXPECT_LE(diagnostics.flow.maximum_source_residual, 1.);
    EXPECT_LE(diagnostics.flow.maximum_event_residual, 1.);
    EXPECT_LE(diagnostics.flow.maximum_thermal_residual, 1.);

    // After a birth sample, two successive source evaluations remain above onset
    // while pressure falls. Only the trace film law can add gas in this pair.
    const auto& pressures = column.onset_pressures;
    bool seen_birth = false, found_film_pair = false;
    for (std::size_t i = 1; i < pressures.size(); ++i)
    {
        const double previous = pressures[i - 1], current = pressures[i];
        seen_birth |= previous < Column::film_birth_pressure;
        if (!seen_birth || previous <= current || current < Column::film_birth_pressure)
            continue;
        const auto& film = column.film_samples;
        const auto a = std::ranges::find(film, previous, &Column::FilmSample::pressure);
        const auto b = std::ranges::find(film, current, &Column::FilmSample::pressure);
        if (a == film.end() || b == film.end())
            continue;
        EXPECT_GT(a->mass_upper_bound, 0.);
        EXPECT_GT(b->mass_upper_bound, 0.);
        const double film_volume_bound = std::max(a->mass_upper_bound, b->mass_upper_bound) * Column::gas_constant *
                                         Column::temperature / (Column::molar_mass * current);
        const double compression = Column::area * (Column::depth / 4.) * Column::compressibility * (previous - current);
        EXPECT_LT(film_volume_bound, .01 * compression);
        found_film_pair = true;
        break;
    }
    EXPECT_EQ(total(*column.mesh, int(found_film_pair)), 1);

    const double local_births =
        pressures.empty() || pressures.back() >= Column::film_birth_pressure
            ? 0.
            : -Column::interval * birth_rate *
                  std::expm1((pressures.back() - Column::film_birth_pressure) / Column::film_birth_width);
    const double births = total(*column.mesh, local_births);
    ASSERT_GT(births, 0.);
    const auto after = column.inventory(trial.state());
    const double transfer = births * Column::nucleus_mass / Column::molar_mass;
    near(diagnostics.population_births[vapor], births, births);
    near(after.count - before.count, births, births);
    near(after.gas_moles - before.gas_moles, transfer, transfer);
    near(before.dissolved_moles - after.dissolved_moles, transfer, transfer);
    near(after.solvent_moles, before.solvent_moles, before.solvent_moles);
    near(after.energy - before.energy, Column::cooling + diagnostics.flow.pressure_work, Column::cooling);
    EXPECT_EQ(diagnostics.flow.eqmom_escape[vapor].value().mass_kg, 0.);
    column.controller->commit(trial);
    EXPECT_EQ(column.flow->state().time, 2. * Column::interval);
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardNearThresholdBirthResolvesTheCarrierAndRechecksSources)
{
    using Column = NucleatingColumn;
    for (const auto law : {Column::Activation::NearThreshold, Column::Activation::Alternating})
    {
        Column column(HeightCoupling::CoupledPicard, Column::maximum_birth_rate, false, law);
        column.controller->advance(Column::interval);
        const auto saved = column.controller->serialize_coupled_restart();
        const auto before = column.inventory(column.flow->state());
        if (law == Column::Activation::Alternating)
        {
            // Even after the flow settles, a changing provider must still fail.
            EXPECT_THROW((void) column.controller->preview(Column::interval), Flow::SourceCorrectorExhausted);
            EXPECT_EQ(column.controller->serialize_coupled_restart(), saved);
            continue;
        }

        const auto trial = column.controller->preview(Column::interval);
        const auto& stats = trial.diagnostics();
        const auto& flow = stats.flow;
        check_coupled_height_work(trial, Column::corrector_budget);
        EXPECT_EQ(column.controller->serialize_coupled_restart(), saved);
        EXPECT_TRUE(vented_detail::satisfies_flow_gates(column.flow->options(), flow));
        EXPECT_LE(flow.maximum_source_residual, 1.);
        EXPECT_LE(flow.maximum_event_residual, 1.);
        EXPECT_LE(flow.maximum_thermal_residual, 1.);
        const auto after = column.inventory(trial.state());
        const auto& pressures = column.onset_pressures;
        const double births = pressures.empty()
                                  ? 0.
                                  : -Column::interval * Column::maximum_birth_rate *
                                        std::expm1((pressures.back() - Column::close_pressure) / Column::close_width);
        EXPECT_GT(after.count, 0.);
        near(after.count, total(*column.mesh, births), after.count);
        near(after.count, stats.population_births[vapor], after.count);
        near(after.gas_moles * Column::molar_mass, after.count * Column::nucleus_mass,
            after.count * Column::nucleus_mass);
        const double tolerance = column.flow->options().conservation_relative_tolerance;
        near(after.dissolved_moles + after.gas_moles, before.dissolved_moles, before.dissolved_moles, tolerance);
        near(after.energy - before.energy, Column::cooling + flow.pressure_work, before.energy, tolerance);
        column.controller->commit(trial);
        EXPECT_EQ(column.flow->state().time, 2. * Column::interval);
    }
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardGrowthUsesTheProjectedRatePressure)
{
    using Column = NucleatingColumn;
    Column coupled(HeightCoupling::CoupledPicard, Column::maximum_birth_rate, true);
    Column nested(HeightCoupling::Nested, Column::maximum_birth_rate, true);
    for (auto* column : {&coupled, &nested})
    {
        column->controller->advance(Column::interval);
        const auto born = column->controller->advance(Column::interval);
        EXPECT_GT(born.population_births[vapor], 0.);
    }
    const auto before = coupled.inventory(coupled.flow->state());
    const auto reference = nested.controller->preview(Column::interval);
    const auto trial = coupled.controller->preview(Column::interval);
    const auto& stats = trial.diagnostics();
    check_coupled_height_work(trial, Column::corrector_budget);
    EXPECT_LE(stats.vented_surface->height_iterations, 6);
    EXPECT_LE(stats.flow.source_evaluations, 10);
    EXPECT_EQ(stats.population_births[vapor], 0.);
    EXPECT_TRUE(vented_detail::satisfies_flow_gates(coupled.flow->options(), stats.flow));
    EXPECT_LE(stats.flow.maximum_event_residual, 1.);
    EXPECT_LE(stats.flow.maximum_thermal_residual, 1.);
    const auto after = coupled.inventory(trial.state());
    EXPECT_GT(after.gas_moles, before.gas_moles);
    near(after.count, before.count, before.count);
    // Compare the transfer independently of the carrier's transport balance.
    double growth = 0.;
    for (size_t c = 0; c < trial.state().cells.size(); ++c)
    {
        const auto z = coupled.mesh->cell_centroid(static_cast<LO>(c)).z;
        if (!(z > .04 && z < .06))
            continue;
        const auto& stock = *trial.eqmom_source_receipt()->cells[c][vapor];
        const double n = stock.predecessor.population.number;
        if (n == 0. || coupled.onset_pressures.empty())
            continue;
        const double pressure = coupled.onset_pressures.back();
        const double k = 1000. * std::exp(-.015 * (pressure - Column::pressure));
        const double capacity = 1.5 * Column::nucleus_mass * n / Column::molar_mass - stock.predecessor.moles[1];
        growth -= capacity * std::expm1(-k * Column::interval);
    }
    near(after.gas_moles - before.gas_moles, total(*coupled.mesh, growth), after.gas_moles - before.gas_moles);
    const auto conservation = coupled.flow->options().conservation_relative_tolerance;
    near(after.dissolved_moles + after.gas_moles, before.dissolved_moles + before.gas_moles, before.dissolved_moles,
        conservation);
    near(after.energy - before.energy, Column::cooling + stats.flow.pressure_work, before.energy, conservation);
    near(stats.vented_surface->geometry_elevation, reference.diagnostics().vented_surface->geometry_elevation,
        Column::depth);
    near(after.gas_moles, nested.inventory(reference.state()).gas_moles, after.gas_moles, 5.e-5);
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardPressureTriggeredNucleationClosesVolumeAndRestarts)
{
    using Column = NucleatingColumn;
    NucleatingColumn reference(HeightCoupling::Nested);
    NucleatingColumn coupled(HeightCoupling::CoupledPicard);
    for (auto* column : {&reference, &coupled})
    {
        const auto lead = column->controller->advance(Column::interval);
        EXPECT_EQ(lead.population_births[vapor], 0.);
        EXPECT_EQ(lead.vented_surface->geometry_elevation, Column::depth);
        EXPECT_EQ(column->flow->state().time, Column::interval);
    }

    const auto nested = reference.controller->preview(Column::interval);
    const auto checkpoint = coupled.controller->serialize_coupled_restart();
    EXPECT_NO_THROW((void) coupled_restart_test::decode_envelope(checkpoint));
    const auto before = coupled.inventory(coupled.flow->state());
    const auto epoch = coupled.mesh->geometry_epoch();
    const auto trial = coupled.controller->preview(Column::interval);
    check_coupled_height_work(trial, Column::corrector_budget);
    EXPECT_EQ(coupled.controller->serialize_coupled_restart(), checkpoint);
    EXPECT_EQ(coupled.mesh->geometry_epoch(), epoch);
    const bool started_inactive =
        !coupled.onset_pressures.empty() && coupled.onset_pressures.front() >= Column::birth_pressure;
    EXPECT_EQ(total(*coupled.mesh, int(started_inactive)), 1);
    EXPECT_GT(total(*coupled.mesh, int(std::ranges::any_of(
                                       coupled.onset_pressures, [](double p) { return p < Column::birth_pressure; }))),
        0);

    const auto& diagnostics = trial.diagnostics();
    const auto& result = *diagnostics.vented_surface;
    const auto& volume = *diagnostics.flow.vented_surface;
    const auto& options = coupled.flow->options();
    const auto& surface = coupled.surface;
    const double continuity_limit = options.continuity_tolerance * std::max(1., volume.physical_continuity_scale);
    EXPECT_EQ(result.surface.headspace.pressure, Column::pressure);
    EXPECT_LE(std::abs(volume.top_pressure_residual_pa),
        surface.coupling.absolute_tolerance + surface.coupling.relative_tolerance * Column::pressure);
    EXPECT_LE(
        std::abs(volume.volume_residual_m3), surface.coupling.volume_absolute_tolerance +
                                                 surface.coupling.volume_relative_tolerance * volume.mesh_volume_m3);
    EXPECT_LE(std::abs(result.geometry_elevation - result.surface.pool_level),
        surface.level_absolute_tolerance + surface.level_relative_tolerance * Column::depth);
    EXPECT_LE(diagnostics.flow.maximum_occupancy_error, options.volume_relative_tolerance);
    EXPECT_LE(volume.compatible_continuity_residual, continuity_limit);
    EXPECT_LE(diagnostics.flow.maximum_continuity_residual, continuity_limit);
    EXPECT_LE(diagnostics.flow.maximum_event_residual, 1.);
    EXPECT_LE(diagnostics.flow.maximum_source_residual, 1.);
    EXPECT_LE(diagnostics.flow.maximum_thermal_residual, 1.);

    double swept_cap_volume = 0.;
    for (const auto face : coupled.flow->volume_flux().owned_face_ids())
        if (is_cap(*coupled.mesh, face))
        {
            const auto& flux = trial.owned_phase_transport()[coupled.flow->volume_flux().owned_row(face)];
            EXPECT_EQ(flux.carrier_volume_flux, flux.mesh_volume_flux);
            swept_cap_volume += flux.mesh_volume_flux * Column::interval;
        }
    near(total(*coupled.mesh, swept_cap_volume), Column::area * (result.geometry_elevation - Column::depth),
        Column::area * Column::depth, 1e-12);

    const auto after = coupled.inventory(trial.state());
    const auto& escaped = diagnostics.flow.eqmom_escape[vapor].value();
    EXPECT_EQ(escaped.mass_kg, 0.);
    EXPECT_EQ(receiver_amount(result.surface), 0.);
    EXPECT_EQ(before.count, 0.);
    EXPECT_EQ(before.gas_moles, 0.);
    ASSERT_GT(after.count, 0.);
    const auto& pressures = coupled.onset_pressures;
    const double expected_births =
        pressures.empty() || pressures.back() >= Column::birth_pressure
            ? 0.
            : -Column::interval * Column::maximum_birth_rate *
                  std::expm1((pressures.back() - Column::birth_pressure) / Column::birth_width);
    near(after.count, total(*coupled.mesh, expected_births), after.count);
    near(after.count, diagnostics.population_births[vapor], after.count);
    const double nucleated_mass = after.count * Column::nucleus_mass;
    near(after.gas_moles * Column::molar_mass, nucleated_mass, nucleated_mass);
    near(before.dissolved_moles - after.dissolved_moles, after.gas_moles, after.gas_moles);
    near(after.dissolved_moles + after.gas_moles, before.dissolved_moles, before.dissolved_moles);
    near(after.solvent_moles, before.solvent_moles, before.solvent_moles);
    near(after.energy - before.energy, Column::cooling + diagnostics.flow.pressure_work, Column::cooling);
    EXPECT_EQ(diagnostics.external_heat, Column::cooling);
    const auto expected = reference.inventory(nested.state());
    near(result.geometry_elevation, nested.diagnostics().vented_surface->geometry_elevation, Column::depth);
    near(after.gas_moles, expected.gas_moles, expected.gas_moles, 5e-5);

    coupled.controller->commit(trial);
    EXPECT_EQ(coupled.flow->state().time, 2 * Column::interval);
    NucleatingColumn resumed(HeightCoupling::CoupledPicard);
    resumed.controller->restore_coupled_restart(checkpoint);
    (void) resumed.controller->advance(Column::interval);
    using coupled_restart_test::canonical_v14_body;
    EXPECT_EQ(canonical_v14_body(resumed.controller->serialize_coupled_restart()),
        canonical_v14_body(coupled.controller->serialize_coupled_restart()));
}

void check_same(const Flow::State& a, const Flow::State& b, bool revision = true)
{
    EXPECT_EQ(a.time, b.time);
    EXPECT_EQ(a.thermodynamic_pressure, b.thermodynamic_pressure);
    if (revision)
        EXPECT_EQ(a.revision, b.revision);
    ASSERT_EQ(a.cells.size(), b.cells.size());
    for (std::size_t c = 0; c < a.cells.size(); ++c)
    {
        const auto& x = a.cells[c];
        const auto& y = b.cells[c];
        EXPECT_EQ(x.velocity, y.velocity);
        EXPECT_EQ(x.mechanical_pressure, y.mechanical_pressure);
        EXPECT_EQ(x.phase_numbers, y.phase_numbers);
        EXPECT_EQ(x.eqmom_shape, y.eqmom_shape);
        EXPECT_EQ(x.eqmom_kinetic_drift_momentum, y.eqmom_kinetic_drift_momentum);
        for (std::size_t j = 0; j < x.phases.size(); ++j)
        {
            EXPECT_EQ(x.phases[j].moles, y.phases[j].moles);
            EXPECT_EQ(x.phases[j].internal_energy, y.phases[j].internal_energy);
            EXPECT_EQ(x.phases[j].temperature, y.phases[j].temperature);
            EXPECT_EQ(x.phases[j].absolute_pressure, y.phases[j].absolute_pressure);
        }
    }
}

TEST_F(LowMachVentedSurfaceEscape, InvalidCapAndIncompatibleEscapeRejectCollectively)
{
    Vessel v({0., 1., 2.}, {0., 1., 2.}, true, {.slip = speed, .scheme = Scheme::KineticEuler});
    v.initialize();
    const auto origin = v.flow->state();
    const auto geometry = cell_volumes(*v.mesh);
    const auto flux = accepted_flux(*v.flow);
    const auto epoch = v.mesh->geometry_epoch();
    const auto rejects = [&](ReactingMixtureOptions options)
    {
        EXPECT_THROW({ Coupler rejected(v.flow, std::move(options)); }, std::exception);
        check_same(v.flow->state(), origin);
        EXPECT_EQ(cell_volumes(*v.mesh), geometry);
        EXPECT_EQ(v.mesh->geometry_epoch(), epoch);
        EXPECT_EQ(accepted_flux(*v.flow), flux);
    };
    for (const auto* name : {"absent", "zmin", "xmax"})
    {
        SCOPED_TRACE(name);
        auto invalid = v.surface(true);
        invalid.top_boundary = name;
        rejects(v.reacting(std::move(invalid)));
    }
    {
        using namespace Meshes;
        const auto topology = std::make_shared<const RectilinearTopology>(std::make_shared<const OrthoMeshTopo>(
            1, 1, 2, false, false, false, OrthoMeshTopo::BoundaryNames{"xmin", "xmax", "ymin", "ymax", "zmin", cap}));
        const auto block = [&](std::string name, ArrReal x)
        {
            return CartesianRegion(std::move(name), topology,
                std::make_shared<const RectilinearGeometry>(Vec3D<ArrReal>{std::move(x), {0., 1.}, {0., 1., 2.}}));
        };
        auto geometry = std::make_shared<MultiRegionMesh>(
            std::vector<MultiRegionMesh::Region>{block("left", {0., 1.}), block("right", {1., 2.})},
            std::vector<MultiRegionMesh::Interface>{StructuredPatchInterface{{0, 1}, {1, 0}}});
        auto mesh =
            std::make_shared<Flow::Mesh>(geometry, Flow::Mesh::DistributionOptions{.allow_empty_partitions = true});
        Vessel partial({0., 1., 2.}, {0., 1., 2.}, true, {}, std::move(mesh));
        partial.initialize();
        const auto saved = partial.flow->state();
        const auto old_epoch = partial.mesh->geometry_epoch();
        auto invalid = partial.surface(false);
        invalid.top_boundary = "left/zmax";
        try
        {
            Coupler rejected(partial.flow, partial.reacting(std::move(invalid)));
            ADD_FAILURE() << "A named patch covering half the upper cap was admitted.";
        }
        catch (const std::exception& error)
        {
            const std::string message = error.what();
            EXPECT_TRUE(message.contains("must be the complete outward upper cap") ||
                        message.contains("EQMOM planar escape cap failed on another rank"))
                << message;
        }
        check_same(partial.flow->state(), saved);
        EXPECT_EQ(partial.mesh->geometry_epoch(), old_epoch);
    }
    {
        auto invalid = v.surface(true);
        invalid.vessel.cross_section_area *= .5;
        rejects(v.reacting(std::move(invalid)));
    }
    {
        auto invalid = v.surface(true);
        invalid.ambient_pressure = 0.;
        rejects(v.reacting(std::move(invalid)));
    }
    {
        auto conflicting = v.reacting(v.surface(true));
        conflicting.planar_motion = std::make_shared<const MixturePlanarMotionProvider>(MixturePlanarMotionProvider{
            v.mesh, {}, "conflicting prescribed cap", 1, [](double, double) { return 2.; }});
        rejects(std::move(conflicting));
    }
    for (const bool capillary : {false, true})
    {
        SCOPED_TRACE(capillary);
        Vessel unsupported({0., 1., 2.}, {0., 1.}, false,
            {.slip = speed,
                .capillary = capillary,
                .scheme = capillary ? Scheme::KineticEuler : Scheme::NativeImplicit});
        unsupported.initialize();
        const auto saved = unsupported.flow->state();
        const auto old_epoch = unsupported.mesh->geometry_epoch();
        const auto invalid = unsupported.reacting(unsupported.surface(true));
        EXPECT_THROW({ Coupler rejected(unsupported.flow, invalid); }, std::exception);
        check_same(unsupported.flow->state(), saved);
        EXPECT_EQ(unsupported.mesh->geometry_epoch(), old_epoch);
    }
}

void check_same_surface(const MixtureVentedSurfaceDiagnostics& a, const MixtureVentedSurfaceDiagnostics& b)
{
    EXPECT_EQ(a.geometry_elevation, b.geometry_elevation);
    EXPECT_EQ(a.surface.time, b.surface.time);
    EXPECT_EQ(a.surface.pool_level, b.surface.pool_level);
    EXPECT_EQ(a.surface.clear_level, b.surface.clear_level);
    EXPECT_EQ(a.surface.headspace.pressure, b.surface.headspace.pressure);
    EXPECT_EQ(a.surface.submerged_gas_moles, b.surface.submerged_gas_moles);
    EXPECT_EQ(a.surface.escaped_gas_moles_this_step, b.surface.escaped_gas_moles_this_step);
    EXPECT_EQ(a.surface.vented_gas_moles, b.surface.vented_gas_moles);
    ASSERT_EQ(a.receiver.size(), b.receiver.size());
    for (std::size_t family = 0; family < a.receiver.size(); ++family)
    {
        const auto& x = a.receiver[family];
        const auto& y = b.receiver[family];
        ASSERT_EQ(x.has_value(), y.has_value());
        if (x)
        {
            EXPECT_EQ(x->count, y->count);
            EXPECT_EQ(x->moments.moments, y->moments.moments);
            EXPECT_EQ(x->species_moles, y->species_moles);
            EXPECT_EQ(x->internal_energy_J, y->internal_energy_J);
            EXPECT_EQ(x->material_volume_m3, y->material_volume_m3);
            EXPECT_EQ(x->physical_momentum, y->physical_momentum);
            EXPECT_EQ(x->drift_momentum, y->drift_momentum);
            EXPECT_EQ(x->boundary_pressure_work_J, y->boundary_pressure_work_J);
            EXPECT_EQ(x->exported_enthalpy_J, y->exported_enthalpy_J);
        }
    }
}

TEST_F(LowMachVentedSurfaceEscape, CoupledPicardRetainsPreviewAfterRankLocalFailure)
{
    Vessel v({0., 1.}, {0., 1.}, false,
        {.expansion = 1. / 64., .compressibility = 1. / 128., .slip = speed, .scheme = Scheme::KineticEuler});
    v.initialize();
    const auto& comm = *v.mesh->owned_cell_map()->getComm();
    auto surface = v.surface(true);
    surface.height_coupling = HeightCoupling::CoupledPicard;
    surface.collect_height_timings = true;
    bool reject_source = false, reject_receiver = false;
    int source_failures = 0, receiver_failures = 0;
    surface.validate_preview = [&](const MixtureVentedSurfaceDiagnostics& candidate)
    {
        EXPECT_GT(receiver_amount(candidate.surface), 0.);
        if (reject_receiver && comm.getRank() == comm.getSize() - 1)
        {
            ++receiver_failures;
            throw std::runtime_error("Injected rank-local rejection of the receiver candidate");
        }
    };
    constexpr double heat = -.5;
    auto options = v.reacting(surface, heat);
    options.source = [&](const CoupledReactionContext& context, double)
    {
        if (reject_source && context.reaction.environment.bulkVolume != v.area * v.height)
        {
            ++source_failures;
            throw std::runtime_error("Injected rejection of the source on a moved height");
        }
        ReactionSourceInput source;
        source.heat.integratedEnergy = heat;
        return source;
    };
    const int corrector_limit = std::min(v.options.maximum_correctors, options.maximum_correctors);
    Coupler controller(v.flow, std::move(options));
    const auto accepted = v.flow->state();
    const auto before = inventory(v, accepted);
    const auto old_surface = *controller.diagnostics().vented_surface;
    const auto old_volumes = cell_volumes(*v.mesh);
    const auto old_flux = accepted_flux(*v.flow);
    const auto old_epoch = v.mesh->geometry_epoch();
    const auto unchanged = [&]
    {
        check_same(v.flow->state(), accepted);
        check_same_surface(*controller.diagnostics().vented_surface, old_surface);
        EXPECT_EQ(cell_volumes(*v.mesh), old_volumes);
        EXPECT_EQ(accepted_flux(*v.flow), old_flux);
        EXPECT_EQ(v.mesh->geometry_epoch(), old_epoch);
    };

    const auto retained = controller.preview(dt);
    check_surface(v, retained);
    check_coupled_height_work(retained, corrector_limit);
    const auto& diagnostics = retained.diagnostics();
    const auto& candidate = *diagnostics.vented_surface;
    ASSERT_TRUE(diagnostics.flow.eqmom_escape.at(vapor));
    const auto& escaped = *diagnostics.flow.eqmom_escape[vapor];
    const double escape_fraction = speed * dt / v.height;
    near(escaped.count, seeded_count * escape_fraction, seeded_count * escape_fraction);
    near(receiver_amount(candidate.surface), seeded_kg * escape_fraction, seeded_kg * escape_fraction);
    check_open_budget(before, inventory(v, retained.state()), diagnostics, &escaped);
    unchanged();

    reject_source = true;
    EXPECT_THROW((void) controller.preview(dt), std::exception);
    reject_source = false;
    EXPECT_EQ(total(*v.mesh, source_failures), 1);
    unchanged();

    reject_receiver = true;
    EXPECT_THROW((void) controller.preview(dt), std::exception);
    reject_receiver = false;
    EXPECT_EQ(total(*v.mesh, receiver_failures), 1);
    unchanged();

    const auto repeated = controller.preview(dt);
    check_same(repeated.state(), retained.state());
    check_same_surface(*repeated.diagnostics().vented_surface, candidate);
    unchanged();
    controller.commit(retained);
    check_same(v.flow->state(), retained.state(), false);
    check_same_surface(*controller.diagnostics().vented_surface, candidate);
    EXPECT_EQ(cell_volumes(*v.mesh), retained.transport_snapshot().new_control_volumes);
    EXPECT_THROW(controller.commit(repeated), std::exception);
    check_same_surface(*controller.diagnostics().vented_surface, candidate);
}

TEST_F(LowMachVentedSurfaceEscape, RetainedPreviewSurvivesRankLocalFailureAfterReceiverPreview)
{
    for (const bool split_cap : {true, false})
    {
        SCOPED_TRACE(split_cap);
        const ArrReal x = split_cap ? ArrReal{0., 1., 2.} : ArrReal{0., 1.};
        const Configuration mode{.slip = speed, .scheme = Scheme::KineticEuler};
        Vessel v({0., 1., 2.}, x, split_cap, mode);
        Vessel control({0., 1., 2.}, x, split_cap, mode);
        v.initialize();
        control.initialize();
        const auto& comm = *v.mesh->owned_cell_map()->getComm();
        const int local_cap =
            std::ranges::any_of(v.flow->volume_flux().owned_face_ids(), [&](LO f) { return is_cap(*v.mesh, f); });
        const int cap_owners = total(*v.mesh, local_cap);
        const int empty_owners = total(*v.mesh, static_cast<int>(v.mesh->num_owned_cells() == 0));
        const int occupied_without_cap = total(*v.mesh, static_cast<int>(v.mesh->num_owned_cells() != 0 && !local_cap));
        if (ranks() == 4)
        {
            EXPECT_EQ(cap_owners, split_cap ? 2 : 1);
            EXPECT_EQ(empty_owners, split_cap ? 0 : 2);
            EXPECT_EQ(occupied_without_cap, split_cap ? 2 : 1);
        }
        RecordProperty(split_cap ? "split_cap_owners" : "empty_partition_cap_owners", cap_owners);
        RecordProperty(split_cap ? "split_cap_empty_owners" : "empty_partition_owners", empty_owners);
        bool reject = false;
        int failures = 0;
        auto surface = v.surface(true);
        surface.validate_preview = [&](const MixtureVentedSurfaceDiagnostics& candidate)
        {
            EXPECT_GT(receiver_amount(candidate.surface), 0.);
            if (reject && comm.getRank() == comm.getSize() - 1)
            {
                ++failures;
                throw std::runtime_error("Injected local rejection after immutable vent receiver preview");
            }
        };
        Coupler tested(v.flow, v.reacting(std::move(surface)));
        Coupler uninterrupted(control.flow, control.reacting(control.surface(true)));
        const auto old_flow = v.flow->state();
        const auto old_surface = *tested.diagnostics().vented_surface;
        const auto old_flux = accepted_flux(*v.flow);
        const auto old_volumes = cell_volumes(*v.mesh);
        const auto old_epoch = v.mesh->geometry_epoch();
        const auto initial_checkpoint = tested.checkpoint();
        const auto retained = tested.preview(dt);
        const auto unchanged = [&]
        {
            check_same(v.flow->state(), old_flow);
            check_same_surface(*tested.diagnostics().vented_surface, old_surface);
            EXPECT_EQ(v.mesh->geometry_epoch(), old_epoch);
            EXPECT_EQ(cell_volumes(*v.mesh), old_volumes);
            EXPECT_EQ(accepted_flux(*v.flow), old_flux);
        };
        unchanged();
        reject = true;
        EXPECT_THROW((void) tested.preview(dt), std::exception);
        EXPECT_EQ(total(*v.mesh, failures), 1);
        unchanged();
        uninterrupted.commit(uninterrupted.preview(dt));
        tested.commit(retained);
        const auto exact = [&]
        {
            check_same(v.flow->state(), control.flow->state(), false);
            check_same_surface(*tested.diagnostics().vented_surface, *uninterrupted.diagnostics().vented_surface);
            EXPECT_EQ(cell_volumes(*v.mesh), cell_volumes(*control.mesh));
            EXPECT_EQ(accepted_flux(*v.flow), accepted_flux(*control.flow));
        };
        exact();
        const auto next_checkpoint = tested.checkpoint();
        reject = false;
        uninterrupted.commit(uninterrupted.preview(dt));
        tested.commit(tested.preview(dt));
        exact();
        tested.restore(next_checkpoint);
        tested.commit(tested.preview(dt));
        exact();
        tested.restore(initial_checkpoint);
        check_same(v.flow->state(), old_flow, false);
        check_same_surface(*tested.diagnostics().vented_surface, old_surface);
        EXPECT_EQ(cell_volumes(*v.mesh), old_volumes);
        EXPECT_EQ(accepted_flux(*v.flow), old_flux);
    }
}
} // namespace
} // namespace SimpleFluid::Reacting
