#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "solvers/LowMachQbmmAlgebraicSlip.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <gtest/gtest.h>
#include <numbers>
#include <numeric>
#include <string_view>

namespace
{
using namespace SimpleFluid;
namespace R = Reacting;
using Flow = R::LowMachMixtureSolver;
using Coupler = R::ReactingMixtureCoupler;
using LO = Flow::Pack::local_ordinal_type;
using Method = R::QbmmModelOptions::FamilyTransport;
using Limiter = R::QbmmModelOptions::LinearSlopeLimiter;
using Drag = R::AlgebraicBubbleSlipModel;
using Phase = R::SpeciesPhase;

const auto environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);
constexpr double pressure = 100000., temperature = 300., gas_constant = 8.31446261815324;
constexpr double liquid_density = 998., molar_mass = .03, gas_cv = 20., tension = .072, gravity = 9.81;
constexpr double gas_density = pressure * molar_mass / (gas_constant * temperature);
constexpr double wall_speed = .015625, dt = .001, mass_scale = 1e-9, speed_scale = .5;
constexpr double algebraic_tolerance = 2e-12, iterative_tolerance = 2e-10;
constexpr double rz_exponent = 4.5;
constexpr R::SpeciesId species = 47;
constexpr Flow::Vector acceleration{0., 0., -gravity};
constexpr std::size_t layers = 4, dispersed = 1;
constexpr double cell_volume = 1. / layers;
constexpr std::array radii{.00050, .00055}, volume_shares{.55, .45};

enum class Hindrance
{
    Off,
    Relative,
    Direct
};

struct Case
{
    Drag drag = Drag::Tomiyama1998Pure;
    Hindrance hindrance = Hindrance::Off;
    Method method = Method::KineticEuler;
    Limiter limiter = Limiter::RealizabilityOnly;
    double alpha = .04, piston_speed = wall_speed;
    bool forced = false;
    std::uint64_t law_revision = 1;
};

constexpr double sphere_volume(double radius)
{
    return 4. * std::numbers::pi * radius * radius * radius / 3.;
}

constexpr double atom_mass(std::size_t atom)
{
    return gas_density * sphere_volume(radii[atom]);
}

double viscosity(Drag drag)
{
    return drag == Drag::Stokes ? .03 : .001;
}

double hindrance_factor(Hindrance mode, double alpha)
{
    if (mode == Hindrance::Off)
        return 1.;
    return std::pow(1. - alpha, mode == Hindrance::Relative ? rz_exponent - 1. : rz_exponent);
}

bool needs_tension(Drag drag)
{
    return drag != Drag::Stokes && drag != Drag::SchillerNaumann;
}

double drag_oracle(Drag drag, double radius, double rho_g)
{
    const double diameter = 2. * radius, mu = viscosity(drag);
    if (drag == Drag::Stokes)
        return gravity * (liquid_density - rho_g) * diameter * diameter / (18. * mu);

    // Solve force balance in velocity space using dimensional buoyancy and drag.
    const double cross_section = std::numbers::pi * radius * radius;
    const double buoyancy = gravity * (liquid_density - rho_g) * sphere_volume(radius);
    const double eo = gravity * (liquid_density - rho_g) * diameter * diameter / tension;
    double low = 0., high = 1.;
    for (int i = 0; i < 56; ++i)
    {
        const double u = std::midpoint(low, high);
        const double re = liquid_density * u * diameter / mu;
        const double correction = 1. + .15 * std::pow(re, .687);
        double cd = std::max(24. * correction / re, .44);
        if (needs_tension(drag))
        {
            double spherical = 24. * correction / re;
            if (drag == Drag::Tomiyama1998Pure)
                spherical = std::min(16. * correction / re, 48. / re);
            else if (drag == Drag::Tomiyama1998SlightlyContaminated)
                spherical = std::min(spherical, 72. / re);
            cd = std::max(spherical, 8. * eo / (3. * (eo + 4.)));
        }
        if (.5 * liquid_density * cross_section * cd * u * u < buoyancy)
            low = u;
        else
            high = u;
    }
    return std::midpoint(low, high);
}

void near(double actual, double expected, double scale, double relative = algebraic_tolerance)
{
    EXPECT_NEAR(actual, expected, relative * std::abs(scale));
}

std::size_t layer(double z)
{
    return static_cast<std::size_t>(z * layers);
}

struct Vessel
{
    Case spec;
    SP<Flow::Mesh> mesh;
    SP<Flow> flow;
    std::unique_ptr<Flow::PlanarMotion> motion;
    std::unique_ptr<Coupler> controller;
    std::size_t law_calls = 0, target_calls = 0;

    explicit Vessel(Case setup) : spec(setup)
    {
        const auto ranks = std::size_t(Tpetra::getDefaultComm()->getSize());
        if (const auto* expected = std::getenv("SIMPLEFLUID_QMOM_PLANAR_ALGEBRAIC_RANKS"))
            EXPECT_EQ(ranks, std::stoul(expected));
        testing::Test::RecordProperty("mpi_ranks", static_cast<int>(ranks));

        const std::size_t across = ranks % 2 == 0 ? 2 : 1;
        const auto axial = ranks / across;
        mesh = std::make_shared<Flow::Mesh>(std::make_shared<Flow::Mesh::Cartesian>(Vec3D<ArrReal>{
                                                ArrReal{0., 1.}, ArrReal{0., 1.}, ArrReal{0., .25, .50, .75, 1.}}),
            Flow::Mesh::DistributionOptions{
                .allow_empty_partitions = true, .orthogonal_partitions = std::array<std::size_t, 3>{across, 1, axial}});
        const auto owners = sum(std::size_t(mesh->num_owned_cells() > 0));
        EXPECT_EQ(owners, std::min(layers, axial));
        EXPECT_EQ(sum(mesh->num_owned_cells()), layers);
        testing::Test::RecordProperty("empty_mpi_ranks", static_cast<int>(ranks - owners));

        const auto catalog = std::make_shared<const R::SpeciesCatalog>(std::vector<R::SpeciesDefinition>{
            {species, "piston material", molar_mass, {{"X", 1}}, {Phase::Liquid, Phase::Dispersed}}});
        constexpr R::ThermodynamicBounds bounds{250., 400., 60000., 150000.};
        const auto liquid = R::make_linear_compressible_mixture_liquid(catalog, bounds,
            [](auto) { return R::LinearCompressibleMixtureLiquid{temperature, pressure, liquid_density, 4000.}; });
        const auto gas = R::make_ideal_gas_mixture(catalog, {{gas_cv, temperature, gas_cv * temperature}}, bounds);
        R::AlgebraicQbmmLiquidProperties liquid_properties{.mu_l = viscosity(spec.drag)};
        if (needs_tension(spec.drag))
            liquid_properties.sigma = tension;
        const R::AlgebraicSlipOptions slip{.model = spec.drag,
            .gravity_m_per_s2 = acceleration,
            .richardson_zaki = {.enabled = spec.hindrance != Hindrance::Off,
                .mode = spec.hindrance == Hindrance::Direct ? R::RichardsonZakiMode::DirectExponent
                                                            : R::RichardsonZakiMode::RelativeVelocity,
                .constant_exponent = rz_exponent},
            .relative_tolerance = 1e-12};
        Flow::Options options;
        options.minimum_pressure = bounds.minimum_pressure;
        options.maximum_pressure = bounds.maximum_pressure;
        options.linear.preconditioner = LinearPreconditioner::None;
        options.linear.tolerance = 1e-12;
        options.phase_roles = {{Flow::PhaseRole::BulkLiquid, "carrier"}, {Flow::PhaseRole::DispersedGas, "bubbles"}};
        options.qbmm_eos_law_identities = {R::ThermalLawIdentity{"piston liquid", 1, catalog->fingerprint()},
            R::ThermalLawIdentity{"piston gas", 1, catalog->fingerprint()}};
        options.qbmm_model.family_transport = spec.method;
        options.qbmm_model.linear_slope_limiter = spec.limiter;
        R::QbmmClosureVersions versions;
        if (kinetic())
        {
            options.qbmm_model.velocity = R::QbmmModelOptions::Velocity::NodeDependentSlip;
            const auto law = R::make_algebraic_qbmm_node_slip_law(
                catalog, liquid_properties, slip, law_identity(), spec.law_revision, spec.forced);
            const auto observed = std::make_shared<const R::QbmmNodeSlipLaw>(R::QbmmNodeSlipLaw{law->metadata,
                [this, law](const R::QbmmNodeSlipInput& input)
                {
                    ++law_calls;
                    const auto velocity = law->evaluate(input);
                    check_node(input, velocity);
                    return velocity;
                },
                law->required_body_acceleration_m_per_s2});
            versions.laws.push_back(observed->metadata);
            options.qbmm_node_slip_laws = {nullptr, observed};
        }
        else
            options.qbmm_model.velocity = R::QbmmModelOptions::Velocity::SuppliedPhaseSlip;

        options.qbmm_families = {
            nullptr, std::make_shared<const R::QbmmPopulationSchema>(catalog, catalog->fingerprint(), "bubbles",
                         options.phase_roles[dispersed], mass_scale, std::vector<R::QbmmMassFraction>{{species, 1.}},
                         std::move(versions))};
        Flow::State state;
        state.thermodynamic_pressure = pressure;
        state.qbmm_families = {std::nullopt, Flow::qbmm_family_stamp(*options.qbmm_families[dispersed])};
        for (std::size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            const auto id = static_cast<LO>(c);
            const double z = mesh->cell_centroid(id).z, v = mesh->cell_volume(id);
            const double p = pressure + (spec.forced ? liquid_density * (1. - spec.alpha) * gravity * (.5 - z) : 0.);
            R::QbmmMomentBlock moments{};
            double gas_volume = 0.;
            for (std::size_t atom = 0; atom < radii.size(); ++atom)
            {
                const double count = count_density(atom) * v;
                gas_volume += count * sphere_volume(radii[atom]) * pressure / p;
                for (std::size_t k = 0; k < moments.size(); ++k)
                    moments[k] += count * std::pow(atom_mass(atom) / mass_scale, k);
            }
            const double gas_moles = moments[1] * mass_scale / molar_mass;
            auto& cell = state.cells.emplace_back();
            cell.velocity.z = spec.piston_speed * z;
            cell.mechanical_pressure = p - pressure;
            cell.phases = {{liquid, {(v - gas_volume) * liquid_density / molar_mass}, p, 0., temperature},
                {gas, {gas_moles}, p, gas_moles * gas_cv * temperature, temperature}};
            cell.phase_numbers = {std::nullopt, moments[0]};
            cell.qbmm_shape = {std::nullopt, R::QbmmShapeState{moments[2], moments[3]}};
        }
        if (!kinetic())
        {
            const auto drift =
                R::populate_algebraic_qbmm_family_drift(*mesh, state, dispersed, options, liquid_properties, slip,
                    R::AlgebraicFamilyRadiusMode::VolumeMean, R::AlgebraicWallPolicy::ZeroNormalAtImpermeableWalls);
            check_family_drift(state, drift);
        }
        flow = std::make_shared<Flow>(mesh, std::vector{liquid, gas}, options);
        flow->initialize(std::move(state));

        const PlanarALEMeshMotionOptions motion_options{.maximum_level_change = .01};
        if (spec.forced)
        {
            R::ReactingMixtureOptions controls;
            controls.mechanism = std::make_shared<const R::ReactionMechanism>(
                catalog, std::vector<R::ReactionDefinition>{}, gas->energy_convention());
            controls.phases = {{Phase::Liquid, {}, {}}, {Phase::Dispersed, "bubbles", {}}};
            controls.source_identity = "inert algebraic-slip piston";
            controls.body_acceleration = acceleration;
            controls.planar_motion =
                std::make_shared<const R::MixturePlanarMotionProvider>(R::MixturePlanarMotionProvider{mesh,
                    motion_options, "algebraic piston target", 1, [this](double time, double step)
                    {
                        ++target_calls;
                        return height(time + step);
                    }});
            controller = std::make_unique<Coupler>(flow, controls);
        }
        else
            motion = std::make_unique<Flow::PlanarMotion>(mesh, motion_options);
    }

    std::string law_identity() const
    {
        return "piston algebraic slip " + std::to_string(static_cast<int>(spec.drag)) + " " +
               std::to_string(static_cast<int>(spec.hindrance));
    }

    bool kinetic() const { return spec.method == Method::KineticEuler; }
    double height(double time) const { return 1. + spec.piston_speed * time; }
    double count_density(std::size_t atom) const
    {
        return spec.alpha * volume_shares[atom] / sphere_volume(radii[atom]);
    }

    template<class T> T sum(T value) const
    {
        T reduced{};
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &value, &reduced);
        return reduced;
    }

    template<std::size_t n> std::array<double, n> sum(const std::array<double, n>& value) const
    {
        std::array<double, n> reduced{};
        Teuchos::reduceAll(
            *mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, int(n), value.data(), reduced.data());
        return reduced;
    }

    void check_node(const R::QbmmNodeSlipInput& input, const std::array<double, 3>& velocity) const
    {
        const double rho_g = input.absolute_pressure_pa * molar_mass / (gas_constant * input.temperature_K);
        const double radius = std::cbrt(input.mass_kg_per_bubble / sphere_volume(1.) / rho_g);
        const double alpha = input.phase_volume_m3 / input.bulk_volume_m3;
        const double terminal = drag_oracle(spec.drag, radius, rho_g);
        near(input.diameter_m, 2. * radius, 2. * radius);
        near(input.gas_volume_fraction, alpha, alpha);
        near(velocity[0], 0., terminal);
        near(velocity[1], 0., terminal);
        near(velocity[2], terminal * hindrance_factor(spec.hindrance, alpha), terminal, iterative_tolerance);
        EXPECT_EQ(input.body_acceleration_m_per_s2, spec.forced ? std::optional{acceleration} : std::nullopt);
        EXPECT_FALSE(input.capillary_node);
    }

    void check_family_drift(const Flow::State& state, const std::vector<R::AlgebraicSlipEvaluation>& drift) const
    {
        EXPECT_EQ(drift.size(), state.cells.size());
        const double density = count_density(0) + count_density(1);
        const double radius = std::cbrt(spec.alpha / (sphere_volume(1.) * density));
        const double terminal = drag_oracle(spec.drag, radius, gas_density);
        const double expected = terminal * hindrance_factor(spec.hindrance, spec.alpha);
        int moving = 0;
        for (std::size_t c = 0; c < drift.size(); ++c)
        {
            const auto j = layer(mesh->cell_centroid(static_cast<LO>(c)).z);
            const auto supplied = state.cells[c].drift_velocity[dispersed];
            const bool end = j == 0 || j + 1 == layers;
            near(drift[c].radius, radius, radius);
            near(drift[c].gas_volume_fraction, spec.alpha, spec.alpha);
            near(drift[c].terminal_speed, terminal, terminal, iterative_tolerance);
            near(drift[c].speed, expected, expected, iterative_tolerance);
            near(drift[c].eotvos, 0., 1.);
            near(drift[c].morton, 0., 1.);
            near(supplied.z, end ? 0. : expected, expected, iterative_tolerance);
            near(supplied.x, 0., expected);
            near(supplied.y, 0., expected);
            moving += supplied.z > .5 * expected;
        }
        EXPECT_EQ(sum(moving), 2);
    }

    Flow::QbmmReport report() const { return controller ? controller->qbmm_report() : flow->qbmm_report(); }

    std::vector<std::byte> archive() const
    {
        return controller ? controller->serialize_qbmm_restart()
                          : flow->serialize_qbmm_restart(*motion, "algebraic piston target", 1);
    }

    void restore(std::span<const std::byte> image)
    {
        if (controller)
            controller->restore_qbmm_restart(image);
        else
            flow->restore_qbmm_restart(image, *motion, "algebraic piston target", 1);
    }

    template<class Check> void step(Check&& check)
    {
        if (controller)
        {
            const auto trial = controller->preview(dt);
            check(trial.state(), trial.transport_snapshot(), trial.owned_phase_transport(),
                controller->qbmm_report(trial), trial.diagnostics().flow);
            controller->commit(trial);
        }
        else
        {
            const auto trial = flow->preview_ale(dt, *motion, height(flow->state().time + dt));
            check(trial.state(), trial.transport_snapshot(), trial.owned_phase_transport(), flow->qbmm_report(trial),
                trial.diagnostics());
            flow->commit_ale(trial, *motion);
        }
    }
};

std::array<double, 6> stocks(const Flow::State& state)
{
    std::array<double, 6> total{};
    for (const auto& cell : state.cells)
    {
        total[0] += cell.phases[0].moles[0];
        total[1] += cell.phases[dispersed].moles[0];
        total[2] += *cell.phase_numbers[dispersed];
        total[3] += cell.qbmm_shape[dispersed]->H2;
        total[4] += cell.qbmm_shape[dispersed]->H3;
        total[5] += cell.phases[0].internal_energy + cell.phases[dispersed].internal_energy;
    }
    return total;
}

std::array<double, layers * radii.size()> kinetic_slips(const Vessel& vessel, const Flow::QbmmIntervalReport& interval)
{
    std::array<double, layers * radii.size()> local{};
    std::size_t checked = 0;
    for (const auto& receipt : interval.local_kinetic_law_receipts)
    {
        EXPECT_EQ(receipt.substep, 0);
        EXPECT_EQ(receipt.phase, dispersed);
        EXPECT_LT(receipt.atom, radii.size());
        if (receipt.atom >= radii.size())
            continue;
        near(receipt.duration, dt, dt);
        near(receipt.mass_kg_per_bubble, atom_mass(receipt.atom), atom_mass(receipt.atom), iterative_tolerance);
        for (std::size_t c = 0; c < vessel.mesh->num_owned_cells(); ++c)
        {
            const auto id = static_cast<LO>(c);
            if (vessel.mesh->cell_geometry_global_id(id) == receipt.geometry_cell_id)
            {
                const auto j = layer(vessel.mesh->cell_centroid(id).z);
                local[j * radii.size() + receipt.atom] = receipt.slip_velocity.z;
                ++checked;
            }
        }
    }
    EXPECT_EQ(vessel.sum(checked), layers * radii.size());
    const auto slips = vessel.sum(local);
    for (const double speed : slips)
        EXPECT_GT(speed, 0.);
    return slips;
}

double check_faces(
    const Vessel& vessel, std::span<const Flow::PhaseFaceTransport> faces, const Flow::QbmmIntervalReport* interval)
{
    const auto& mesh = *vessel.mesh;
    const auto& flux = vessel.flow->volume_flux();
    using Face = Flow::Traits::scalar_face_type;
    Face sweep(vessel.mesh, 0., "algebraic slip GCL");
    std::array<double, layers * radii.size()> slips{};
    if (vessel.kinetic() && interval)
        slips = kinetic_slips(vessel, *interval);
    const double density = vessel.count_density(0) + vessel.count_density(1);
    const double number_scale = speed_scale * density;
    // The motion provider supplies an absolute level rounded to binary64.
    const double level_change = vessel.height(dt) - 1.;
    double upward = 0.;
    int axial_interior = 0, axial_wall = 0;
    for (const auto face : flux.owned_face_ids())
    {
        const auto& receipt = faces[flux.owned_row(face)];
        const auto area_z = mesh.face_area_vector(face).z;
        const double reference_z = std::round(mesh.face_centroid(face).z * layers) / layers;
        near(receipt.mesh_volume_flux, level_change * reference_z * area_z / dt, wall_speed);
        sweep.set_owned_value(face, receipt.mesh_volume_flux);
        const auto& packet = receipt.qbmm_flux.at(dispersed);
        EXPECT_TRUE(packet);
        if (!packet)
            continue;
        if (mesh.is_geometry_exterior_face(face))
        {
            axial_wall += area_z != 0.;
            near(receipt.carrier_volume_flux, receipt.mesh_volume_flux, wall_speed);
            EXPECT_EQ(receipt.relative_phase_volume_flux[dispersed], 0.);
            EXPECT_EQ(packet->population_number_flux, 0.);
            EXPECT_EQ(packet->shape_flux.H2, 0.);
            EXPECT_EQ(packet->shape_flux.H3, 0.);
            for (const double species_flux : packet->species_molar_flux)
                EXPECT_EQ(species_flux, 0.);
            EXPECT_EQ(packet->derived_mass_flux, 0.);
            EXPECT_EQ(packet->material_volume_flux, 0.);
            EXPECT_EQ(packet->internal_energy_flux, 0.);
            if (packet->kinetic)
            {
                EXPECT_EQ(packet->kinetic->forward.integrated_count, 0.);
                EXPECT_EQ(packet->kinetic->backward.integrated_count, 0.);
            }
            continue;
        }

        ++axial_interior;
        EXPECT_GT(std::abs(area_z), 0.);
        upward += area_z * packet->population_number_flux / density;
        if (!vessel.kinetic())
            continue;

        EXPECT_TRUE(packet->kinetic);
        near(receipt.phase_volume_flux[dispersed], 0., speed_scale);
        near(receipt.relative_phase_volume_flux[dispersed], 0., speed_scale);
        if (!packet->kinetic || !interval)
            continue;

        const double carrier = receipt.carrier_volume_flux - receipt.mesh_volume_flux;
        const auto owner = mesh.owner_cell(face);
        for (const bool forward : {true, false})
        {
            const auto donor = forward ? owner : mesh.opposite_or_periodic_neighbor_cell(face, owner);
            const auto j = layer(mesh.cell_centroid(donor).z);
            const auto& direction = forward ? packet->kinetic->forward : packet->kinetic->backward;
            R::QbmmMomentBlock expected{};
            for (std::size_t atom = 0; atom < radii.size(); ++atom)
            {
                const double rate = carrier + area_z * slips[j * radii.size() + atom];
                const double count_rate =
                    vessel.count_density(atom) * (forward ? std::max(rate, 0.) : std::min(rate, 0.));
                for (std::size_t k = 0; k < expected.size(); ++k)
                    expected[k] += count_rate * std::pow(atom_mass(atom) / mass_scale, k);
            }
            for (std::size_t k = 0; k < expected.size(); ++k)
                near(direction.moment_flux[k], expected[k], number_scale, iterative_tolerance);
            near(direction.integrated_count, dt * expected[0], dt * number_scale, iterative_tolerance);
            const double mass_rate = expected[1] * mass_scale;
            near(direction.mass_flux, mass_rate, number_scale * mass_scale, iterative_tolerance);
            near(direction.species_molar_flux.at(0), mass_rate / molar_mass, number_scale * mass_scale / molar_mass,
                iterative_tolerance);
        }
    }
    EXPECT_EQ(vessel.sum(axial_interior), layers - 1);
    EXPECT_EQ(vessel.sum(axial_wall), 2);
    sweep.sync_ghosts();
    for (std::size_t c = 0; c < mesh.num_owned_cells(); ++c)
    {
        const auto cell = static_cast<LO>(c);
        double outgoing = 0.;
        for (const auto face : mesh.faces(cell))
            outgoing += (mesh.owner_cell(face) == cell ? 1. : -1.) * sweep.local_value(face);
        near(dt * outgoing, cell_volume * level_change, cell_volume);
    }
    return vessel.sum(upward) / (layers - 1);
}

double qualify(Vessel& vessel)
{
    const auto accepted = vessel.flow->state();
    const auto old = vessel.sum(stocks(accepted));
    const auto epoch = vessel.mesh->geometry_epoch();
    double upward = 0.;
    vessel.step(
        [&](const Flow::State& state, const Flow::TransportSnapshot& transport,
            std::span<const Flow::PhaseFaceTransport> faces, const Flow::QbmmReport& report,
            const Flow::Diagnostics& diagnostics)
        {
            if (vessel.spec.method != Method::NativeImplicit)
                EXPECT_EQ(vessel.mesh->geometry_epoch(), epoch);
            near(vessel.flow->state().time, 0., dt);
            near(state.time, dt, dt);
            EXPECT_EQ(transport.old_geometry_epoch, epoch);
            EXPECT_NE(transport.new_geometry_epoch, epoch);
            EXPECT_EQ(diagnostics.family_transport, vessel.spec.method);
            EXPECT_LE(diagnostics.maximum_continuity_residual,
                std::max(vessel.flow->options().continuity_tolerance,
                    8. * vessel.flow->options().linear.tolerance * diagnostics.pressure_linear_rhs_norm_floor));
            EXPECT_EQ(diagnostics.body_acceleration_m_per_s2,
                vessel.spec.forced ? std::optional{acceleration} : std::nullopt);
            if (vessel.spec.forced)
            {
                EXPECT_TRUE(diagnostics.impulse_parts);
                if (diagnostics.impulse_parts)
                {
                    const double body_impulse = -(old[0] + old[1]) * molar_mass * gravity * dt;
                    near(diagnostics.impulse_parts->body.z, body_impulse, body_impulse, iterative_tolerance);
                }
            }

            const auto now = vessel.sum(stocks(state));
            for (std::size_t i = 0; i < old.size() - 1; ++i)
                near(now[i], old[i], old[i], iterative_tolerance);
            near(now.back() - old.back(), diagnostics.pressure_work, old.back(), iterative_tolerance);
            EXPECT_LT(diagnostics.pressure_work * vessel.spec.piston_speed, 0.);

            EXPECT_EQ(report.cells.size(), state.cells.size());
            double local_work = 0.;
            for (std::size_t c = 0; c < state.cells.size(); ++c)
            {
                near(vessel.mesh->cell_volume(static_cast<LO>(c)), cell_volume, cell_volume);
                const auto& cell = state.cells[c];
                const auto& liquid = cell.phases[0];
                const auto& gas = cell.phases[dispersed];
                const auto& stock = transport.cells[c].phases;
                const auto& family = report.cells[c].families.at(dispersed).value();
                const double gas_volume = gas.moles[0] * gas_constant * gas.temperature / gas.absolute_pressure;
                const double liquid_volume = liquid.moles[0] * molar_mass / liquid_density;
                const double bulk_volume = cell_volume * vessel.height(dt);
                near(transport.old_control_volumes[c], cell_volume, cell_volume);
                near(transport.new_control_volumes[c], bulk_volume, cell_volume);
                near(report.cells[c].bulk_volume_m3, bulk_volume, cell_volume);
                near(gas_volume + liquid_volume, bulk_volume, bulk_volume,
                    vessel.flow->options().volume_relative_tolerance);
                near(family.phase_volume_m3, gas_volume, gas_volume);
                near(report.cells[c].gas_volume_fraction, gas_volume / bulk_volume, vessel.spec.alpha);
                EXPECT_EQ(family.quadrature.active_atoms, radii.size());
                EXPECT_FALSE(family.capillary);
                local_work += liquid.absolute_pressure * (stock[0].advected_material_volume - liquid_volume) +
                              gas.absolute_pressure * (stock[dispersed].advected_material_volume - gas_volume);
                if (vessel.kinetic())
                {
                    EXPECT_TRUE(family.kinetic_closure);
                    if (family.kinetic_closure)
                        for (std::size_t atom = 0; atom < radii.size(); ++atom)
                            EXPECT_GT(family.kinetic_closure->node_velocities[atom].z, 0.);
                }
                else
                {
                    const double initial = accepted.cells[c].drift_velocity[dispersed].z;
                    near(cell.drift_velocity[dispersed].z, initial, speed_scale);
                }
            }
            const double work = vessel.sum(local_work);
            near(diagnostics.pressure_work, work, pressure * wall_speed * dt, iterative_tolerance);
            if (vessel.kinetic())
            {
                EXPECT_EQ(diagnostics.kinetic_substeps, 1);
                EXPECT_GT(diagnostics.maximum_kinetic_cfl, 0.);
                EXPECT_LE(diagnostics.maximum_kinetic_cfl, vessel.flow->options().qbmm_model.kinetic_cfl);
            }
            else if (vessel.spec.method == Method::RealizableLinearSSPRK2)
            {
                EXPECT_EQ(report.linear_slope_limiter, vessel.spec.limiter);
                EXPECT_EQ(diagnostics.linear_substeps, 1);
                EXPECT_EQ(diagnostics.linear_stages, 2u);
            }

            EXPECT_TRUE(report.interval);
            const auto ranks = vessel.mesh->owned_cell_map()->getComm()->getSize();
            const auto* interval = vessel.sum(int(bool(report.interval))) == ranks ? &*report.interval : nullptr;
            upward = check_faces(vessel, faces, interval);
            EXPECT_GT(upward, 0.);
        });

    near(vessel.flow->state().time, dt, dt);
    EXPECT_NE(vessel.mesh->geometry_epoch(), epoch);
    EXPECT_EQ(vessel.law_calls > 0, vessel.kinetic() && vessel.mesh->num_owned_cells() > 0);
    const auto& flux = vessel.flow->volume_flux();
    double local_wall_flux = 0.;
    for (const auto face : flux.owned_face_ids())
        if (vessel.mesh->is_geometry_exterior_face(face))
            local_wall_flux += flux.owned_value(face);
    near(vessel.sum(local_wall_flux) * dt, vessel.height(dt) - 1., cell_volume);
    return upward;
}

void compare_restart(const Vessel& original, const Vessel& resumed)
{
    const auto& x = original.flow->state();
    const auto& y = resumed.flow->state();
    near(y.time, x.time, x.time);
    near(y.thermodynamic_pressure, x.thermodynamic_pressure, pressure);
    ASSERT_EQ(y.cells.size(), x.cells.size());
    for (std::size_t c = 0; c < x.cells.size(); ++c)
    {
        const auto& a = x.cells[c];
        const auto& b = y.cells[c];
        const auto id = static_cast<LO>(c);
        near(resumed.mesh->cell_volume(id), original.mesh->cell_volume(id), cell_volume);
        near(b.velocity.z, a.velocity.z, speed_scale, iterative_tolerance);
        near(b.mechanical_pressure, a.mechanical_pressure, pressure, iterative_tolerance);
        near(*b.phase_numbers[dispersed], *a.phase_numbers[dispersed], *a.phase_numbers[dispersed]);
        near(b.qbmm_shape[dispersed]->H2, a.qbmm_shape[dispersed]->H2, a.qbmm_shape[dispersed]->H2);
        near(b.qbmm_shape[dispersed]->H3, a.qbmm_shape[dispersed]->H3, a.qbmm_shape[dispersed]->H3);
        for (std::size_t p = 0; p < a.phases.size(); ++p)
        {
            near(b.phases[p].moles[0], a.phases[p].moles[0], a.phases[p].moles[0]);
            near(b.phases[p].temperature, a.phases[p].temperature, temperature);
            near(b.phases[p].internal_energy, a.phases[p].internal_energy, std::abs(a.phases[p].internal_energy) + 1.,
                iterative_tolerance);
        }
    }
    for (const auto face : original.flow->volume_flux().owned_face_ids())
        near(resumed.flow->volume_flux().owned_value(face), original.flow->volume_flux().owned_value(face), speed_scale,
            iterative_tolerance);
}

TEST(LowMachQbmmPlanarAlgebraicSlip, TomiyamaBranchesOrderUpwardTransport)
{
    // At .50 and .55 mm the pure and slightly contaminated spherical caps are distinct,
    // and the fully contaminated terminal root stays on its uncapped spherical branch.
    for (const double radius : radii)
    {
        const double pure = drag_oracle(Drag::Tomiyama1998Pure, radius, gas_density);
        const double slight = drag_oracle(Drag::Tomiyama1998SlightlyContaminated, radius, gas_density);
        const double full = drag_oracle(Drag::Tomiyama1998FullyContaminated, radius, gas_density);
        ASSERT_GT(pure, slight);
        ASSERT_GT(slight, full);
    }
    Vessel pure({.drag = Drag::Tomiyama1998Pure});
    Vessel slight({.drag = Drag::Tomiyama1998SlightlyContaminated});
    Vessel full({.drag = Drag::Tomiyama1998FullyContaminated});
    const double pure_transport = qualify(pure);
    const double slight_transport = qualify(slight);
    const double full_transport = qualify(full);
    EXPECT_GT(pure_transport, slight_transport);
    EXPECT_GT(slight_transport, full_transport);
}

TEST(LowMachQbmmPlanarAlgebraicSlip, RichardsonZakiChangesNormalizedUpwardTransportAtTwoPhysicalLoadings)
{
    std::array<double, 2> relative_to_off{}, direct_to_off{};
    constexpr std::array alphas{.04, .14};
    for (std::size_t i = 0; i < alphas.size(); ++i)
    {
        SCOPED_TRACE(alphas[i]);
        Vessel off({.alpha = alphas[i]});
        Vessel relative({.hindrance = Hindrance::Relative, .alpha = alphas[i]});
        Vessel direct({.hindrance = Hindrance::Direct, .alpha = alphas[i]});
        const double free_transport = qualify(off);
        const double relative_transport = qualify(relative);
        const double direct_transport = qualify(direct);
        ASSERT_GT(free_transport, relative_transport);
        ASSERT_GT(relative_transport, direct_transport);
        relative_to_off[i] = relative_transport / free_transport;
        direct_to_off[i] = direct_transport / free_transport;
    }
    EXPECT_GT(relative_to_off[0], relative_to_off[1]);
    EXPECT_GT(direct_to_off[0], direct_to_off[1]);
}

TEST(LowMachQbmmPlanarAlgebraicSlip, KineticExpansionAndCompressionWithPortableV12Continuation)
{
    const auto no_check = [](const auto&...) {};
    for (const bool forced : {false, true})
        for (const double speed : {wall_speed, -wall_speed})
        {
            SCOPED_TRACE(forced);
            SCOPED_TRACE(speed);
            const Case spec{.hindrance = Hindrance::Relative, .piston_speed = speed, .forced = forced};
            Vessel original(spec);
            (void) qualify(original);
            const auto image = original.archive();
            ASSERT_GE(image.size(), 24);
            EXPECT_EQ(image[8], std::byte{12});
            EXPECT_EQ(image[16], static_cast<std::byte>(24 + int(forced)));

            Vessel resumed(spec);
            const auto callbacks = std::array{resumed.law_calls, resumed.target_calls};
            resumed.restore(image);
            EXPECT_EQ((std::array{resumed.law_calls, resumed.target_calls}), callbacks);
            const auto report = resumed.report();
            EXPECT_EQ(report.provenance.origin, Flow::QbmmStateOrigin::PortableRestart);
            EXPECT_FALSE(report.interval);
            EXPECT_EQ(report.kinetic_substeps, 1);
            compare_restart(original, resumed);
            original.step(no_check);
            resumed.step(no_check);
            compare_restart(original, resumed);

            for (const bool change_revision : {false, true})
            {
                auto incompatible = spec;
                if (change_revision)
                    ++incompatible.law_revision;
                else
                    incompatible.drag = Drag::Tomiyama1998FullyContaminated;
                Vessel wrong(incompatible);
                const auto before = wrong.archive();
                const auto epoch = wrong.mesh->geometry_epoch();
                const auto before_callbacks = std::array{wrong.law_calls, wrong.target_calls};
                EXPECT_THROW(wrong.restore(image), std::exception);
                EXPECT_EQ(wrong.archive(), before);
                EXPECT_EQ(wrong.mesh->geometry_epoch(), epoch);
                EXPECT_EQ((std::array{wrong.law_calls, wrong.target_calls}), before_callbacks);
            }
        }
}

TEST(LowMachQbmmPlanarAlgebraicSlip, StokesAndSchillerNaumannKineticAndProjectedFamilyWithoutSigma)
{
    for (const auto drag : {Drag::Stokes, Drag::SchillerNaumann})
    {
        SCOPED_TRACE(static_cast<int>(drag));
        Vessel kinetic({.drag = drag, .piston_speed = -wall_speed});
        (void) qualify(kinetic);

        for (const auto [method, limiter] : {std::pair{Method::NativeImplicit, Limiter::RealizabilityOnly},
                 std::pair{Method::RealizableLinearSSPRK2, Limiter::RealizabilityOnly},
                 std::pair{Method::RealizableLinearSSPRK2, Limiter::TvdMc}})
        {
            SCOPED_TRACE(static_cast<int>(method));
            SCOPED_TRACE(static_cast<int>(limiter));
            Vessel supplied({.drag = drag, .hindrance = Hindrance::Direct, .method = method, .limiter = limiter});
            (void) qualify(supplied);
        }
    }
}
} // namespace
