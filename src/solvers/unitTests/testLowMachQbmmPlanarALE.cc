/** Analytic closed-piston and portable planar QBMM restart tests. */
#include "QbmmRestartTestSupport.hh"
#include "geometry/mesh/MultiRegionMesh.hh"
#include "geometry/mesh/SemiStructuredXY_Z.hh"
#include "solvers/LowMachMixtureSolver.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "solvers/unitTests/CoupledRestartTestSupport.hh"
#include "utils/testing_environment.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <gtest/gtest.h>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace
{
using namespace SimpleFluid;
namespace R = Reacting;
namespace RestartIO = Testing::QbmmRestart;
using Flow = R::LowMachMixtureSolver;
using LO = Flow::Pack::local_ordinal_type;
using Shape = R::QbmmShapeState;
using SlopeLimiter = R::QbmmModelOptions::LinearSlopeLimiter;
constexpr double p0 = 100000, t0 = 300, gas_constant = 8.31446261815324, cv = 20;
constexpr double molar_mass = .028, mass_scale = .01, dt = .1;
constexpr double kinetic_dispersed_fraction = .25;
constexpr char target_identity[] = "Q7a prescribed continuation";
constexpr unsigned target_revision = 5;
testing::Environment* const environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);

enum class Geometry
{
    CartesianX,
    CartesianY,
    CartesianZ,
    PeriodicCartesianZ,
    CylindricalZ,
    SemiStructuredZ,
    CompositeZ,
    PeriodicCompositeZ
};

std::shared_ptr<Flow::Mesh::MultiRegion> skew_prism_regions(const ArrReal& edges, double junction_x)
{
    using Layered = Flow::Mesh::SemiStructured;
    using Composite = Flow::Mesh::MultiRegion;
    const Layered::Vec3 junction{junction_x, .75, 0.};
    const auto first = std::make_shared<Layered>(Arr<Layered::Vec3>{{0., 0., 0.}, {3., 0., 0.}, {0., 2., 0.}, junction},
        Arr<Arr<unsigned>>{{0, 1, 3}, {1, 2, 3}}, edges, Arr<Layered::BoundaryEdge>{{2, 3, "join"}, {3, 0, "join"}});
    const auto second = std::make_shared<Layered>(Arr<Layered::Vec3>{{0., 0., 0.}, {0., 2., 0.}, junction},
        Arr<Arr<unsigned>>{{1, 0, 2}}, edges, Arr<Layered::BoundaryEdge>{{0, 2, "join"}, {2, 1, "join"}});
    const auto join_batch = [](const Layered& mesh)
    {
        for (const auto id : mesh.boundary_batch_ids())
            if (mesh.boundary_batch_name(id) == "join")
                return mesh.boundary_face_batch(id);
        throw std::logic_error("Missing prism interface patch.");
    };
    const auto a = join_batch(*first), b = join_batch(*second);
    Meshes::ExplicitConformingInterface join{0, 1, a.id, b.id, {}};
    for (const auto left : a.face_lids)
    {
        const auto right = std::ranges::find_if(
            b.face_lids, [&](const auto face) { return first->face_centroid(left) == second->face_centroid(face); });
        if (right == b.face_lids.end())
            throw std::logic_error("Missing matching prism interface face.");
        join.faces.emplace_back(first->face_local_id(left), second->face_local_id(*right));
    }
    return std::make_shared<Composite>(std::vector<Composite::Region>{Meshes::native_region("two prisms", first),
                                           Meshes::native_region("one prism", second)},
        std::vector<Composite::Interface>{std::move(join)});
}

std::shared_ptr<Flow::Mesh> make_mesh(Geometry geometry, const ArrReal& edges, double junction_x = .75)
{
    Flow::Mesh::DistributionOptions distribution;
    distribution.allow_empty_partitions = true;
    if (geometry == Geometry::CompositeZ)
        return std::make_shared<Flow::Mesh>(skew_prism_regions(edges, junction_x), distribution);
    if (geometry == Geometry::PeriodicCompositeZ)
    {
        using Composite = Flow::Mesh::MultiRegion;
        const auto child = std::make_shared<Flow::Mesh::Cartesian>(
            Vec3D<ArrReal>{ArrReal{0., 1., 2.}, ArrReal{0., 1.}, edges}, Vec3D<bool>{true, false, false});
        return std::make_shared<Flow::Mesh>(
            std::make_shared<Composite>(std::vector<Composite::Region>{Meshes::native_region("periodic column", child)},
                std::vector<Composite::Interface>{}),
            distribution);
    }
    if (geometry == Geometry::SemiStructuredZ)
        return std::make_shared<Flow::Mesh>(
            std::make_shared<Meshes::SemiStructuredXY_Z>(
                Arr<Meshes::SemiStructuredXY_Z::Vec3>{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}},
                Arr<Arr<unsigned>>{{0, 1, 2, 3}}, edges),
            distribution);
    if (geometry == Geometry::CylindricalZ)
        return std::make_shared<Flow::Mesh>(
            std::make_shared<Flow::Mesh::Cylindrical>(Vec3D<ArrReal>{ArrReal{1, 2}, ArrReal{0, 1}, edges}),
            distribution);
    Vec3D<ArrReal> axes{ArrReal{0, 1}, ArrReal{0, 1}, ArrReal{0, 1}};
    axes[geometry == Geometry::CartesianX ? 0 : geometry == Geometry::CartesianY ? 1 : 2] = edges;
    return std::make_shared<Flow::Mesh>(std::make_shared<Flow::Mesh::Cartesian>(
                                            axes, Vec3D<bool>{false, false, geometry == Geometry::PeriodicCartesianZ}),
        distribution);
}

struct Piston
{
    std::shared_ptr<Flow::Mesh> mesh;
    std::shared_ptr<const R::SpeciesCatalog> catalog;
    int eos_calls = 0;
    std::function<double(double)> viscosity_at_pressure;
    std::shared_ptr<const R::MixtureThermodynamics> gas;
    Flow::Options options;
    Flow flow;
    Flow::PlanarMotion motion;

    explicit Piston(Geometry geometry, const ArrReal& edges = {0, 1}, PlanarALEMeshMotionOptions motion_options = {},
        double viscosity = 0, R::QbmmClosureVersions policies = {}, std::optional<SlopeLimiter> limiter = {},
        bool supplied_slip = false, std::optional<double> node_slip_x = {}, double junction_x = .75)
        : mesh(make_mesh(geometry, edges, junction_x)),
          catalog(std::make_shared<const R::SpeciesCatalog>(
              std::vector<R::SpeciesDefinition>{{47, "finite gas", molar_mass, {{"G", 1}},
                  node_slip_x ? std::vector{R::SpeciesPhase::Dispersed, R::SpeciesPhase::Resolved}
                              : std::vector{R::SpeciesPhase::Dispersed}}})),
          viscosity_at_pressure([viscosity](double) { return viscosity; }),
          gas(R::make_ideal_gas_mixture(catalog, {{cv, t0, -4000}}, {250, 600, 10000, 2000000},
              R::EnergyConvention::IncludesFormationEnergy, gas_constant,
              [this](double, double pressure, std::span<const double>)
              {
                  ++eos_calls;
                  return std::pair{viscosity_at_pressure(pressure), 0.};
              })),
          options(make_options(catalog, std::move(policies), limiter, supplied_slip, node_slip_x)),
          flow(mesh, std::vector(options.phase_roles.size(), gas), options),
          motion(mesh,
              [&]
              {
                  if (geometry == Geometry::CartesianX)
                      motion_options.axis = Dimension::X;
                  if (geometry == Geometry::CartesianY)
                      motion_options.axis = Dimension::Y;
                  return motion_options;
              }())
    {
    }

    static Flow::Options make_options(const std::shared_ptr<const R::SpeciesCatalog>& catalog,
        R::QbmmClosureVersions policies, std::optional<SlopeLimiter> limiter, bool supplied_slip,
        std::optional<double> node_slip_x)
    {
        Flow::Options options;
        options.use_multi_rhs_transport = RestartIO::use_multi_rhs_transport();
        if (limiter)
        {
            options.qbmm_model.family_transport = R::QbmmModelOptions::FamilyTransport::RealizableLinearSSPRK2;
            options.qbmm_model.linear_slope_limiter = *limiter;
        }
        if (supplied_slip)
            options.qbmm_model.velocity = R::QbmmModelOptions::Velocity::SuppliedPhaseSlip;
        if (node_slip_x)
        {
            options.qbmm_model.family_transport = R::QbmmModelOptions::FamilyTransport::KineticEuler;
            options.qbmm_model.velocity = R::QbmmModelOptions::Velocity::NodeDependentSlip;
            const R::ThermalLawIdentity eos{
                "piston ideal gas with zero transport properties", 1, catalog->fingerprint()};
            options.qbmm_eos_law_identities = {eos, eos};
            const R::QbmmLawMetadata law{
                "piston transverse speed " + std::to_string(std::bit_cast<std::uint64_t>(*node_slip_x)), 1,
                R::QbmmLawKind::NodeSlip, "two transverse speeds in a shared bulk gas carrier", "m/s"};
            policies.laws.push_back(law);
            options.qbmm_node_slip_laws = {std::make_shared<const R::QbmmNodeSlipLaw>(R::QbmmNodeSlipLaw{law,
                                               [speed = *node_slip_x](const auto& atom)
                                               {
                                                   const double u =
                                                       (atom.mass_kg_per_bubble < 2. * mass_scale ? 3. : 2.) * speed;
                                                   return std::array{u, .25 * u, 0.};
                                               }}),
                nullptr};
        }
        options.minimum_pressure = 20000;
        options.maximum_pressure = 1000000;
        options.linear.preconditioner = LinearPreconditioner::None;
        options.linear.tolerance = 1e-12;
        options.phase_roles = {{Flow::PhaseRole::DispersedGas, "piston bubbles"}};
        options.qbmm_families = {
            std::make_shared<const R::QbmmPopulationSchema>(catalog, catalog->fingerprint(), "piston bubbles",
                options.phase_roles[0], mass_scale, std::vector<R::QbmmMassFraction>{{47, 1}}, std::move(policies))};
        if (node_slip_x)
        {
            options.phase_roles.push_back({Flow::PhaseRole::BulkGas, "piston carrier gas"});
            options.qbmm_families.push_back(nullptr);
        }
        return options;
    }

    void initialize(double interior_axial_drift = 0.)
    {
        Flow::State state;
        state.thermodynamic_pressure = p0;
        state.qbmm_families = {Flow::qbmm_family_stamp(*options.qbmm_families[0])};
        const bool has_bulk = options.phase_roles.size() == 2;
        if (has_bulk)
            state.qbmm_families.push_back(std::nullopt);
        state.cells.resize(mesh->num_owned_cells());
        for (size_t i = 0; i < state.cells.size(); ++i)
        {
            const double volume = mesh->cell_volume(static_cast<LO>(i));
            const double total = p0 * volume / (gas_constant * t0);
            const double n = has_bulk ? kinetic_dispersed_fraction * total : total;
            const double w = n * molar_mass / (5 * mass_scale);
            auto& cell = state.cells[i];
            cell.phases = {{gas, {n}, p0, -4000 * n, t0}};
            cell.phase_numbers = {3 * w};
            cell.qbmm_shape = {Shape{11 * w, 29 * w}};
            if (has_bulk)
            {
                const double carrier = total - n;
                cell.phases.push_back({gas, {carrier}, p0, -4000 * carrier, t0});
                cell.phase_numbers.push_back(std::nullopt);
                cell.qbmm_shape.push_back(std::nullopt);
            }
            if (options.qbmm_model.velocity == R::QbmmModelOptions::Velocity::SuppliedPhaseSlip)
            {
                const double z = mesh->cell_centroid(static_cast<LO>(i)).z;
                cell.drift_velocity = {{0., 0., z > .25 && z < .75 ? interior_axial_drift : 0.}};
            }
        }
        flow.initialize(std::move(state));
    }

    double sum(double x) const
    {
        double total = 0;
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &x, &total);
        return total;
    }

    double maximum(double x) const
    {
        double max = 0;
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &x, &max);
        return max;
    }

    void advance(double target)
    {
        const auto trial = flow.preview_ale(dt, motion, target);
        flow.commit_ale(trial, motion);
    }

    std::vector<std::byte> archive() const
    {
        return flow.serialize_qbmm_restart(motion, target_identity, target_revision);
    }

    void restore(std::span<const std::byte> bytes)
    {
        flow.restore_qbmm_restart(bytes, motion, target_identity, target_revision);
    }
};

void expect_same_endpoint(const Piston& a, const Piston& b);

void expect_restored_motion_frame(const Piston& f, double surface, std::span<const double> previous_absolute_flux)
{
    EXPECT_FALSE(f.motion.has_active_trial());
    double local_wall_flux = 0;
    for (size_t i = 0; i < f.mesh->num_owned_faces(); ++i)
    {
        const auto face = static_cast<LO>(i);
        if (f.mesh->is_geometry_exterior_face(face))
            local_wall_flux += std::abs(f.flow.volume_flux().owned_value(face));
    }
    EXPECT_GT(f.sum(local_wall_flux), 0.);

    const auto& diagnostics = f.motion.diagnostics();
    EXPECT_DOUBLE_EQ(diagnostics.old_surface_elevation, surface);
    EXPECT_DOUBLE_EQ(diagnostics.new_surface_elevation, surface);
    EXPECT_DOUBLE_EQ(diagnostics.time_step, 0.);
    const auto old_volumes = f.motion.old_cell_volumes(), new_volumes = f.motion.new_cell_volumes();
    ASSERT_EQ(old_volumes.size(), f.mesh->num_local_cells());
    ASSERT_EQ(new_volumes.size(), f.mesh->num_local_cells());
    for (size_t c = 0; c < old_volumes.size(); ++c)
    {
        const double actual = f.mesh->cell_volume(static_cast<LO>(c));
        EXPECT_DOUBLE_EQ(old_volumes[c], actual);
        EXPECT_DOUBLE_EQ(new_volumes[c], actual);
    }
    const auto mesh_sweeps = f.motion.face_mesh_fluxes();
    ASSERT_EQ(mesh_sweeps.size(), f.mesh->num_faces());
    for (const double sweep : mesh_sweeps)
        EXPECT_DOUBLE_EQ(sweep, 0.);

    // Mesh motion is stationary after restore while solver flux retains the accepted interval.
    ASSERT_EQ(previous_absolute_flux.size(), f.mesh->num_owned_faces());
    for (size_t i = 0; i < previous_absolute_flux.size(); ++i)
        EXPECT_DOUBLE_EQ(f.flow.volume_flux().owned_value(static_cast<LO>(i)), previous_absolute_flux[i]);
}

void check_closed_piston(std::optional<SlopeLimiter> limiter = {})
{
    double pressure_error = 0, temperature_error = 0, work_error = 0;
    // Evaluating accepted stocks on trial geometry (or the reverse at the endpoint)
    // produces an O(1%) volume-fraction error and must trip this hard transport gate.
    R::QbmmClosureVersions policies;
    policies.laws = {{"occupied piston gas", 1, R::QbmmLawKind::TransportProperty, "gas volume / bulk volume",
        "dimensionless", R::QbmmApplicabilityGate::RejectOutside, true,
        {{R::QbmmRangeVariable::GasVolumeFraction, .999999, 1.000001, {}}}}};
    for (const auto geometry : {Geometry::CartesianX, Geometry::CartesianY, Geometry::CartesianZ,
             Geometry::CylindricalZ, Geometry::SemiStructuredZ})
        for (const double ratio : {.99, 1.01})
        {
            SCOPED_TRACE(static_cast<int>(geometry));
            SCOPED_TRACE(ratio);
            Piston f(geometry, {0, 1}, {}, 0., policies, limiter);
            f.initialize();
            const auto& accepted = f.flow.state();
            const auto initial = f.flow.qbmm_report();
            const auto trial = f.flow.preview_ale(dt, f.motion, ratio);
            EXPECT_EQ(trial.diagnostics().transport_multi_rhs.operator_groups, 0U);
            if (!limiter)
            {
                const auto& block = trial.diagnostics().qbmm_block_transport;
                EXPECT_EQ(block.families, 1U);
                EXPECT_EQ(block.halo_cell_imports, block.sweeps + 1);
                EXPECT_EQ(block.halo_face_imports, block.sweeps + 1);
            }
            const auto report = f.flow.qbmm_report(trial);
            EXPECT_EQ(f.flow.state().time, 0);
            EXPECT_FALSE(f.motion.has_active_trial());
            const int ranks = f.mesh->owned_cell_map()->getComm()->getSize();
            if (const char* expected = std::getenv("SIMPLEFLUID_QBMM_PLANAR_EXPECTED_RANKS"))
                EXPECT_EQ(ranks, std::stoi(expected));
            testing::Test::RecordProperty("mpi_ranks", ranks);
            EXPECT_EQ(f.sum(f.mesh->num_owned_cells() == 0 ? 1 : 0), ranks - 1);
            EXPECT_EQ(f.sum(static_cast<double>(f.mesh->num_owned_cells())), 1);
            ASSERT_TRUE(report.interval);
            EXPECT_EQ(report.provenance.geometry_epoch, trial.transport_snapshot().new_geometry_epoch);

            // n cv (T1 - T0) = -p1 (V1 - V0), with p1 V1 = n R T1.
            const double p1 = p0 / (ratio + (gas_constant / cv) * (ratio - 1));
            const double t1 = t0 * ratio * p1 / p0;
            pressure_error = std::max(pressure_error, std::abs(trial.state().thermodynamic_pressure - p1));
            EXPECT_NEAR(trial.state().thermodynamic_pressure, p1, 1e-5);
            double local_work = 0, local_temperature_error = 0, local_sweep = 0;
            double old_volume = 0., absolute_outflow = 0.;
            for (size_t i = 0; i < accepted.cells.size(); ++i)
            {
                const auto& previous = *initial.cells[i].families[0];
                const auto& endpoint = *report.cells[i].families[0];
                ASSERT_EQ(endpoint.applicability.size(), 1u);
                EXPECT_TRUE(endpoint.applicability.front().gate_passed);
                const auto& cell = trial.state().cells[i];
                const auto& transported = trial.transport_snapshot().cells[i].phases[0];
                const double v0 = initial.cells[i].bulk_volume_m3, v1 = v0 * ratio;
                old_volume += v0;
                const double n = p0 * v0 / (gas_constant * t0), w = n * molar_mass / (5 * mass_scale);
                const std::array moments{3 * w, 5 * w, 11 * w, 29 * w};
                const double work = -p1 * (v1 - v0);
                local_work += work;
                local_temperature_error = std::max(local_temperature_error, std::abs(cell.phases[0].temperature - t1));
                EXPECT_NEAR(cell.phases[0].temperature, t1, 1e-7);
                EXPECT_NEAR(cell.phases[0].internal_energy - accepted.cells[i].phases[0].internal_energy, work, 2e-6);
                EXPECT_DOUBLE_EQ(trial.transport_snapshot().old_control_volumes[i], v0);
                EXPECT_DOUBLE_EQ(transported.advected_material_volume, v0);
                EXPECT_NEAR(report.cells[i].bulk_volume_m3, v1, 1e-13 * v1);
                EXPECT_NEAR(endpoint.phase_volume_m3, v1, f.options.volume_relative_tolerance * v1);
                EXPECT_NEAR(endpoint.bulk_concentration_mol_per_m3[0], n / v1, 1e-12 * n / v1);
                ASSERT_TRUE(endpoint.phase_concentration_mol_per_m3);
                EXPECT_NEAR((*endpoint.phase_concentration_mol_per_m3)[0], n / v1, 3e-8 * n / v1);
                EXPECT_NE(endpoint.bulk_concentration_mol_per_m3, previous.bulk_concentration_mol_per_m3);
                EXPECT_EQ(endpoint.quadrature.status, R::InversionStatus::TwoNodes);
                const std::array<double, 2> weight_fractions{2. / 3, 1. / 3}, normalized_mass{1, 3};
                for (size_t node = 0; node < weight_fractions.size(); ++node)
                {
                    EXPECT_NEAR(
                        endpoint.quadrature.atoms[node].count / endpoint.moments[0], weight_fractions[node], 2e-13);
                    EXPECT_NEAR(endpoint.quadrature.atoms[node].mass_over_scale, normalized_mass[node], 2e-13);
                }
                ASSERT_TRUE(endpoint.geometry);
                ASSERT_TRUE(previous.geometry);
                EXPECT_NEAR(endpoint.geometry->diameter_m[1] / endpoint.geometry->diameter_m[0], std::cbrt(3.), 2e-13);
                EXPECT_NEAR(
                    endpoint.geometry->diameter_m[0] / previous.geometry->diameter_m[0], std::cbrt(ratio), 3e-8);
                for (size_t k = 0; k < moments.size(); ++k)
                {
                    const double density = moments[k] * std::pow(mass_scale, k) / v1;
                    EXPECT_NEAR(endpoint.moments[k], moments[k], 2e-12 * moments[k]);
                    EXPECT_NEAR(endpoint.mass_moment_density_si[k], density, 2e-12 * density);
                }
                EXPECT_NEAR(transported.internal_energy, -4000 * n, 1e-9);
            }
            for (size_t i = 0; i < trial.owned_phase_transport().size(); ++i)
            {
                const auto& face = trial.owned_phase_transport()[i];
                EXPECT_TRUE(f.mesh->is_geometry_exterior_face(static_cast<LO>(i)));
                EXPECT_DOUBLE_EQ(trial.owned_volume_flux()[i], face.mesh_volume_flux);
                EXPECT_DOUBLE_EQ(face.relative_phase_volume_flux[0], 0);
                EXPECT_DOUBLE_EQ(face.qbmm_flux[0]->derived_mass_flux, 0);
                absolute_outflow += trial.owned_volume_flux()[i];
                local_sweep += std::abs(face.mesh_volume_flux);
                if (limiter)
                {
                    const auto& packet = face.qbmm_flux[0].value();
                    EXPECT_EQ(packet.population_number_flux, 0.);
                    EXPECT_EQ(packet.shape_flux, R::QbmmShapeState{});
                    EXPECT_EQ(packet.species_molar_flux, (std::vector<double>{0.}));
                    EXPECT_EQ(packet.internal_energy_flux, 0.);
                    EXPECT_EQ(packet.material_volume_flux, 0.);
                }
            }
            EXPECT_GT(f.sum(local_sweep), 0);
            EXPECT_NEAR(f.sum(absolute_outflow) * dt, (ratio - 1.) * f.sum(old_volume), 3e-14);
            EXPECT_LE(trial.diagnostics().maximum_continuity_residual, f.options.continuity_tolerance);
            if (limiter)
            {
                EXPECT_EQ(report.family_transport, R::QbmmModelOptions::FamilyTransport::RealizableLinearSSPRK2);
                EXPECT_EQ(report.linear_slope_limiter, *limiter);
                EXPECT_EQ(report.linear_substeps, 1);
                EXPECT_EQ(report.linear_stages, 2);
            }
            temperature_error = std::max(temperature_error, f.maximum(local_temperature_error));
            const double work = f.sum(local_work);
            work_error = std::max(work_error, std::abs(trial.diagnostics().pressure_work - work));
            EXPECT_NEAR(trial.diagnostics().pressure_work, work, 2e-6);
            const int calls = f.eos_calls;
            f.flow.commit_ale(trial, f.motion);
            EXPECT_EQ(f.eos_calls, calls);
            EXPECT_EQ(f.flow.state().time, dt);
            const auto committed = f.flow.qbmm_report();
            EXPECT_EQ(committed.receipt_history, Flow::QbmmReceiptHistory::Available);
            for (size_t i = 0; i < report.cells.size(); ++i)
                EXPECT_EQ(committed.cells[i].bulk_volume_m3, report.cells[i].bulk_volume_m3);
            if (limiter)
                continue;
            Piston restored(geometry, {0, 1}, {}, 0., policies);
            restored.restore(f.archive());
            expect_same_endpoint(f, restored);
            expect_restored_motion_frame(restored, ratio, trial.owned_volume_flux());
        }
    const auto record = [](const char* name, double value)
    {
        std::ostringstream out;
        out << std::setprecision(17) << value;
        testing::Test::RecordProperty(name, out.str());
    };
    record("maximum_piston_pressure_error_pa", pressure_error);
    record("maximum_piston_temperature_error_k", temperature_error);
    record("maximum_piston_work_error_j", work_error);
}

TEST(LowMachQbmmPlanarALETest, ClosedPistonPreservesExtensiveMomentsAndMatchesPressureTemperatureAndWork)
{
    check_closed_piston();
}

TEST(LowMachQbmmPlanarALETest, LinearClosedPistonSatisfiesPressureWorkAbsoluteContinuityAndMomentOracles)
{
    for (const auto limiter : {SlopeLimiter::RealizabilityOnly, SlopeLimiter::TvdMc})
    {
        SCOPED_TRACE(int(limiter));
        check_closed_piston(limiter);
    }
}

TEST(LowMachQbmmPlanarALETest, CompositeExplicitClosedPistonPreservesAnalyticWorkAndRestarts)
{
    constexpr double target = 1.0001, area = 3.;
    const double p1 = p0 / (target + (gas_constant / cv) * (target - 1.));
    const double t1 = t0 * target * p1 / p0;
    const double work = -p1 * area * (target - 1.);
    for (const auto limiter : {SlopeLimiter::RealizabilityOnly, SlopeLimiter::TvdMc})
    {
        SCOPED_TRACE(static_cast<int>(limiter));
        Piston live(Geometry::CompositeZ, {0., 1.}, {}, 0., {}, limiter);
        live.initialize();
        const auto before = live.flow.qbmm_report();
        const auto epoch = live.mesh->geometry_epoch();
        const auto fixed = live.flow.preview(dt);
        EXPECT_EQ(fixed.diagnostics().pressure_work, 0.);
        EXPECT_EQ(fixed.diagnostics().linear_substeps, 1);
        const auto trial = live.flow.preview_ale(dt, live.motion, target);
        const auto report = live.flow.qbmm_report(trial);
        const int ranks = live.mesh->owned_cell_map()->getComm()->getSize();
        EXPECT_EQ(live.sum(live.mesh->num_owned_cells() == 0), std::max(0, ranks - 3));
        EXPECT_EQ(live.mesh->geometry_epoch(), epoch);
        EXPECT_FALSE(live.motion.has_active_trial());
        EXPECT_EQ(live.flow.state().time, 0.);
        EXPECT_NE(trial.transport_snapshot().old_geometry_epoch, trial.transport_snapshot().new_geometry_epoch);
        EXPECT_EQ(trial.diagnostics().linear_substeps, 1);
        EXPECT_NEAR(trial.state().thermodynamic_pressure, p1, 1e-10 * p1);
        EXPECT_NEAR(trial.diagnostics().pressure_work, work, 7e-8 * std::abs(work));
        EXPECT_LE(trial.diagnostics().maximum_continuity_residual, live.options.continuity_tolerance);

        double swept = 0., skew_joins = 0.;
        for (std::size_t f = 0; f < live.mesh->num_owned_faces(); ++f)
        {
            const auto face = static_cast<LO>(f);
            const auto& receipt = trial.owned_phase_transport()[f];
            const auto& packet = receipt.qbmm_flux[0].value();
            if (live.mesh->is_geometry_exterior_face(face))
            {
                swept += receipt.mesh_volume_flux;
                EXPECT_EQ(trial.owned_volume_flux()[f], receipt.mesh_volume_flux);
                EXPECT_EQ(packet.derived_mass_flux, 0.);
                EXPECT_EQ(packet.population_number_flux, 0.);
                EXPECT_EQ(packet.internal_energy_flux, 0.);
                continue;
            }
            const auto owner = live.mesh->owner_cell(face), neighbor = live.mesh->neighbor_cell(face);
            const auto a = live.mesh->cell_geometry_global_id(owner), b = live.mesh->cell_geometry_global_id(neighbor);
            const auto d = live.mesh->cell_centroid(neighbor) - live.mesh->cell_centroid(owner);
            const auto s = live.mesh->face_area_vector(face);
            skew_joins += (a < 2) != (b < 2) && d.cross(s).norm() > .01 * d.norm() * s.norm();
        }
        EXPECT_EQ(live.sum(skew_joins), 2.);
        EXPECT_NEAR(dt * live.sum(swept), area * (target - 1.), 1e-14);
        double energy_change = 0.;
        for (std::size_t c = 0; c < report.cells.size(); ++c)
        {
            const auto v0 = before.cells[c].bulk_volume_m3;
            const auto& cell = trial.state().cells[c];
            energy_change += cell.phases[0].internal_energy - live.flow.state().cells[c].phases[0].internal_energy;
            EXPECT_NEAR(cell.phases[0].temperature, t1, 4e-10 * t1);
            EXPECT_DOUBLE_EQ(trial.transport_snapshot().old_control_volumes[c], v0);
            EXPECT_NEAR(report.cells[c].bulk_volume_m3, target * v0, 1e-13 * v0);
            const auto& initial = before.cells[c].families[0]->moments;
            const auto& endpoint = report.cells[c].families[0]->moments;
            for (std::size_t k = 0; k < initial.size(); ++k)
                EXPECT_NEAR(endpoint[k], initial[k], 3e-11 * initial[k]);
        }
        EXPECT_NEAR(live.sum(energy_change), work, 7e-8 * std::abs(work));
        live.flow.commit_ale(trial, live.motion);
        const auto archive = live.archive();
        Piston restored(Geometry::CompositeZ, {0., 1.}, {}, 0., {}, limiter);
        restored.restore(archive);
        expect_same_endpoint(live, restored);
        Piston wrong_shape(Geometry::CompositeZ, {0., 1.}, {}, 0., {}, limiter, false, {}, .875);
        wrong_shape.initialize();
        const auto wrong_epoch = wrong_shape.mesh->geometry_epoch();
        EXPECT_THROW(wrong_shape.restore(archive), std::exception);
        EXPECT_EQ(wrong_shape.mesh->geometry_epoch(), wrong_epoch);
        EXPECT_EQ(wrong_shape.flow.state().time, 0.);
        live.advance(.9999);
        restored.advance(.9999);
        expect_same_endpoint(live, restored);
    }
}

TEST(LowMachQbmmPlanarALETest, CompositeRestartReconstructsTheRepresentedPreviousCapOnTheSecondMove)
{
    constexpr double top = .75, first = .750001, second = .7499;
    const ArrReal edges{0., top / 2., top};
    Piston live(Geometry::CompositeZ, edges);
    live.initialize();
    live.advance(first);
    // The affine map rounds the physical cap differently from its target.
    double distinct = 0.;
    for (const auto face : live.flow.volume_flux().owned_face_ids())
        if (live.mesh->is_geometry_exterior_face(face) && live.mesh->face_area_vector(face).z > 0.)
            distinct += live.mesh->face_centroid(face).z != first;
    EXPECT_GT(live.sum(distinct), 0.);
    live.advance(second);
    Piston restored(Geometry::CompositeZ, edges);
    restored.restore(live.archive());
    expect_same_endpoint(live, restored);
    const auto& diagnostics = restored.motion.diagnostics();
    EXPECT_EQ(diagnostics.old_surface_elevation, first);
    EXPECT_EQ(diagnostics.new_surface_elevation, second);
    EXPECT_EQ(diagnostics.time_step, dt);
    EXPECT_EQ(diagnostics.old_geometry_epoch, 0u);
    EXPECT_EQ(diagnostics.new_geometry_epoch, restored.mesh->geometry_epoch());
    EXPECT_EQ(diagnostics.maximum_absolute_gcl_residual, live.motion.diagnostics().maximum_absolute_gcl_residual);
    EXPECT_TRUE(std::ranges::equal(restored.motion.old_cell_volumes(), live.motion.old_cell_volumes()));
    EXPECT_TRUE(std::ranges::equal(restored.motion.new_cell_volumes(), live.motion.new_cell_volumes()));
    EXPECT_TRUE(std::ranges::equal(restored.motion.face_mesh_fluxes(), live.motion.face_mesh_fluxes()));
    Piston forwarded(Geometry::CompositeZ, edges);
    forwarded.restore(restored.archive());
    live.advance(top);
    forwarded.advance(top);
    expect_same_endpoint(live, forwarded);
}

TEST(LowMachQbmmPlanarALETest, CompositeDiscreteArchiveCanBeReexportedAsV14BeforeAnotherAdvance)
{
    const ArrReal edges{0., .375, .75};
    const auto catalog = std::make_shared<const R::SpeciesCatalog>(std::vector<R::SpeciesDefinition>{
        {1, "fluid", 1., {{"F", 1}}, {R::SpeciesPhase::Liquid, R::SpeciesPhase::Dispersed}}});
    constexpr R::ThermodynamicBounds bounds{.5, 12., .25, 128.};
    const auto liquid = R::make_linear_compressible_mixture_liquid(catalog, bounds,
        [](std::span<const double>) { return R::LinearCompressibleMixtureLiquid{2., 8., 8., 4., 0., 0., 8., 0., 0.}; });
    const auto gas =
        R::make_ideal_gas_mixture(catalog, {{2., 2., 4.}}, bounds, R::EnergyConvention::IncludesFormationEnergy, 1.);
    Flow::Options options;
    options.minimum_pressure = 2.;
    options.maximum_pressure = 32.;
    options.linear.tolerance = 1.e-12;
    options.linear.preconditioner = LinearPreconditioner::None;
    options.phase_roles = {{Flow::PhaseRole::BulkLiquid, "liquid"}, {Flow::PhaseRole::DispersedGas, "piston bubbles"}};
    const auto family = std::make_shared<const R::QbmmPopulationSchema>(catalog, catalog->fingerprint(),
        "piston bubbles", options.phase_roles[1], 1., std::vector<R::QbmmMassFraction>{{1, 1.}});
    options.qbmm_families = {nullptr, family};
    options.qbmm_eos_law_identities = {
        R::ThermalLawIdentity{"incompressible piston liquid", 1, catalog->fingerprint()}, std::nullopt};
    const auto make = [&]
    {
        auto mesh = make_mesh(Geometry::CompositeZ, edges);
        auto flow = std::make_shared<Flow>(mesh, std::vector{liquid, gas}, options);
        Flow::State state;
        state.thermodynamic_pressure = 8.;
        state.qbmm_families = {std::nullopt, Flow::qbmm_family_stamp(*family)};
        for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            // Half the volume in each phase. The two gas nodes have
            // masses 1 and 3, with counts in the ratio 2 to 1.
            const double v = mesh->cell_volume(static_cast<LO>(c));
            const double w = 2. * v / 5.;
            auto& cell = state.cells.emplace_back();
            cell.phases = {{liquid, {4. * v}, 8., 32. * v, 2.}, {gas, {2. * v}, 8., 8. * v, 2.}};
            cell.phase_numbers = {std::nullopt, 3. * w};
            cell.qbmm_shape = {std::nullopt, Shape{11. * w, 29. * w}};
        }
        flow->initialize(std::move(state));
        R::ReactingMixtureOptions reacting;
        reacting.mechanism = std::make_shared<const R::ReactionMechanism>(
            catalog, std::vector<R::ReactionDefinition>{}, gas->energy_convention());
        reacting.phases = {{R::SpeciesPhase::Liquid}, {R::SpeciesPhase::Dispersed, "piston bubbles", {}}};
        reacting.planar_motion =
            std::make_shared<const R::MixturePlanarMotionProvider>(R::MixturePlanarMotionProvider{mesh, {},
                "three-step piston", 1, [](double t, double) { return t == 0.   ? .750001
                                                                      : t == dt ? .7499
                                                                                : .75; }});
        return std::make_unique<R::ReactingMixtureCoupler>(flow, std::move(reacting));
    };
    const auto live = make(), bridge = make(), fresh = make();
    (void) live->advance(dt);
    (void) live->advance(dt);
    bridge->restore_qbmm_restart(live->serialize_qbmm_restart());
    fresh->restore_coupled_restart(bridge->serialize_coupled_restart());
    (void) live->advance(dt);
    (void) fresh->advance(dt);
    using R::coupled_restart_test::canonical_v14_body;
    EXPECT_EQ(
        canonical_v14_body(fresh->serialize_coupled_restart()), canonical_v14_body(live->serialize_coupled_restart()));
}

TEST(LowMachQbmmPlanarALETest, CompositeKineticEulerAdvectsTransverseNodePacketsOnMovingSkewFaces)
{
    constexpr double speed = .00002;
    constexpr std::array slips{3. * speed, 2. * speed}, supports{1., 3.};
    const double w_density = kinetic_dispersed_fraction * p0 * molar_mass / (gas_constant * t0 * 5. * mass_scale);
    const std::array counts{2. * w_density, w_density};
    Piston live(Geometry::CompositeZ, {0., 1.}, {}, 0., {}, std::nullopt, false, speed);
    live.initialize();
    const auto before = live.flow.qbmm_report();
    const auto fixed = live.flow.preview(dt);
    EXPECT_EQ(fixed.diagnostics().kinetic_substeps, 1);
    EXPECT_EQ(live.flow.state().time, 0.);
    const auto trial = live.flow.preview_ale(dt, live.motion, 1.0001);
    const auto after = live.flow.qbmm_report(trial);
    ASSERT_EQ(trial.diagnostics().kinetic_substeps, 1);
    double forward_faces = 0., backward_faces = 0.;
    for (std::size_t f = 0; f < live.mesh->num_owned_faces(); ++f)
    {
        const auto face = static_cast<LO>(f);
        const auto& receipt = trial.owned_phase_transport()[f];
        const auto& packet = receipt.qbmm_flux[0].value();
        const auto& directions = packet.kinetic.value();
        if (live.mesh->is_geometry_exterior_face(face))
        {
            EXPECT_EQ(trial.owned_volume_flux()[f], receipt.mesh_volume_flux);
            EXPECT_EQ(directions.forward.integrated_count, 0.);
            EXPECT_EQ(directions.backward.integrated_count, 0.);
            continue;
        }
        // The single kinetic substep samples the accepted side area. All three initial
        // prisms carry the same two atom densities, including across the region join.
        const auto area = live.mesh->face_area_vector(face);
        const double projection = area.x + .25 * area.y;
        const double relative = receipt.carrier_volume_flux - receipt.mesh_volume_flux;
        R::QbmmMomentBlock forward{}, backward{};
        for (std::size_t i = 0; i < counts.size(); ++i)
        {
            const double rate = relative + projection * slips[i];
            for (std::size_t m = 0; m < forward.size(); ++m)
            {
                const double weighted = counts[i] * std::pow(supports[i], m);
                forward[m] += std::max(0., rate) * weighted;
                backward[m] += std::min(0., rate) * weighted;
            }
        }
        forward_faces += projection > .5 && directions.forward.integrated_count > 0.;
        backward_faces += projection < -.5 && directions.backward.integrated_count < 0.;
        for (std::size_t m = 0; m < forward.size(); ++m)
        {
            const double scale = std::abs(forward[m]) + std::abs(backward[m]);
            EXPECT_NEAR(directions.forward.moment_flux[m], forward[m], 4e-11 * scale);
            EXPECT_NEAR(directions.backward.moment_flux[m], backward[m], 4e-11 * scale);
        }
    }
    EXPECT_GT(live.sum(forward_faces), 0.);
    EXPECT_GT(live.sum(backward_faces), 0.);
    R::QbmmMomentBlock initial_stock{}, final_stock{};
    for (std::size_t c = 0; c < after.cells.size(); ++c)
        for (std::size_t m = 0; m < initial_stock.size(); ++m)
        {
            initial_stock[m] += before.cells[c].families[0]->moments[m];
            final_stock[m] += after.cells[c].families[0]->moments[m];
        }
    for (std::size_t m = 0; m < initial_stock.size(); ++m)
    {
        const double initial = live.sum(initial_stock[m]);
        EXPECT_NEAR(live.sum(final_stock[m]), initial, 3e-13 * initial);
    }
    live.flow.commit_ale(trial, live.motion);
    Piston restored(Geometry::CompositeZ, {0., 1.}, {}, 0., {}, std::nullopt, false, speed);
    restored.restore(live.archive());
    expect_same_endpoint(live, restored);
    live.advance(.9999);
    restored.advance(.9999);
    expect_same_endpoint(live, restored);
}

TEST(LowMachQbmmPlanarALETest, ExplicitQbmmRejectsPeriodicCompositeAndIncompatibleVelocity)
{
    Piston linear(Geometry::CompositeZ, {0., 1.}, {}, 0., {}, SlopeLimiter::RealizabilityOnly);
    Piston kinetic(Geometry::CompositeZ, {0., 1.}, {}, 0., {}, std::nullopt, false, 0.);
    const auto periodic = make_mesh(Geometry::PeriodicCompositeZ, {0., 1.});
    for (const auto* f : {&linear, &kinetic})
    {
        const auto eos = std::vector(f->options.phase_roles.size(), f->gas);
        EXPECT_THROW((void) Flow(periodic, eos, f->options), std::exception);
        auto mismatched = f->options;
        mismatched.qbmm_model.velocity = f == &linear ? R::QbmmModelOptions::Velocity::NodeDependentSlip
                                                      : R::QbmmModelOptions::Velocity::SharedCarrier;
        EXPECT_THROW((void) Flow(f->mesh, eos, mismatched), std::exception);
    }
}

TEST(LowMachQbmmPlanarALETest, LinearClosedPistonReplaysNonzeroInteriorPacketsAgainstAbsoluteContinuity)
{
    using Face = Flow::Traits::scalar_face_type;
    for (const auto limiter : {SlopeLimiter::RealizabilityOnly, SlopeLimiter::TvdMc})
        for (const double target : {.9999, 1.0001})
        {
            SCOPED_TRACE(testing::Message() << "limiter " << int(limiter) << " target " << target);
            // The interface sweeps only a third of the lid displacement. A shared gas spreads
            // compression through both cells, producing material flux relative to this moving face.
            Piston f(Geometry::CartesianZ, {0., .5, 1.}, {.deformation_start_elevation = .25}, 0., {}, limiter);
            f.initialize();
            const auto& initial = f.flow.state();
            const auto trial = f.flow.preview_ale(dt, f.motion, target);
            const auto& snapshot = trial.transport_snapshot();
            Face material(f.mesh, 0., "stage_relative_material"), corrected(f.mesh, 0., "projected_relative_material"),
                count(f.mesh, 0., "family_number_rate");
            double interior_rate = 0.;
            for (const auto face : material.owned_face_ids())
            {
                const size_t row = material.owned_row(face);
                const auto& receipt = trial.owned_phase_transport()[row];
                const auto& packet = receipt.qbmm_flux[0].value();
                const double absolute = trial.owned_volume_flux()[row];
                material.set_owned_value(face, packet.material_volume_flux);
                corrected.set_owned_value(
                    face, packet.material_volume_flux +
                              packet.kinetic.value().theta * (absolute - receipt.carrier_volume_flux));
                count.set_owned_value(face, packet.population_number_flux);
                if (f.mesh->is_interior_face(face))
                {
                    EXPECT_NEAR(
                        receipt.mesh_volume_flux, f.mesh->face_normal(face).z * (target - 1.) / (3. * dt), 1e-14);
                    interior_rate = std::abs(packet.material_volume_flux);
                }
                else
                {
                    EXPECT_EQ(absolute, receipt.mesh_volume_flux);
                    EXPECT_EQ(packet.material_volume_flux, 0.);
                }
            }
            material.sync_ghosts();
            corrected.sync_ghosts();
            count.sync_ghosts();
            EXPECT_GT(f.maximum(interior_rate), 1e-6);
            double work = 0., energy_delta = 0.;
            for (size_t c = 0; c < initial.cells.size(); ++c)
            {
                const auto cell = static_cast<LO>(c);
                const auto divergence = [&](const Face& field)
                {
                    double sum = 0.;
                    for (const auto face : f.mesh->faces(cell))
                        sum += (f.mesh->owner_cell(face) == cell ? 1. : -1.) * field.local_value(face);
                    return sum;
                };
                const auto& endpoint = trial.state().cells[c];
                const auto& gas = endpoint.phases[0];
                const double initial_volume = .5, advected = initial_volume - dt * divergence(material);
                const double final_volume = gas.moles[0] * gas_constant * gas.temperature / gas.absolute_pressure;
                const double new_bulk_volume =
                    initial_volume + (target - 1.) * (f.mesh->cell_centroid(cell).z < .5 ? 1. / 3. : 2. / 3.);
                EXPECT_NEAR(snapshot.new_control_volumes[c], new_bulk_volume, 2e-15);
                EXPECT_NEAR(snapshot.cells[c].phases[0].advected_material_volume, advected, 3e-14);
                EXPECT_NEAR(final_volume, new_bulk_volume, f.options.volume_relative_tolerance * new_bulk_volume);
                EXPECT_NEAR(dt * divergence(corrected), (final_volume - advected) + (initial_volume - new_bulk_volume),
                    dt * f.options.continuity_tolerance);
                EXPECT_NEAR(*endpoint.phase_numbers[0], *initial.cells[c].phase_numbers[0] - dt * divergence(count),
                    3e-13 * *initial.cells[c].phase_numbers[0]);
                work -= gas.absolute_pressure * (final_volume - advected);
                energy_delta += gas.internal_energy - initial.cells[c].phases[0].internal_energy;
            }
            const double total_work = f.sum(work);
            EXPECT_NEAR(trial.diagnostics().pressure_work, total_work, 2e-7);
            EXPECT_NEAR(f.sum(energy_delta), total_work, 2e-6);
            f.flow.commit_ale(trial, f.motion);
            EXPECT_EQ(f.flow.state().time, dt);
        }
}

TEST(LowMachQbmmPlanarALETest, LinearClosedPistonRejectedPreviewPreservesAcceptedMotionInterval)
{
    const auto values = [](std::span<const double> data) { return std::vector<double>(data.begin(), data.end()); };
    const auto metadata = [](const MeshMotionDiagnostics& d)
    {
        const auto& q = d.mesh_quality;
        return std::tuple{d.old_surface_elevation, d.new_surface_elevation, d.time_step, d.old_geometry_epoch,
            d.new_geometry_epoch, d.maximum_absolute_gcl_residual, d.maximum_normalized_gcl_residual, d.trial_active,
            q.global_cell_count, q.global_face_count, q.minimum_cell_volume, q.minimum_face_area,
            q.minimum_normal_distance, q.maximum_growth_ratio, q.maximum_non_orthogonality_degrees, q.maximum_skewness,
            q.maximum_aspect_ratio};
    };
    for (const auto limiter : {SlopeLimiter::RealizabilityOnly, SlopeLimiter::TvdMc})
    {
        Piston f(Geometry::CartesianZ, {0., .5, 1.}, {}, 0., {}, limiter);
        f.initialize();
        f.advance(1.001);
        const auto& motion = f.motion;
        const auto old = values(motion.old_cell_volumes()), next = values(motion.new_cell_volumes()),
                   sweeps = values(motion.face_mesh_fluxes());
        const auto interval = metadata(motion.diagnostics());
        const auto epoch = f.mesh->geometry_epoch();
        EXPECT_EQ(motion.diagnostics().time_step, dt);
        EXPECT_EQ(motion.diagnostics().old_surface_elevation, 1.);
        EXPECT_EQ(motion.diagnostics().new_surface_elevation, 1.001);
        EXPECT_GT(f.sum(int(old != next)), 0.);
        EXPECT_GT(f.sum(int(std::ranges::any_of(sweeps, [](double w) { return w != 0.; }))), 0.);
        int calls_on_trial_geometry = 0;
        const bool owns_first_cell = f.mesh->num_owned_cells() && f.mesh->cell_geometry_global_id(0) == 0;
        f.viscosity_at_pressure = [&](double)
        {
            if (owns_first_cell && motion.has_active_trial())
            {
                ++calls_on_trial_geometry;
                return .01;
            }
            return 0.;
        };
        EXPECT_THROW((void) f.flow.preview_ale(dt / 2, f.motion, .999), std::exception);
        EXPECT_GT(f.sum(calls_on_trial_geometry), 0.);
        EXPECT_EQ(f.mesh->geometry_epoch(), epoch);
        EXPECT_FALSE(motion.has_active_trial());
        EXPECT_EQ(values(motion.old_cell_volumes()), old);
        EXPECT_EQ(values(motion.new_cell_volumes()), next);
        EXPECT_EQ(values(motion.face_mesh_fluxes()), sweeps);
        EXPECT_EQ(metadata(motion.diagnostics()), interval);
    }
}

TEST(LowMachQbmmPlanarALETest, PeriodicTopologyAndViscosityRejectWithoutPublishing)
{
    for (const auto geometry : {Geometry::PeriodicCartesianZ, Geometry::CartesianZ})
    {
        SCOPED_TRACE(static_cast<int>(geometry));
        Piston f(geometry, {0, .5, 1}, {}, geometry == Geometry::CartesianZ ? .01 : 0.);
        f.initialize();
        const auto retained = f.flow.preview(dt);
        const auto before = f.flow.serialize_qbmm_restart();
        EXPECT_THROW((void) f.flow.preview_ale(dt, f.motion, 1.01), std::exception);
        EXPECT_FALSE(f.motion.has_active_trial());
        EXPECT_EQ(f.flow.serialize_qbmm_restart(), before);
        f.flow.commit(retained);
        EXPECT_EQ(f.flow.state().time, dt);
    }
}

TEST(LowMachQbmmPlanarALETest, ReusedMotionAddressRejectsEarlierAuthorityOnTheSameMesh)
{
    Piston reference(Geometry::CartesianZ);
    reference.initialize();
    auto mesh = make_mesh(Geometry::CartesianZ, {0, 1});
    Flow flow(mesh, {reference.gas}, reference.options);
    flow.initialize(reference.flow.state());
    std::optional<Flow::PlanarMotion> motion;
    motion.emplace(mesh);
    const auto* address = std::addressof(*motion);
    const auto checkpoint = flow.checkpoint(*motion);
    const auto earlier = flow.preview_ale(dt, *motion, 1.001);
    motion.reset();
    motion.emplace(mesh);
    EXPECT_EQ(std::addressof(*motion), address);
    EXPECT_THROW(flow.commit_ale(earlier, *motion), std::exception);
    EXPECT_THROW(flow.restore(checkpoint, *motion), std::exception);
    EXPECT_EQ(flow.state().time, 0.);
    EXPECT_FALSE(motion->has_active_trial());

    const auto replacement = flow.preview_ale(dt, *motion, .999);
    flow.commit_ale(replacement, *motion);
    EXPECT_EQ(flow.state().time, dt);
    for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
        EXPECT_DOUBLE_EQ(mesh->cell_volume(static_cast<LO>(c)), .999);
}

TEST(LowMachQbmmPlanarALETest, ReusedSolverAddressRejectsEarlierCertificatesWithSameMotion)
{
    Piston reference(Geometry::CartesianZ);
    reference.initialize();
    for (const bool restore : {false, true})
    {
        SCOPED_TRACE(restore);
        auto mesh = make_mesh(Geometry::CartesianZ, {0, 1});
        Flow::PlanarMotion motion(mesh);
        std::optional<Flow> solver;
        solver.emplace(mesh, std::vector{reference.gas}, reference.options);
        solver->initialize(reference.flow.state());
        const auto* address = std::addressof(*solver);
        const auto checkpoint = solver->checkpoint(motion);
        const auto earlier = solver->preview_ale(dt, motion, 1.001);
        solver.reset();
        solver.emplace(mesh, std::vector{reference.gas}, reference.options);
        solver->initialize(reference.flow.state());
        EXPECT_EQ(std::addressof(*solver), address);
        EXPECT_THROW((void) solver->qbmm_report(earlier), std::exception);
        if (restore)
            EXPECT_THROW(solver->restore(checkpoint, motion), std::exception);
        else
            EXPECT_THROW(solver->commit_ale(earlier, motion), std::exception);
        EXPECT_EQ(solver->state().time, 0.);
        EXPECT_FALSE(motion.has_active_trial());
        const auto replacement = solver->preview_ale(dt, motion, .999);
        EXPECT_NO_THROW((void) solver->qbmm_report(replacement));
        solver->commit_ale(replacement, motion);
        EXPECT_EQ(solver->state().time, dt);
        for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
            EXPECT_DOUBLE_EQ(mesh->cell_volume(static_cast<LO>(c)), .999);
    }
}

void expect_same_endpoint(const Piston& a, const Piston& b)
{
    const auto& left = a.flow.state();
    const auto& right = b.flow.state();
    EXPECT_EQ(left.time, right.time);
    EXPECT_EQ(left.revision, right.revision);
    EXPECT_DOUBLE_EQ(left.thermodynamic_pressure, right.thermodynamic_pressure);
    EXPECT_EQ(left.qbmm_families, right.qbmm_families);
    ASSERT_EQ(left.cells.size(), right.cells.size());
    for (size_t i = 0; i < left.cells.size(); ++i)
    {
        const auto& l = left.cells[i];
        const auto& r = right.cells[i];
        const LO cell = static_cast<LO>(i);
        EXPECT_DOUBLE_EQ(a.mesh->cell_volume(cell), b.mesh->cell_volume(cell));
        EXPECT_EQ(a.mesh->cell_centroid(cell), b.mesh->cell_centroid(cell));
        EXPECT_DOUBLE_EQ(l.mechanical_pressure, r.mechanical_pressure);
        EXPECT_EQ(l.phase_numbers, r.phase_numbers);
        EXPECT_EQ(l.qbmm_shape, r.qbmm_shape);
        EXPECT_EQ(l.qbmm_kinetic_closure, r.qbmm_kinetic_closure);
        EXPECT_EQ(l.qbmm_kinetic_eos_volumes, r.qbmm_kinetic_eos_volumes);
        EXPECT_EQ(l.velocity, r.velocity);
        EXPECT_EQ(l.drift_velocity, r.drift_velocity);
        ASSERT_EQ(l.phases.size(), r.phases.size());
        for (std::size_t phase = 0; phase < l.phases.size(); ++phase)
        {
            EXPECT_EQ(l.phases[phase].moles, r.phases[phase].moles);
            EXPECT_DOUBLE_EQ(l.phases[phase].internal_energy, r.phases[phase].internal_energy);
            EXPECT_DOUBLE_EQ(l.phases[phase].temperature, r.phases[phase].temperature);
            EXPECT_DOUBLE_EQ(l.phases[phase].absolute_pressure, r.phases[phase].absolute_pressure);
        }
    }
    ASSERT_EQ(a.mesh->num_faces(), b.mesh->num_faces());
    for (size_t i = 0; i < a.mesh->num_faces(); ++i)
        EXPECT_DOUBLE_EQ(
            a.flow.volume_flux().local_value(static_cast<LO>(i)), b.flow.volume_flux().local_value(static_cast<LO>(i)));
}

TEST(LowMachQbmmPlanarALETest, LinearClosedPistonSuppliedSlipBalancesAndRestarts)
{
    constexpr double speed = 0.00025;
    const ArrReal edges{0., .25, .5, .75, 1.};
    const PlanarALEMeshMotionOptions motion_options{.deformation_start_elevation = .125};
    for (const auto limiter : {SlopeLimiter::RealizabilityOnly, SlopeLimiter::TvdMc})
    {
        SCOPED_TRACE(static_cast<int>(limiter));
        Piston live(Geometry::CartesianZ, edges, motion_options, 0., {}, limiter, true);
        live.initialize(speed);
        const auto trial = live.flow.preview_ale(dt, live.motion, 1.0001);
        double maximum_slip_volume_rate = 0.;
        for (size_t f = 0; f < live.mesh->num_owned_faces(); ++f)
        {
            const auto face = static_cast<LO>(f);
            const auto& receipt = trial.owned_phase_transport()[f];
            const auto& family = receipt.qbmm_flux[0]->kinetic.value();
            if (live.mesh->is_geometry_exterior_face(face))
            {
                EXPECT_EQ(family.slip_volume_flux, 0.);
                EXPECT_EQ(receipt.material_volume_flux, 0.);
                EXPECT_EQ(trial.owned_volume_flux()[f], receipt.mesh_volume_flux);
                continue;
            }

            const auto interior_drift = [&](LO cell)
            {
                const double z = live.mesh->cell_centroid(cell).z;
                return z > .25 && z < .75 ? speed : 0.;
            };
            const double owner_drift = interior_drift(live.mesh->owner_cell(face));
            const double neighbor_drift = interior_drift(live.mesh->neighbor_cell(face));
            const double slip_rate = .5 * (owner_drift + neighbor_drift) * live.mesh->face_area_vector(face).z;
            EXPECT_NEAR(family.slip_volume_flux, family.theta * slip_rate, 2e-15);
            EXPECT_NEAR(family.forward.drift_momentum_flux.z, family.forward.mass_flux * owner_drift, 2e-15);
            EXPECT_NEAR(family.backward.drift_momentum_flux.z, family.backward.mass_flux * neighbor_drift, 2e-15);
            maximum_slip_volume_rate = std::max(maximum_slip_volume_rate, std::abs(family.slip_volume_flux));
        }
        EXPECT_GT(live.maximum(maximum_slip_volume_rate), 1e-5);
        EXPECT_LE(trial.diagnostics().maximum_continuity_residual, live.options.continuity_tolerance);
        EXPECT_FALSE(live.motion.has_active_trial());
        EXPECT_EQ(live.flow.state().time, 0.);
        live.flow.commit_ale(trial, live.motion);

        const auto archive = live.archive();
        Piston shared_carrier(Geometry::CartesianZ, edges, motion_options, 0., {}, limiter);
        EXPECT_ANY_THROW(shared_carrier.restore(archive));
        Piston restored(Geometry::CartesianZ, edges, motion_options, 0., {}, limiter, true);
        restored.restore(archive);
        expect_same_endpoint(live, restored);
        live.advance(.9999);
        restored.advance(.9999);
        expect_same_endpoint(live, restored);
    }
}

TEST(LowMachQbmmPlanarALETest, RankLocalViscousRestartCandidateRejectsWithoutConsumingEarlierTrial)
{
    constexpr double archived_target = 1.002, accepted_target = .999, next_target = 1.001;
    Piston archived(Geometry::CartesianZ);
    archived.initialize();
    archived.advance(archived_target);
    const auto incoming = archived.archive();
    Piston receiver(Geometry::CartesianZ);
    receiver.initialize();
    receiver.advance(accepted_target);
    const auto accepted = receiver.archive();
    const auto earlier = receiver.flow.preview_ale(dt, receiver.motion, next_target);
    const auto earlier_report = receiver.flow.qbmm_report(earlier);
    Piston expected(Geometry::CartesianZ);
    expected.restore(accepted);

    const double archived_pressure = archived.flow.state().thermodynamic_pressure;
    const double receiver_pressure = receiver.flow.state().thermodynamic_pressure;
    ASSERT_LT(archived_pressure, receiver_pressure);
    const double threshold = .5 * (archived_pressure + receiver_pressure);
    const bool owns_cell = receiver.mesh->num_owned_cells() != 0;
    EXPECT_EQ(receiver.sum(owns_cell ? 1. : 0.), 1.);
    int positive_viscosity_evaluations = 0;
    auto original_viscosity = receiver.viscosity_at_pressure;
    receiver.viscosity_at_pressure = [&](double pressure)
    {
        // Only the real owner can reject, and only when its decoded candidate is sampled.
        if (!owns_cell || pressure >= threshold)
            return 0.;
        ++positive_viscosity_evaluations;
        return .01;
    };
    EXPECT_THROW(receiver.restore(incoming), std::exception);
    receiver.viscosity_at_pressure = std::move(original_viscosity);
    EXPECT_GT(receiver.sum(positive_viscosity_evaluations), 0);
    EXPECT_FALSE(receiver.motion.has_active_trial());
    EXPECT_EQ(receiver.archive(), accepted);
    expect_same_endpoint(receiver, expected);
    const auto retained = receiver.flow.qbmm_report(earlier);
    EXPECT_EQ(retained.provenance.preview_id, earlier_report.provenance.preview_id);
    EXPECT_EQ(retained.provenance.geometry_epoch, earlier_report.provenance.geometry_epoch);
    receiver.flow.commit_ale(earlier, receiver.motion);
    expected.advance(next_target);
    expect_same_endpoint(receiver, expected);
}

TEST(LowMachQbmmPlanarALETest, ChecksumValidWallFluxMismatchPreservesAcceptedEndpointAndEarlierTrial)
{
    constexpr double archived_target = 1.002, accepted_target = .999, next_target = 1.001;
    Piston archived(Geometry::CartesianZ);
    archived.initialize();
    archived.advance(archived_target);
    const auto valid = archived.archive();
    constexpr auto word = sizeof(std::uint64_t);
    // The v6 header has 20 words. Its single family stamp has four words.
    // Each owned cell has four carrier words, six thermal/drift words, one
    // species word, two number words and three shape words in this fixture.
    const auto flux_begin = word * (24 + 16 * archived.mesh->num_owned_cells());
    ASSERT_GE(valid.size(), flux_begin + word * (archived.mesh->num_owned_faces() + 2));
    ASSERT_EQ(valid[word], std::byte{6});
    Piston receiver(Geometry::CartesianZ);
    receiver.initialize();
    receiver.advance(accepted_target);
    const auto checkpoint = receiver.flow.checkpoint(receiver.motion);
    const auto accepted_bytes = receiver.archive();
    Piston accepted(Geometry::CartesianZ);
    accepted.restore(accepted_bytes);
    // Re-encoding a portable endpoint preserves the evidence for its nonzero accepted sweep.
    Piston reencoded(Geometry::CartesianZ);
    reencoded.restore(accepted.archive());
    expect_same_endpoint(accepted, reencoded);
    const auto earlier = receiver.flow.preview_ale(dt, receiver.motion, next_target);
    const auto earlier_report = receiver.flow.qbmm_report(earlier);
    const auto comm = archived.mesh->owned_cell_map()->getComm();
    for (const int normal_z : {-1, 0, 1})
    {
        SCOPED_TRACE(normal_z);
        // Alter one owned exterior receipt: stationary bottom, stationary side, or moving top.
        size_t face_index = archived.mesh->num_owned_faces();
        for (size_t f = 0; f < archived.mesh->num_owned_faces(); ++f)
        {
            const auto face = static_cast<LO>(f);
            if (!archived.mesh->is_geometry_exterior_face(face))
                continue;
            const double z = archived.mesh->face_area_vector(face).z;
            if ((z > 0) - (z < 0) == normal_z)
            {
                face_index = f;
                break;
            }
        }
        const int candidate = face_index < archived.mesh->num_owned_faces() ? comm->getRank() : comm->getSize();
        int owner = 0;
        Teuchos::reduceAll(*comm, Teuchos::REDUCE_MIN, 1, &candidate, &owner);
        ASSERT_LT(owner, comm->getSize());
        auto damaged = valid;
        damaged.resize(damaged.size() - 2 * word);
        if (comm->getRank() == owner)
        {
            const double magnitude = archived.flow.volume_flux().owned_value(static_cast<LO>(face_index));
            if (normal_z == 1)
                EXPECT_NEAR(magnitude, (archived_target - 1.) / dt, 1e-14);
            else
                EXPECT_EQ(magnitude, 0.);
            const auto position = damaged.begin() + flux_begin + word * face_index;
            std::vector<std::byte> encoded;
            RestartIO::append_restart_word(encoded, std::bit_cast<std::uint64_t>(magnitude));
            EXPECT_TRUE(std::equal(encoded.begin(), encoded.end(), position));
            encoded.clear();
            RestartIO::append_restart_word(encoded, std::bit_cast<std::uint64_t>(magnitude + .125));
            std::copy(encoded.begin(), encoded.end(), position);
        }
        RestartIO::append_restart_checksums(*comm, damaged);
        EXPECT_THROW(receiver.restore(damaged), std::exception);
        EXPECT_FALSE(receiver.motion.has_active_trial());
        EXPECT_EQ(receiver.archive(), accepted_bytes);
        expect_same_endpoint(receiver, accepted);
        const auto report = receiver.flow.qbmm_report(earlier);
        EXPECT_EQ(report.provenance.preview_id, earlier_report.provenance.preview_id);
        EXPECT_EQ(report.provenance.geometry_epoch, earlier_report.provenance.geometry_epoch);
        for (size_t i = 0; i < report.cells.size(); ++i)
            EXPECT_EQ(report.cells[i].bulk_volume_m3, earlier_report.cells[i].bulk_volume_m3);
    }
    receiver.flow.commit_ale(earlier, receiver.motion);
    reencoded.advance(next_target);
    expect_same_endpoint(receiver, reencoded);
    receiver.flow.restore(checkpoint, receiver.motion);
    // Checkpoint replay supplies the same sweep provenance to a new portable image.
    reencoded.restore(receiver.archive());
    expect_same_endpoint(receiver, accepted);
    expect_same_endpoint(receiver, reencoded);
}

TEST(LowMachQbmmPlanarALETest, PortableRestartContinuesFromOriginalReference)
{
    const char* writer = std::getenv("SIMPLEFLUID_Q7A_RESTART_WRITE");
    const char* reader = std::getenv("SIMPLEFLUID_Q7A_RESTART_READ");
    ASSERT_FALSE(writer && reader);
    constexpr double first_target = 1.002, next_target = .997;
    const ArrReal reference{0, .17, .55, 1};
    PlanarALEMeshMotionOptions options;
    options.deformation_start_elevation = .17;
    options.maximum_level_change = .02;
    Piston baseline(Geometry::CartesianZ, reference, options);
    const auto comm = baseline.mesh->owned_cell_map()->getComm();
    if (writer)
    {
        baseline.initialize();
        baseline.advance(first_target);
        RestartIO::write_restart(*comm, writer, ".first", baseline.archive());
        baseline.advance(next_target);
        RestartIO::write_restart(*comm, writer, ".next", baseline.archive());
        return;
    }
    if (reader)
    {
        baseline.restore(RestartIO::read_restart(*comm, reader, ".next"));
        Piston fresh(Geometry::CartesianZ, reference, options);
        fresh.restore(RestartIO::read_restart(*comm, reader, ".first"));
        fresh.advance(next_target);
        expect_same_endpoint(baseline, fresh);
        return;
    }

    baseline.initialize();
    Flow::Trial stale = baseline.flow.preview_ale(dt, baseline.motion, first_target);
    Piston different_authority(Geometry::CartesianZ, reference, options);
    EXPECT_THROW(baseline.flow.commit_ale(stale, different_authority.motion), std::exception);
    EXPECT_THROW(baseline.flow.commit(stale), std::exception);
    const auto other = baseline.flow.preview_ale(dt, baseline.motion, next_target);
    if (comm->getSize() > 1)
    {
        const auto& mixed = comm->getRank() == 0 ? stale : other;
        EXPECT_THROW(baseline.flow.commit_ale(mixed, baseline.motion), std::exception);
        EXPECT_THROW((void) baseline.flow.qbmm_report(mixed), std::exception);
    }
    EXPECT_EQ(baseline.flow.state().time, 0);
    baseline.flow.commit_ale(stale, baseline.motion);
    const auto first = baseline.archive();
    const auto saved = baseline.flow.checkpoint(baseline.motion);
    const auto first_report = baseline.flow.qbmm_report();
    EXPECT_EQ(first_report.receipt_history, Flow::QbmmReceiptHistory::Available);

    Piston fresh(Geometry::CartesianZ, reference, options);
    fresh.restore(first);
    expect_same_endpoint(baseline, fresh);
    expect_restored_motion_frame(fresh, first_target, stale.owned_volume_flux());
    const auto report = fresh.flow.qbmm_report();
    EXPECT_EQ(report.provenance.origin, Flow::QbmmStateOrigin::PortableRestart);
    EXPECT_EQ(report.receipt_history, Flow::QbmmReceiptHistory::UnavailableAfterPortableRestart);
    EXPECT_FALSE(report.interval);
    auto damaged = first;
    ASSERT_FALSE(damaged.empty());
    if (comm->getRank() == 0)
        damaged.pop_back();
    EXPECT_THROW(fresh.restore(damaged), std::exception);
    EXPECT_THROW(fresh.flow.restore_qbmm_restart(first, fresh.motion, "other target", target_revision), std::exception);
    EXPECT_THROW(
        fresh.flow.restore_qbmm_restart(first, fresh.motion, target_identity, target_revision + 1), std::exception);
    expect_same_endpoint(baseline, fresh);
    Piston wrong_reference(Geometry::CartesianZ, {0, .17, .56, 1}, options);
    EXPECT_THROW(wrong_reference.restore(first), std::exception);
    EXPECT_FALSE(wrong_reference.flow.initialized());
    auto changed_options = options;
    changed_options.deformation_start_elevation = .16;
    Piston wrong_options(Geometry::CartesianZ, reference, changed_options);
    EXPECT_THROW(wrong_options.restore(first), std::exception);
    EXPECT_FALSE(wrong_options.flow.initialized());

    const auto next = baseline.flow.preview_ale(dt, baseline.motion, next_target);
    baseline.flow.commit_ale(next, baseline.motion);
    fresh.advance(next_target);
    expect_same_endpoint(baseline, fresh);
    baseline.flow.restore(saved, baseline.motion);
    EXPECT_EQ(baseline.flow.state().time, dt);
    expect_restored_motion_frame(baseline, first_target, stale.owned_volume_flux());
    const auto restored_report = baseline.flow.qbmm_report();
    EXPECT_EQ(restored_report.receipt_history, Flow::QbmmReceiptHistory::Available);
    ASSERT_TRUE(restored_report.interval);
    ASSERT_TRUE(first_report.interval);
    EXPECT_EQ(restored_report.interval->preview_id, first_report.interval->preview_id);
    EXPECT_THROW(baseline.flow.commit_ale(next, baseline.motion), std::exception);
    baseline.advance(next_target);
    expect_same_endpoint(baseline, fresh);
}
} // namespace
