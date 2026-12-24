/** @file testLowMachTurbulence.cc
 * @brief Phase 5 verification for variable-density SST and SST-SAS turbulence inside LowMachMixtureSolver.
 */
#include "FVM/CellOperators.hh"
#include "FVM/MomentCorrectedGaussGradient.hh"
#include "FVM/VectorLaplacian.hh"
#include "geometry/MeshHandle.hh"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "solvers/LowMachMixtureSolver.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "solvers/ThermalStepParticipant.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_CommHelpers.hpp>
#include <Teuchos_DefaultComm.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
namespace
{
const auto environment = testing::AddGlobalTestEnvironment(new utils_test::KokkosEnvironment);

using Flow = LowMachMixtureSolver;
using Coupler = ReactingMixtureCoupler;
using Pack = Flow::Pack;
using Mesh = Flow::Mesh;
using LO = Pack::local_ordinal_type;
using Vector = Flow::Vector;
using WallCondition = Flow::WallVelocityCondition;

constexpr double kRefPressure = 100000.0;
constexpr double kRefTemperature = 300.0;
constexpr double kGasConstant = 8.0;
constexpr double kGasCv = 20.0;
constexpr SpeciesId kSpeciesA = 1;
constexpr SpeciesId kSpeciesB = 2;

int world_ranks()
{
    return Tpetra::getDefaultComm()->getSize();
}

int my_rank()
{
    return Tpetra::getDefaultComm()->getRank();
}

template<class M, class T> T global_reduce(const M& mesh, T local, Teuchos::EReductionType op = Teuchos::REDUCE_SUM)
{
    T out{};
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), op, 1, &local, &out);
    return out;
}

std::shared_ptr<Mesh> make_box_mesh(ArrReal x, ArrReal y, ArrReal z, std::array<std::size_t, 3> partitions,
    bool periodic_x = false, bool allow_empty = true)
{
    Mesh::DistributionOptions dist;
    dist.allow_empty_partitions = allow_empty;
    dist.orthogonal_partitions = partitions;
    return std::make_shared<Mesh>(
        std::make_shared<Mesh::Cartesian>(
            Vec3D<ArrReal>{std::move(x), std::move(y), std::move(z)}, Vec3D<bool>{periodic_x, false, false}),
        dist);
}

class LowMachTurbulenceTest : public testing::Test
{
    void SetUp() override
    {
        if (const auto* expected = std::getenv("SIMPLEFLUID_LOW_MACH_TURBULENCE_RANKS"))
            ASSERT_EQ(world_ranks(), std::stoi(expected));
        RecordProperty("mpi_ranks", world_ranks());
    }
};

struct GasMixtureSetup
{
    std::shared_ptr<Mesh> mesh;
    std::shared_ptr<const SpeciesCatalog> catalog;
    std::shared_ptr<const ReactionMechanism> mechanism;
    std::shared_ptr<const MixtureThermodynamics> eos;
    std::optional<ThermalLawIdentity> identity;
    Flow::Options options;
    std::shared_ptr<Flow> flow;

    static GasMixtureSetup create(std::shared_ptr<Mesh> grid, Flow::Options flow_opts, double molar_mass_a = 0.024,
        double molar_mass_b = 0.072, double viscosity = 0.02, double conductivity = 0.0, bool qbmm = false,
        std::function<void(std::size_t, const Vector&, Flow::CellState&, double)> init_cell = {})
    {
        GasMixtureSetup s;
        s.mesh = std::move(grid);
        s.catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
            {kSpeciesA, "a", molar_mass_a, {{"A", 1}}, {qbmm ? SpeciesPhase::Dispersed : SpeciesPhase::Resolved}},
            {kSpeciesB, "b", molar_mass_b, {{"B", 1}}, {SpeciesPhase::Resolved}}});
        s.mechanism = std::make_shared<const ReactionMechanism>(
            s.catalog, std::vector<ReactionDefinition>{}, EnergyConvention::SensibleEnergy);
        s.eos = make_ideal_gas_mixture(s.catalog,
            std::vector<IdealGasCaloricSpecies>{{kGasCv, kRefTemperature, kGasCv * kRefTemperature},
                {kGasCv, kRefTemperature, kGasCv * kRefTemperature}},
            {20.0, 2000.0, 1000.0, 2000000.0}, EnergyConvention::SensibleEnergy, kGasConstant,
            [viscosity, conductivity](double, double, std::span<const double>)
            { return std::pair{viscosity, conductivity}; });
        s.identity = ThermalLawIdentity{"turb-test-ideal-gas", 1, s.catalog->fingerprint()};
        s.options = std::move(flow_opts);
        if (qbmm)
        {
            s.options.phase_roles = {{Flow::PhaseRole::DispersedGas, "bubbles"}};
            s.options.qbmm_families = {std::make_shared<const QbmmPopulationSchema>(s.catalog, s.catalog->fingerprint(),
                "bubbles", s.options.phase_roles[0], 0.001,
                std::vector<QbmmMassFraction>{{kSpeciesA, 1.0}, {kSpeciesB, 0.0}})};
            s.options.qbmm_eos_law_identities = {*s.identity};
        }
        else if (s.options.phase_roles.empty())
        {
            s.options.phase_roles = {{Flow::PhaseRole::BulkGas, "gas"}};
        }

        s.flow = std::make_shared<Flow>(s.mesh, std::vector{s.eos}, s.options);
        Flow::State state;
        state.thermodynamic_pressure = kRefPressure;
        state.time = 0.0;
        if (!s.options.qbmm_families.empty())
            state.qbmm_families = {Flow::qbmm_family_stamp(*s.options.qbmm_families.front())};
        for (std::size_t c = 0; c < s.mesh->num_owned_cells(); ++c)
        {
            const LO lid = static_cast<LO>(c);
            const double vol = s.mesh->cell_volume(lid);
            const auto pt = s.mesh->cell_centroid(lid);
            auto& cell = state.cells.emplace_back();
            const double total_moles = kRefPressure * vol / (kGasConstant * kRefTemperature);
            cell.phases = {
                {s.eos, {total_moles, 0.0}, kRefPressure, total_moles * kGasCv * kRefTemperature, kRefTemperature}};
            if (!state.qbmm_families.empty())
            {
                const double w = total_moles * molar_mass_a / 0.005;
                cell.phase_numbers = {3.0 * w};
                cell.qbmm_shape = {QbmmShapeState{11.0 * w, 29.0 * w}};
            }
            if (init_cell)
                init_cell(c, pt, cell, vol);
        }
        s.flow->initialize(std::move(state));
        return s;
    }

    ReactingMixtureOptions reacting_options() const
    {
        ReactingMixtureOptions ropts;
        ropts.mechanism = mechanism;
        ropts.phases = {{SpeciesPhase::Resolved, "", {}}};
        ropts.maximum_correctors = 25;
        ropts.source_relative_tolerance = 1.0e-10;
        return ropts;
    }
};

struct LiquidMixtureSetup
{
    std::shared_ptr<Mesh> mesh;
    std::shared_ptr<const SpeciesCatalog> catalog;
    std::shared_ptr<const ReactionMechanism> mechanism;
    std::shared_ptr<const MixtureThermodynamics> liquid;
    std::shared_ptr<const MixtureThermodynamics> gas;
    Flow::Options options;
    std::shared_ptr<Flow> flow;
    bool gas_only = false;

    static LiquidMixtureSetup create(std::shared_ptr<Mesh> grid, Flow::Options opts, double T0 = 300.0,
        double rho0 = 1000.0, double cp = 4000.0, double expansion = 0.0, double compressibility = 0.0,
        double viscosity = 0.01, double conductivity = 0.0,
        std::function<void(std::size_t, const Vector&, Flow::CellState&, double)> init_cell = {},
        bool gas_occupied_only = false)
    {
        LiquidMixtureSetup s;
        s.mesh = std::move(grid);
        s.gas_only = gas_occupied_only;
        s.catalog = std::make_shared<const SpeciesCatalog>(
            std::vector<SpeciesDefinition>{{kSpeciesA, "water", 0.020, {{"H2O", 1}}, {SpeciesPhase::Liquid}},
                {kSpeciesB, "tracer", 0.020, {{"N2", 1}}, {SpeciesPhase::Dissolved, SpeciesPhase::Resolved}}});
        s.mechanism = std::make_shared<const ReactionMechanism>(
            s.catalog, std::vector<ReactionDefinition>{}, EnergyConvention::SensibleEnergy);
        const ThermodynamicBounds bounds{20.0, 2000.0, 1000.0, 2000000.0};
        s.liquid = make_linear_compressible_mixture_liquid(
            s.catalog, bounds,
            [T0, rho0, cp, expansion, compressibility, viscosity, conductivity](std::span<const double>)
            {
                return LinearCompressibleMixtureLiquid{
                    T0, kRefPressure, rho0, cp, expansion, compressibility, 0.0, viscosity, conductivity};
            },
            EnergyConvention::SensibleEnergy);
        s.gas = make_ideal_gas_mixture(s.catalog,
            std::vector<IdealGasCaloricSpecies>{{kGasCv, T0, kGasCv * T0}, {kGasCv, T0, kGasCv * T0}}, bounds,
            EnergyConvention::SensibleEnergy, kGasConstant,
            [viscosity, conductivity](double, double, std::span<const double>)
            { return std::pair{viscosity, conductivity}; });

        opts.minimum_pressure = 1000.0;
        opts.maximum_pressure = 2000000.0;
        opts.phase_roles = {{Flow::PhaseRole::BulkLiquid, "liquid"}, {Flow::PhaseRole::BulkGas, "gas"}};
        s.options = std::move(opts);
        s.flow = std::make_shared<Flow>(s.mesh, std::vector{s.liquid, s.gas}, s.options);

        Flow::State state;
        state.thermodynamic_pressure = kRefPressure;
        state.time = 0.0;
        for (std::size_t c = 0; c < s.mesh->num_owned_cells(); ++c)
        {
            const LO lid = static_cast<LO>(c);
            const double vol = s.mesh->cell_volume(lid);
            const auto pt = s.mesh->cell_centroid(lid);
            auto& cell = state.cells.emplace_back();
            if (gas_occupied_only)
            {
                const double total_moles = kRefPressure * vol / (kGasConstant * T0);
                cell.phases = {{s.liquid, {0.0, 0.0}, kRefPressure, 0.0, 0.0},
                    {s.gas, {0.0, total_moles}, kRefPressure, total_moles * kGasCv * T0, T0}};
            }
            else
            {
                const double ml = rho0 * vol;
                cell.phases = {
                    {s.liquid, {ml / 0.020, 0.0}, kRefPressure, 0.0, T0}, {s.gas, {0.0, 0.0}, kRefPressure, 0.0, 0.0}};
            }
            if (init_cell)
                init_cell(c, pt, cell, vol);
        }
        s.flow->initialize(std::move(state));
        return s;
    }

    ReactingMixtureOptions reacting_options() const
    {
        ReactingMixtureOptions ropts;
        ropts.mechanism = mechanism;
        ropts.phases = {{SpeciesPhase::Liquid, {}, {SpeciesPhase::Liquid, SpeciesPhase::Dissolved}},
            {SpeciesPhase::Resolved, "", {}}};
        ropts.liquid_phase = 0;
        ropts.heat_phase = gas_only ? 1 : 0;
        ropts.maximum_correctors = 25;
        ropts.source_relative_tolerance = 1.0e-10;
        return ropts;
    }
};

Flow::Options base_flow_options()
{
    Flow::Options opts;
    opts.minimum_pressure = 1000.0;
    opts.maximum_pressure = 2000000.0;
    opts.linear.preconditioner = LinearPreconditioner::None;
    opts.linear.tolerance = 1.0e-12;
    opts.thermal_relative_tolerance = 1.0e-11;
    opts.conservation_relative_tolerance = 1.0e-10;
    opts.volume_relative_tolerance = 1.0e-10;
    opts.maximum_correctors = 25;
    return opts;
}

void attach_box_walls(Flow::Options& opts, bool periodic_x = false, WallCondition zmin_cond = WallCondition::NoSlip,
    WallCondition zmax_cond = WallCondition::NoSlip, WallCondition side_cond = WallCondition::NoSlip)
{
    opts.wall_momentum.policy = Flow::WallMomentumPolicy::PhysicalViscousWalls;
    opts.wall_momentum.patches.clear();
    if (!periodic_x)
    {
        opts.wall_momentum.patches["xmin"] = {.condition = side_cond};
        opts.wall_momentum.patches["xmax"] = {.condition = side_cond};
    }
    opts.wall_momentum.patches["ymin"] = {.condition = side_cond};
    opts.wall_momentum.patches["ymax"] = {.condition = side_cond};
    opts.wall_momentum.patches["zmin"] = {.condition = zmin_cond};
    opts.wall_momentum.patches["zmax"] = {.condition = zmax_cond};
}

double fluid_internal_energy(const Mesh& mesh, const Flow::State& state)
{
    double local = 0.0;
    for (const auto& cell : state.cells)
        for (const auto& phase : cell.phases)
            local += phase.internal_energy;
    return global_reduce(mesh, local);
}

struct PrescribedFluxParticipant final : public ThermalStepParticipant<Pack>
{
    struct Saved final : State
    {
        double time = 0.0;
        double dt = 0.0;
        double trial_outward_energy = 0.0;
        double committed_outward_energy = 0.0;
        int commits = 0;
        std::vector<double> guess;
    };

    PrescribedFluxParticipant(std::vector<std::string> patches, double flux_out_w_per_m2, int fail_rank = -1)
        : d_patches(std::move(patches)), d_flux(flux_out_w_per_m2), d_fail_rank(fail_rank)
    {
    }

    std::string configuration_signature() const override { return "turb-test-prescribed-flux"; }
    SP<const State> capture_state() const override { return std::make_shared<const Saved>(d_state); }
    void restore_state(const State& state) override { d_state = dynamic_cast<const Saved&>(state); }

    void begin_substep(scalar_type time, scalar_type time_step) override
    {
        d_state.time = time;
        d_state.dt = time_step;
        d_state.trial_outward_energy = 0.0;
    }

    SP<const boundary_cache_type> preview_trial(SP<const mesh_type> mesh, const field_type& guess) override
    {
        const auto view = guess.owned_read_view();
        d_state.guess.resize(mesh->num_owned_cells());
        for (std::size_t c = 0; c < d_state.guess.size(); ++c)
            d_state.guess[c] = view(static_cast<LO>(c), 0);

        auto cache = std::make_shared<boundary_cache_type>();
        cache->mesh = mesh;
        double local_power = 0.0;
        for (const auto& [id, batch] : mesh->boundary_batches())
        {
            if (std::ranges::find(d_patches, mesh->boundary_batch_name(id)) == d_patches.end())
                continue;
            cache->value[id] = Arr<double>(batch.face_lids.size(), d_flux);
            for (const auto face : batch.face_lids)
                if (mesh->is_owned_face(face) && mesh->is_owned_cell(mesh->owner_cell(face)))
                    local_power += mesh->face_area(face) * d_flux;
        }
        double global_power = 0.0;
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_power, &global_power);
        d_state.trial_outward_energy = global_power * d_state.dt;
        if (d_throw_in_preview && mesh->owned_cell_map()->getComm()->getRank() == d_fail_rank)
            throw std::runtime_error("Injected late failure inside preview_trial.");
        return cache;
    }

    scalar_type residual(const field_type& solved) const override
    {
        double local = 0.0, global = 0.0;
        const auto view = solved.owned_read_view();
        for (std::size_t c = 0; c < d_state.guess.size(); ++c)
            local = std::max(local, std::abs(view(static_cast<LO>(c), 0) - d_state.guess[c]) / 1.0e-10);
        Teuchos::reduceAll(*solved.mesh().owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local, &global);
        if (d_throw_in_residual && solved.mesh().owned_cell_map()->getComm()->getRank() == d_fail_rank)
            throw std::runtime_error("Injected late failure after projection inside residual.");
        return global;
    }

    void validate_commit() const override
    {
        if (d_throw_in_validate && Tpetra::getDefaultComm()->getRank() == d_fail_rank)
            throw std::runtime_error("Injected failure inside validate_commit.");
    }

    void commit() noexcept override
    {
        d_state.committed_outward_energy += d_state.trial_outward_energy;
        ++d_state.commits;
    }

    void arm(bool in_preview, bool in_residual, bool in_validate)
    {
        d_throw_in_preview = in_preview;
        d_throw_in_residual = in_residual;
        d_throw_in_validate = in_validate;
    }

    double committed_outward_energy() const noexcept { return d_state.committed_outward_energy; }

private:
    std::vector<std::string> d_patches;
    double d_flux = 0.0;
    int d_fail_rank = -1;
    bool d_throw_in_preview = false;
    bool d_throw_in_residual = false;
    bool d_throw_in_validate = false;
    Saved d_state;
};

void expect_turbulence_diagnostics_eq(const Flow::TurbulenceDiagnostics& a, const Flow::TurbulenceDiagnostics& b)
{
    EXPECT_EQ(a.model, b.model);
    EXPECT_EQ(a.wall_treatment, b.wall_treatment);
    EXPECT_EQ(a.geometry_epoch, b.geometry_epoch);
    EXPECT_EQ(a.wall_distance_epoch, b.wall_distance_epoch);
    EXPECT_EQ(a.sas_active, b.sas_active);
    EXPECT_DOUBLE_EQ(a.min_k, b.min_k);
    EXPECT_DOUBLE_EQ(a.max_k, b.max_k);
    EXPECT_DOUBLE_EQ(a.min_omega, b.min_omega);
    EXPECT_DOUBLE_EQ(a.max_omega, b.max_omega);
    EXPECT_DOUBLE_EQ(a.min_mu_t, b.min_mu_t);
    EXPECT_DOUBLE_EQ(a.max_mu_t, b.max_mu_t);
    EXPECT_DOUBLE_EQ(a.min_k_t, b.min_k_t);
    EXPECT_DOUBLE_EQ(a.max_k_t, b.max_k_t);
    EXPECT_DOUBLE_EQ(a.min_wall_distance, b.min_wall_distance);
    EXPECT_DOUBLE_EQ(a.max_wall_distance, b.max_wall_distance);
    EXPECT_DOUBLE_EQ(a.reynolds_stress_impulse.x, b.reynolds_stress_impulse.x);
    EXPECT_DOUBLE_EQ(a.reynolds_stress_impulse.y, b.reynolds_stress_impulse.y);
    EXPECT_DOUBLE_EQ(a.reynolds_stress_impulse.z, b.reynolds_stress_impulse.z);
    EXPECT_DOUBLE_EQ(a.integrated_turbulent_fourier_exchange_j, b.integrated_turbulent_fourier_exchange_j);
    EXPECT_DOUBLE_EQ(a.sas.max_source, b.sas.max_source);
    EXPECT_DOUBLE_EQ(a.sas.volume_integrated_source, b.sas.volume_integrated_source);
    EXPECT_EQ(a.cells, b.cells);
}

void expect_exact_state_parity(const Flow::State& a, const Flow::State& b)
{
    EXPECT_DOUBLE_EQ(a.time, b.time);
    EXPECT_DOUBLE_EQ(a.thermodynamic_pressure, b.thermodynamic_pressure);
    ASSERT_EQ(a.cells.size(), b.cells.size());
    for (std::size_t c = 0; c < a.cells.size(); ++c)
    {
        EXPECT_DOUBLE_EQ(a.cells[c].velocity.x, b.cells[c].velocity.x);
        EXPECT_DOUBLE_EQ(a.cells[c].velocity.y, b.cells[c].velocity.y);
        EXPECT_DOUBLE_EQ(a.cells[c].velocity.z, b.cells[c].velocity.z);
        EXPECT_DOUBLE_EQ(a.cells[c].mechanical_pressure, b.cells[c].mechanical_pressure);
        EXPECT_EQ(a.cells[c].turbulent_kinetic_energy, b.cells[c].turbulent_kinetic_energy);
        EXPECT_EQ(a.cells[c].specific_dissipation_rate, b.cells[c].specific_dissipation_rate);
        ASSERT_EQ(a.cells[c].phases.size(), b.cells[c].phases.size());
        for (std::size_t p = 0; p < a.cells[c].phases.size(); ++p)
        {
            EXPECT_DOUBLE_EQ(a.cells[c].phases[p].temperature, b.cells[c].phases[p].temperature);
            EXPECT_DOUBLE_EQ(a.cells[c].phases[p].internal_energy, b.cells[c].phases[p].internal_energy);
            EXPECT_EQ(a.cells[c].phases[p].moles, b.cells[c].phases[p].moles);
        }
    }
}

TEST_F(LowMachTurbulenceTest, DisabledMatchesLaminarZeroOverheadAndRejectsCellFields)
{
    const std::array<std::size_t, 3> part{1, 1, static_cast<std::size_t>(world_ranks())};
    auto init_vel = [](std::size_t, const Vector& p, Flow::CellState& cell, double)
    { cell.velocity = {0.2 * p.z, 0.0, 0.0}; };

    // Fixed grid parity
    {
        auto m_def = make_box_mesh({0.0, 0.5, 1.0}, {0.0, 1.0}, {0.0, 0.5, 1.0}, part);
        auto m_lam = make_box_mesh({0.0, 0.5, 1.0}, {0.0, 1.0}, {0.0, 0.5, 1.0}, part);
        auto o_def = base_flow_options();
        attach_box_walls(o_def, false, WallCondition::NoSlip, WallCondition::NoSlip, WallCondition::Slip);
        auto o_lam = o_def;
        o_lam.turbulence.model = TurbulenceModelType::Laminar;
        auto s_def = GasMixtureSetup::create(m_def, o_def, 0.024, 0.024, 0.02, 0.0, false, init_vel);
        auto s_lam = GasMixtureSetup::create(m_lam, o_lam, 0.024, 0.024, 0.02, 0.0, false, init_vel);
        const auto d_def = s_def.flow->advance(0.1);
        const auto d_lam = s_lam.flow->advance(0.1);
        EXPECT_FALSE(d_def.turbulence.has_value());
        EXPECT_FALSE(d_lam.turbulence.has_value());
        expect_exact_state_parity(s_def.flow->state(), s_lam.flow->state());
        for (const auto& cell : s_lam.flow->state().cells)
        {
            EXPECT_FALSE(cell.turbulent_kinetic_energy.has_value());
            EXPECT_FALSE(cell.specific_dissipation_rate.has_value());
        }
    }

    // Moving planar ALE parity
    {
        auto m_def = make_box_mesh({0.0, 0.5, 1.0}, {0.0, 1.0}, {0.0, 0.5, 1.0}, part);
        auto m_lam = make_box_mesh({0.0, 0.5, 1.0}, {0.0, 1.0}, {0.0, 0.5, 1.0}, part);
        auto o_def = base_flow_options();
        attach_box_walls(o_def, false, WallCondition::NoSlip, WallCondition::MovingCapNoSlip, WallCondition::Slip);
        auto o_lam = o_def;
        o_lam.turbulence.model = TurbulenceModelType::Laminar;
        auto s_def =
            LiquidMixtureSetup::create(m_def, o_def, 300.0, 1000.0, 4000.0, 0.0, 0.0, 0.02, 0.0, init_vel, true);
        auto s_lam =
            LiquidMixtureSetup::create(m_lam, o_lam, 300.0, 1000.0, 4000.0, 0.0, 0.0, 0.02, 0.0, init_vel, true);
        auto r_def = s_def.reacting_options();
        r_def.planar_motion = std::make_shared<MixturePlanarMotionProvider>(MixturePlanarMotionProvider{
            m_def, {}, "laminar-parity-lid", 1, [](double t, double dt) { return 1.0 + 0.1 * (t + dt); }});
        auto r_lam = s_lam.reacting_options();
        r_lam.planar_motion = std::make_shared<MixturePlanarMotionProvider>(MixturePlanarMotionProvider{
            m_lam, {}, "laminar-parity-lid", 1, [](double t, double dt) { return 1.0 + 0.1 * (t + dt); }});
        Coupler c_def(s_def.flow, r_def);
        Coupler c_lam(s_lam.flow, r_lam);
        const auto cd_def = c_def.advance(0.1);
        const auto cd_lam = c_lam.advance(0.1);
        EXPECT_FALSE(cd_def.flow.turbulence.has_value());
        EXPECT_FALSE(cd_lam.flow.turbulence.has_value());
        expect_exact_state_parity(s_def.flow->state(), s_lam.flow->state());
    }

    // Negative control: cell turbulence state rejected when Laminar, non-positive rejected when active
    if (world_ranks() <= 2)
    {
        auto m_bad = make_box_mesh({0.0, 1.0}, {0.0, 1.0}, {0.0, 0.5, 1.0}, part);
        auto o_lam = base_flow_options();
        attach_box_walls(o_lam, false, WallCondition::NoSlip, WallCondition::NoSlip, WallCondition::Slip);
        EXPECT_THROW((void) GasMixtureSetup::create(m_bad, o_lam, 0.024, 0.024, 0.02, 0.0, false,
                         [](std::size_t c, const Vector&, Flow::CellState& cell, double)
                         {
                             if (c == 0)
                                 cell.turbulent_kinetic_energy = 1.0;
                         }),
            std::exception);

        auto o_sst = o_lam;
        o_sst.turbulence.model = TurbulenceModelType::SSTKOmega;
        o_sst.turbulence.initial_wall_distance = 0.25;
        EXPECT_THROW((void) GasMixtureSetup::create(m_bad, o_sst, 0.024, 0.024, 0.02, 0.0, false,
                         [](std::size_t c, const Vector&, Flow::CellState& cell, double)
                         {
                             if (c == 0)
                                 cell.specific_dissipation_rate = -1.0;
                         }),
            std::exception);
    }
}

TEST_F(LowMachTurbulenceTest, UniformTurbulencePreservesConstantStateAcrossDensityAndPlanarALE)
{
    const double k0 = 2.4;
    const double w0 = 3.5;
    auto make_turb_opts = [&](bool moving_cap)
    {
        auto opts = base_flow_options();
        attach_box_walls(opts, false, WallCondition::Slip,
            moving_cap ? WallCondition::MovingCapNoSlip : WallCondition::Slip, WallCondition::Slip);
        opts.turbulence.model = TurbulenceModelType::SSTKOmega;
        opts.turbulence.wall_treatment = TurbulenceWallTreatmentType::None;
        opts.turbulence.initial_wall_distance = 0.5;
        opts.turbulence.initial_turbulent_kinetic_energy = k0;
        opts.turbulence.initial_specific_dissipation_rate = w0;
        opts.turbulence.include_isotropic_reynolds_stress = true;
        return opts;
    };

    // 2a: Density change under uniform volumetric heating compares 1-cell reference with partitioned multi-cell mesh
    {
        const std::array<std::size_t, 3> ref_part{1, 1, static_cast<std::size_t>(world_ranks())};
        auto m1 = make_box_mesh({0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}, ref_part);
        auto mn = make_box_mesh(
            {0.0, 0.5, 1.0}, {0.0, 0.5, 1.0}, {0.0, 0.5, 1.0}, {1, 1, static_cast<std::size_t>(world_ranks())});
        auto s1 =
            LiquidMixtureSetup::create(m1, make_turb_opts(false), 300.0, 1000.0, 4000.0, 0.0, 0.0, 0.02, 0.0, {}, true);
        auto sn =
            LiquidMixtureSetup::create(mn, make_turb_opts(false), 300.0, 1000.0, 4000.0, 0.0, 0.0, 0.02, 0.0, {}, true);

        auto heat_ropts = [](const LiquidMixtureSetup& s)
        {
            auto r = s.reacting_options();
            r.source_identity = "uniform-volumetric-heat";
            r.source = [](const CoupledReactionContext& ctx, double dt)
            {
                ReactionSourceInput in;
                in.heat.integratedEnergy = 5.0e4 * ctx.reaction.environment.bulkVolume * dt;
                return in;
            };
            return r;
        };
        Coupler c1(s1.flow, heat_ropts(s1));
        Coupler cn(sn.flow, heat_ropts(sn));

        for (int step = 0; step < 3; ++step)
        {
            const auto d1 = c1.advance(0.05);
            const auto dn = cn.advance(0.05);
            ASSERT_TRUE(d1.flow.turbulence.has_value());
            ASSERT_TRUE(dn.flow.turbulence.has_value());
            const auto& t1 = *d1.flow.turbulence;
            const auto& tn = *dn.flow.turbulence;
            EXPECT_NEAR(tn.max_k - tn.min_k, 0.0, 1.0e-12);
            EXPECT_NEAR(tn.max_omega - tn.min_omega, 0.0, 1.0e-12);
            EXPECT_NEAR(tn.min_k, t1.min_k, 1.0e-12);
            EXPECT_NEAR(tn.min_omega, t1.min_omega, 1.0e-12);
            EXPECT_LT(tn.reynolds_stress_impulse_magnitude, 1.0e-12);
            for (std::size_t c = 0; c < sn.flow->state().cells.size(); ++c)
            {
                EXPECT_DOUBLE_EQ(*sn.flow->state().cells[c].turbulent_kinetic_energy, tn.cells.k[c]);
                EXPECT_DOUBLE_EQ(*sn.flow->state().cells[c].specific_dissipation_rate, tn.cells.omega[c]);
            }
        }
    }

    // 2b: Moving planar ALE expansion followed by compression preserves spatially uniform (k, omega)
    // across partitioned lateral cells and matches a 1-cell reference identically; 2-layer MovingCapNoSlip matches
    // 1x1x2.
    {
        const std::array<std::size_t, 3> lat_part{static_cast<std::size_t>(world_ranks()), 1, 1};
        const std::array<std::size_t, 3> ref_part{1, 1, static_cast<std::size_t>(world_ranks())};
        auto m1 = make_box_mesh({0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}, ref_part);
        auto mn = make_box_mesh({0.0, 0.25, 0.5, 0.75, 1.0}, {0.0, 0.5, 1.0}, {0.0, 1.0}, lat_part);
        auto make_ale = [](std::shared_ptr<Mesh> gm)
        {
            return std::make_shared<MixturePlanarMotionProvider>(
                MixturePlanarMotionProvider{std::move(gm), {}, "uniform-turb-ale", 1, [](double t, double dt)
                    {
                        const double t1 = t + dt;
                        return t1 <= 0.12 ? 1.0 + 0.4 * t1 : 1.0 + 0.4 * 0.12 - 0.2 * (t1 - 0.12);
                    }});
        };
        auto s1 =
            LiquidMixtureSetup::create(m1, make_turb_opts(true), 300.0, 1000.0, 4000.0, 0.0, 0.0, 0.02, 0.0, {}, true);
        auto sn =
            LiquidMixtureSetup::create(mn, make_turb_opts(true), 300.0, 1000.0, 4000.0, 0.0, 0.0, 0.02, 0.0, {}, true);
        auto r1 = s1.reacting_options();
        auto rn = sn.reacting_options();
        r1.planar_motion = make_ale(m1);
        rn.planar_motion = make_ale(mn);
        Coupler c1(s1.flow, r1);
        Coupler cn(sn.flow, rn);
        for (int step = 0; step < 3; ++step)
        {
            const auto d1 = c1.advance(0.05);
            const auto dn = cn.advance(0.05);
            ASSERT_TRUE(d1.flow.turbulence.has_value());
            ASSERT_TRUE(dn.flow.turbulence.has_value());
            const auto& t1 = *d1.flow.turbulence;
            const auto& tn = *dn.flow.turbulence;
            EXPECT_NEAR(tn.max_k - tn.min_k, 0.0, 1.0e-11);
            EXPECT_NEAR(tn.max_omega - tn.min_omega, 0.0, 1.0e-11);
            EXPECT_NEAR(tn.max_mu_t - tn.min_mu_t, 0.0, 1.0e-11);
            EXPECT_NEAR(tn.min_k, t1.min_k, 1.0e-11);
            EXPECT_NEAR(tn.min_omega, t1.min_omega, 1.0e-11);
            EXPECT_NEAR(dn.flow.mass_error, 0.0, 1.0e-12);
        }
    }
}

TEST_F(LowMachTurbulenceTest, TinyWallNormalImpulseStillRequiresConvergedDeviatoricStress)
{
    const auto ranks = static_cast<std::size_t>(world_ranks());
    auto mesh = make_box_mesh({0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}, {ranks, 1, 1});
    auto opts = base_flow_options();
    attach_box_walls(opts, false, WallCondition::Slip, WallCondition::Slip, WallCondition::Slip);
    constexpr double k = 0.5, omega = 2.0, dt = 0.1, molar_mass = 0.024;
    opts.turbulence.model = TurbulenceModelType::SSTKOmega;
    opts.turbulence.initial_wall_distance = 0.5;
    opts.turbulence.initial_turbulent_kinetic_energy = k;
    opts.turbulence.initial_specific_dissipation_rate = omega;
    opts.turbulence.include_isotropic_reynolds_stress = false;

    // A single unit cube has no interior pressure correction. Each y wall contributes
    // -(4/3) mu_t u_y / (1/2), with mu_t = rho k/omega for the accepted resting state.
    constexpr double mass = kRefPressure * molar_mass / (kGasConstant * kRefTemperature);
    constexpr double impulse = mass * 1.0e-15;
    constexpr double expected = impulse / (mass * (1.0 + (16.0 / 3.0) * (k / omega) * dt));
    std::vector<Flow::CellSources> sources(mesh->num_owned_cells());
    for (auto& source : sources)
        source.momentum.y = impulse;

    auto setup = GasMixtureSetup::create(mesh, opts, molar_mass, molar_mass, 0.0);
    const auto diag = setup.flow->advance(dt, sources);
    EXPECT_GT(diag.correctors, 1);
    for (const auto& cell : setup.flow->state().cells)
        EXPECT_NEAR(cell.velocity.y, expected, 1.0e-10 * expected);
    EXPECT_NEAR(diag.wall_viscous_impulse.y, mass * expected - impulse, 1.0e-10 * impulse);

    opts.maximum_correctors = 1;
    auto limited = GasMixtureSetup::create(mesh, opts, molar_mass, molar_mass, 0.0);
    const auto before = limited.flow->state();
    EXPECT_THROW((void) limited.flow->advance(dt, sources), std::runtime_error);
    expect_exact_state_parity(limited.flow->state(), before);
    EXPECT_EQ(limited.flow->state().revision, before.revision);
    for (std::size_t c = 0; c < before.cells.size(); ++c)
        EXPECT_EQ(limited.flow->velocity().owned_value(static_cast<LO>(c)), before.cells[c].velocity);
}

TEST_F(LowMachTurbulenceTest, NearlyIsothermalExchangeUsesBothConductanceTemperatureScales)
{
    // Equal liquid cells exchange half their initial temperature difference.
    // The prescribed eddy heat capacity drops eightfold at the midpoint.
    // At that temperature the recovered heat vanishes. The lagged heat is
    // within the thermal tolerance on its own conductance-temperature scale.
    constexpr double dt = .25, jump = 0x1p-29, temperature = 300.;
    constexpr double density = 1000., cp = 4000., cell_capacity = .5 * density * cp;
    constexpr double nu_t = .5, conductance = density * nu_t * cp / .5;
    static_assert(dt * conductance == .5 * cell_capacity);
    auto opts = base_flow_options();
    ASSERT_LT(jump, opts.thermal_relative_tolerance * temperature);
    ASSERT_GT(8. * jump, opts.thermal_relative_tolerance * temperature);
    opts.maximum_correctors = 1;
    opts.turbulence.model = TurbulenceModelType::SSTKOmega;
    opts.turbulence.initial_wall_distance = .5;
    opts.turbulence.initial_turbulent_kinetic_energy = 1.;
    opts.turbulence.initial_specific_dissipation_rate = 2.;
    opts.turbulence.turbulent_prandtl_number = 1.;
    opts.turbulence.include_isotropic_reynolds_stress = false;
    opts.turbulence.mixture_specific_heat_capacity = [](const auto& phases, auto)
    {
        const double delta = phases[0].temperature - temperature;
        return delta > .25 * jump && delta < .75 * jump ? cp / 8. : cp;
    };
    auto mesh = make_box_mesh({0., .5, 1.}, {0., 1.}, {0., 1.}, {static_cast<size_t>(world_ranks()), 1, 1});
    auto liquid = LiquidMixtureSetup::create(mesh, opts, temperature, density, cp, 0., 0., .01, 0.,
        [](size_t, const Vector& center, Flow::CellState& cell, double)
        {
            if (center.x > .5)
            {
                cell.phases[0].temperature += jump;
                cell.phases[0].internal_energy = cell_capacity * jump;
            }
        });
    const auto trial = liquid.flow->preview(dt);
    const auto& d = trial.diagnostics();
    ASSERT_TRUE(d.turbulence);
    EXPECT_EQ(d.correctors, 1);
    const double heat = dt * conductance * jump;
    EXPECT_NEAR(d.turbulence->integrated_turbulent_fourier_exchange_j, heat, 1.e-12 * heat);
    for (const auto& cell : trial.state().cells)
        EXPECT_NEAR(cell.phases[0].temperature, temperature + .5 * jump,
            4 * std::numeric_limits<double>::epsilon() * temperature);
    EXPECT_NEAR(fluid_internal_energy(*mesh, trial.state()), 2. * heat, 1.e-10 * heat);
    EXPECT_EQ(liquid.flow->state().time, 0.);
}

TEST_F(LowMachTurbulenceTest, VariableDensityDistinguishesRhoKGradientReynoldsStressAndTurbulentConductivity)
{
    const std::array<std::size_t, 3> x_part{static_cast<std::size_t>(world_ranks()), 1, 1};
    const ArrReal xs{0.0, 0.25, 0.5, 0.75, 1.0};

    // 3a: Constant (rho * k) with 3x density variation via species mole fraction must maintain hydrostatic rest
    {
        auto mesh = make_box_mesh(xs, {0.0, 1.0}, {0.0, 1.0}, x_part);
        auto opts = base_flow_options();
        attach_box_walls(opts, false, WallCondition::Slip, WallCondition::Slip, WallCondition::Slip);
        opts.turbulence.model = TurbulenceModelType::SSTKOmega;
        opts.turbulence.initial_wall_distance = 0.5;
        opts.turbulence.include_isotropic_reynolds_stress = true;

        const double target_rho_k = 3.0;
        auto s = GasMixtureSetup::create(mesh, opts, 0.020, 0.080, 0.0, 0.0, false,
            [target_rho_k](std::size_t, const Vector& pt, Flow::CellState& cell, double vol)
            {
                const double total_moles = cell.phases[0].moles[0] + cell.phases[0].moles[1];
                const double x_b = pt.x; // spans [0.125, 0.875] -> rho varies linearly by ~3x
                cell.phases[0].moles = {total_moles * (1.0 - x_b), total_moles * x_b};
                const double rho = (cell.phases[0].moles[0] * 0.020 + cell.phases[0].moles[1] * 0.080) / vol;
                cell.turbulent_kinetic_energy = target_rho_k / rho;
                cell.specific_dissipation_rate = 2.0;
            });

        const auto diag = s.flow->advance(0.05);
        ASSERT_TRUE(diag.turbulence.has_value());
        EXPECT_LE(diag.maximum_occupancy_error, opts.volume_relative_tolerance);
        EXPECT_LE(diag.maximum_continuity_residual, opts.continuity_tolerance);
        EXPECT_LE(diag.maximum_thermal_residual, 1.0);
        EXPECT_LT(diag.turbulence->maximum_reynolds_stress_force_n_per_m3, 1.0e-11);
        EXPECT_LT(diag.turbulence->reynolds_stress_impulse_magnitude, 1.0e-11);
        double max_u = 0.0;
        for (const auto& cell : s.flow->state().cells)
            max_u = std::max(max_u, std::hypot(cell.velocity.x, cell.velocity.y, cell.velocity.z));
        EXPECT_LT(global_reduce(*mesh, max_u, Teuchos::REDUCE_MAX), 1.0e-11);
    }

    // 3b: Uniform k with varying rho(x) has grad(k)=0 yet nonzero -grad(2/3 * rho * k) driving exact impulse,
    // and 2D (rho(x), k(y)) baroclinic torque drives circulatory motion while EOS p_thermo remains untouched.
    {
        auto run_uniform_k = [&](bool include_reynolds, bool vary_k_in_y)
        {
            const ArrReal ys = vary_k_in_y ? ArrReal{0.0, 0.5, 1.0} : ArrReal{0.0, 1.0};
            auto mesh = make_box_mesh(xs, ys, {0.0, 1.0}, x_part);
            auto opts = base_flow_options();
            if (vary_k_in_y)
                attach_box_walls(opts, false, WallCondition::Slip, WallCondition::Slip, WallCondition::Slip);
            opts.turbulence.model = TurbulenceModelType::SSTKOmega;
            opts.turbulence.initial_wall_distance = 0.5;
            opts.turbulence.initial_turbulent_kinetic_energy = 4.0;
            opts.turbulence.initial_specific_dissipation_rate = vary_k_in_y ? 8.0 : 2.0;
            opts.turbulence.include_isotropic_reynolds_stress = include_reynolds;

            auto s = GasMixtureSetup::create(mesh, opts, 0.020, 0.080, 0.0, 0.0, false,
                [vary_k_in_y](std::size_t, const Vector& pt, Flow::CellState& cell, double)
                {
                    const double total_moles = cell.phases[0].moles[0] + cell.phases[0].moles[1];
                    const double x_b = pt.x;
                    cell.phases[0].moles = {total_moles * (1.0 - x_b), total_moles * x_b};
                    if (vary_k_in_y)
                        cell.turbulent_kinetic_energy = 1.0 + 4.0 * pt.y;
                });
            const auto diag = s.flow->advance(0.05);
            double max_u = 0.0;
            for (const auto& cell : s.flow->state().cells)
                max_u = std::max(max_u, std::hypot(cell.velocity.x, cell.velocity.y, cell.velocity.z));
            return std::tuple{diag, global_reduce(*mesh, max_u, Teuchos::REDUCE_MAX), s};
        };

        const auto [d_off, u_off, s_off] = run_uniform_k(false, false);
        const auto [d_on, u_on, s_on] = run_uniform_k(true, false);
        ASSERT_TRUE(d_off.turbulence.has_value());
        ASSERT_TRUE(d_on.turbulence.has_value());
        EXPECT_DOUBLE_EQ(d_off.turbulence->maximum_reynolds_stress_force_n_per_m3, 0.0);
        EXPECT_LT(u_off, 1.0e-12);

        EXPECT_GT(d_on.turbulence->maximum_reynolds_stress_force_n_per_m3, 0.1);
        EXPECT_LT(d_on.turbulence->reynolds_stress_impulse.x, -1.0e-3);
        EXPECT_NEAR(d_on.turbulence->reynolds_stress_impulse.y, 0.0, 1.0e-12);
        EXPECT_NEAR(d_on.turbulence->reynolds_stress_impulse.z, 0.0, 1.0e-12);
        EXPECT_GT(u_on, 1.0e-5);
        EXPECT_LT(std::hypot(d_on.momentum_error.x, d_on.momentum_error.y, d_on.momentum_error.z), 1.0e-10);
        EXPECT_LT(std::abs(d_on.internal_energy_error), 1.0e-9);
        EXPECT_NEAR(s_on.flow->state().thermodynamic_pressure, kRefPressure, 10.0);

        // Baroclinic 2D test: rho(x) with k(y) drives circulatory velocity > 1e-4 vs 0 when disabled
        const auto [db_off, ub_off, sb_off] = run_uniform_k(false, true);
        const auto [db_on, ub_on, sb_on] = run_uniform_k(true, true);
        (void) db_off;
        (void) sb_off;
        EXPECT_LT(ub_off, 1.0e-12);
        EXPECT_GT(ub_on, 1.0e-4);
        EXPECT_LT(db_on.turbulence->reynolds_stress_impulse.x, -1.0e-3);
        EXPECT_LT(db_on.turbulence->reynolds_stress_impulse.y, -1.0e-3);
        EXPECT_LT(std::hypot(db_on.momentum_error.x, db_on.momentum_error.y, db_on.momentum_error.z), 1.0e-10);
        EXPECT_NEAR(sb_on.flow->state().thermodynamic_pressure, kRefPressure, 10.0);
    }

    // 3c: Turbulent conductivity k_t = mu_t * cp / Pr_t diffuses common T with k_lam=0 without diffusing species or
    // QBMM
    {
        auto setup_thermal = [&](TurbulenceModelType model)
        {
            auto mesh = make_box_mesh(xs, {0.0, 1.0}, {0.0, 1.0}, x_part);
            auto opts = base_flow_options();
            opts.turbulence.model = model;
            opts.turbulence.initial_wall_distance = 0.5;
            opts.turbulence.initial_turbulent_kinetic_energy = 0.05;
            opts.turbulence.initial_specific_dissipation_rate = 5.0;
            opts.turbulence.turbulent_prandtl_number = 0.85;
            opts.turbulence.include_isotropic_reynolds_stress = false;

            return LiquidMixtureSetup::create(mesh, opts, 300.0, 1000.0, 4000.0, 0.0, 0.0, 0.01, 0.0,
                [](std::size_t, const Vector& pt, Flow::CellState& cell, double vol)
                {
                    const double hot = pt.x < 0.5 ? 1.0 : 0.0;
                    const double T = hot > 0.5 ? 340.0 : 300.0;
                    const double tracer_frac = hot > 0.5 ? 0.2 : 0.6;
                    const double total_moles = 1000.0 * vol / 0.020;
                    cell.phases[0].moles = {total_moles * (1.0 - tracer_frac), total_moles * tracer_frac};
                    cell.phases[0].temperature = T;
                    cell.phases[0].internal_energy = 1000.0 * vol * 4000.0 * (T - 300.0);
                });
        };

        auto lam = setup_thermal(TurbulenceModelType::Laminar);
        auto turb = setup_thermal(TurbulenceModelType::SSTKOmega);
        const double e0 = fluid_internal_energy(*turb.mesh, turb.flow->state());
        const auto d_lam = lam.flow->advance(0.25);
        const auto d_turb = turb.flow->advance(0.25);
        const double e1 = fluid_internal_energy(*turb.mesh, turb.flow->state());

        EXPECT_FALSE(d_lam.turbulence.has_value());
        ASSERT_TRUE(d_turb.turbulence.has_value());
        EXPECT_GT(d_turb.turbulence->integrated_turbulent_fourier_exchange_j, 1.0);
        // This independent eddy heat exchange has no molecular face law or gross receipts.
        EXPECT_FALSE(d_turb.maximum_fourier_residual);
        EXPECT_TRUE(d_turb.fourier_residual_evaluations.empty());
        EXPECT_TRUE(d_turb.gross_residual_evaluations.empty());
        EXPECT_EQ(d_turb.maximum_event_residual, 0.);
        EXPECT_NEAR(e1, e0, 1.0e-7);
        EXPECT_LT(std::abs(d_turb.internal_energy_error), 1.0e-7);

        // Laminar (kappa_lam=0) leaves T unchanged; SST warms cold side & cools hot side; species moles stay identical!
        double max_species_diff = 0.0;
        double min_hot_T_lam = 1e9, max_hot_T_turb = 0.0, min_cold_T_turb = 1e9;
        for (std::size_t c = 0; c < turb.mesh->num_owned_cells(); ++c)
        {
            const auto pt = turb.mesh->cell_centroid(static_cast<LO>(c));
            const double t_lam = lam.flow->state().cells[c].phases[0].temperature;
            const double t_turb = turb.flow->state().cells[c].phases[0].temperature;
            if (pt.x < 0.5)
            {
                min_hot_T_lam = std::min(min_hot_T_lam, t_lam);
                max_hot_T_turb = std::max(max_hot_T_turb, t_turb);
            }
            else
            {
                min_cold_T_turb = std::min(min_cold_T_turb, t_turb);
            }
            max_species_diff = std::max(max_species_diff, std::abs(turb.flow->state().cells[c].phases[0].moles[1] -
                                                                   lam.flow->state().cells[c].phases[0].moles[1]));
            // Verify k_t == mu_t * cp / Pr_t exact relation
            EXPECT_NEAR(d_turb.turbulence->cells.k_t[c], d_turb.turbulence->cells.mu_t[c] * 4000.0 / 0.85, 1.0e-10);
        }
        EXPECT_NEAR(global_reduce(*turb.mesh, min_hot_T_lam, Teuchos::REDUCE_MIN), 340.0, 1.0e-10);
        EXPECT_LT(global_reduce(*turb.mesh, max_hot_T_turb, Teuchos::REDUCE_MAX), 339.95);
        EXPECT_GT(global_reduce(*turb.mesh, min_cold_T_turb, Teuchos::REDUCE_MIN), 300.05);
        EXPECT_LT(global_reduce(*turb.mesh, max_species_diff, Teuchos::REDUCE_MAX), 1.0e-12);

        // Active SST must also leave QBMM phase_numbers and qbmm_shape un-diffused when u=0
        auto q_mesh = make_box_mesh(xs, {0.0, 1.0}, {0.0, 1.0}, x_part);
        auto q_opts = base_flow_options();
        attach_box_walls(q_opts, false, WallCondition::Slip, WallCondition::Slip, WallCondition::Slip);
        q_opts.turbulence.model = TurbulenceModelType::SSTKOmega;
        q_opts.turbulence.initial_wall_distance = 0.5;
        q_opts.turbulence.include_isotropic_reynolds_stress = false;
        auto q_setup = GasMixtureSetup::create(q_mesh, q_opts, 0.024, 0.072, 0.01, 0.0, true,
            [](std::size_t, const Vector& pt, Flow::CellState& cell, double)
            {
                if (pt.x > 0.5)
                    cell.phase_numbers[0] = *cell.phase_numbers[0] * 1.5;
            });
        const auto q_before = q_setup.flow->state().cells;
        (void) q_setup.flow->advance(0.1);
        for (std::size_t c = 0; c < q_before.size(); ++c)
        {
            EXPECT_NEAR(*q_setup.flow->state().cells[c].phase_numbers[0], *q_before[c].phase_numbers[0], 1.0e-12);
            EXPECT_NEAR(q_setup.flow->state().cells[c].qbmm_shape[0]->H2, q_before[c].qbmm_shape[0]->H2, 1.0e-12);
            EXPECT_NEAR(q_setup.flow->state().cells[c].qbmm_shape[0]->H3, q_before[c].qbmm_shape[0]->H3, 1.0e-12);
        }
    }
}

TEST_F(LowMachTurbulenceTest, MovingPlanarALESolidWallOnlyDistanceAndEddyProperties)
{
    const std::array<std::size_t, 3> z_part{1, 1, static_cast<std::size_t>(world_ranks())};
    const ArrReal z_nodes{0.0, 0.25, 0.5, 0.75, 1.0};

    // 4a: MovingFreeSurfaceCap + Slip are excluded from solid wall distance; only NoSlip zmin acts as zero wall!
    {
        auto mesh = make_box_mesh({0.0, 1.0}, {0.0, 1.0}, z_nodes, z_part);
        auto opts = base_flow_options();
        attach_box_walls(opts, false, WallCondition::NoSlip, WallCondition::MovingFreeSurfaceCap, WallCondition::Slip);
        opts.turbulence.model = TurbulenceModelType::SSTKOmega;
        opts.turbulence.wall_treatment = TurbulenceWallTreatmentType::ResolvedLowReSST;
        opts.turbulence.initial_turbulent_kinetic_energy = 1.0;
        opts.turbulence.initial_specific_dissipation_rate = 10.0;

        auto setup = LiquidMixtureSetup::create(mesh, opts, 300.0, 1000.0, 4000.0, 0.002, 1.0e-7, 0.01, 0.0);
        auto part = std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"zmin"}, -2.0e6);
        auto ropts = setup.reacting_options();
        auto vt = std::make_shared<MixtureVesselThermalOptions>();
        vt->participant = part;
        vt->recipient_phase = 0;
        ropts.vessel_thermal = vt;
        MixtureVentedSurfaceOptions vs;
        vs.mesh = mesh;
        vs.top_boundary = "zmax";
        vs.ambient_pressure = kRefPressure;
        vs.vessel = {.bottom_elevation = 0.0, .top_elevation = 2.0, .cross_section_area = 1.0};
        vs.coupling.minimum_absolute_pressure = 10000.0;
        vs.coupling.maximum_absolute_pressure = 2000000.0;
        vs.escape_eqmom = false;
        ropts.vented_surface = std::make_shared<MixtureVentedSurfaceOptions>(vs);

        Coupler coupler(setup.flow, ropts);
        const auto d1 = coupler.advance(0.25);
        ASSERT_TRUE(d1.flow.turbulence.has_value());
        ASSERT_TRUE(d1.vented_surface.has_value());
        EXPECT_GT(d1.vented_surface->geometry_elevation, 1.0);
        EXPECT_EQ(d1.flow.turbulence->wall_distance_epoch, d1.flow.turbulence->geometry_epoch);
        EXPECT_GT(d1.flow.turbulence->wall_distance_epoch, 0U);
        // Maximum distance occurs at top cell adjacent to MovingFreeSurfaceCap (must exceed 0.7 m, not ~0.125 m!)
        EXPECT_GT(d1.flow.turbulence->max_wall_distance, 0.70);
        EXPECT_GT(d1.flow.turbulence->min_wall_distance, 0.0);
        EXPECT_GT(d1.flow.turbulence->min_mu_t, 0.0);
        EXPECT_GT(d1.flow.turbulence->min_k_t, 0.0);
    }

    // 4b: MovingCapNoSlip expands domain z=[0, 1] -> [0, 1.4], triggering wall-distance refresh from both walls
    {
        auto mesh = make_box_mesh({0.0, 1.0}, {0.0, 1.0}, z_nodes, z_part);
        auto opts = base_flow_options();
        attach_box_walls(opts, false, WallCondition::NoSlip, WallCondition::MovingCapNoSlip, WallCondition::Slip);
        opts.turbulence.model = TurbulenceModelType::SSTKOmega;
        opts.turbulence.wall_treatment = TurbulenceWallTreatmentType::ResolvedLowReSST;
        opts.turbulence.initial_turbulent_kinetic_energy = 1.0;
        opts.turbulence.initial_specific_dissipation_rate = 10.0;

        auto setup = LiquidMixtureSetup::create(mesh, opts, 300.0, 1000.0, 4000.0, 0.0, 0.0, 0.02, 0.0, {}, true);
        auto ropts = setup.reacting_options();
        ropts.planar_motion = std::make_shared<MixturePlanarMotionProvider>(MixturePlanarMotionProvider{
            mesh, {}, "moving-solid-cap", 1, [](double t, double dt) { return 1.0 + 0.8 * (t + dt); }});
        Coupler coupler(setup.flow, ropts);
        const double y_max_0 = setup.flow->diagnostics().turbulence.has_value()
                                   ? setup.flow->diagnostics().turbulence->max_wall_distance
                                   : 0.4;
        const auto d1 = coupler.advance(0.5);
        ASSERT_TRUE(d1.flow.turbulence.has_value());
        EXPECT_EQ(d1.flow.turbulence->wall_distance_epoch, d1.flow.turbulence->geometry_epoch);
        EXPECT_GT(d1.flow.turbulence->wall_distance_epoch, 0U);
        EXPECT_GT(d1.flow.turbulence->max_wall_distance, y_max_0 * 1.15);
        EXPECT_GT(d1.flow.turbulence->min_mu_t, 0.0);
        EXPECT_GT(d1.flow.turbulence->min_k_t, 0.0);
    }

    // 4c: Explicit wall_distance_boundaries cannot bind to Slip or MovingFreeSurfaceCap
    {
        auto mesh =
            make_box_mesh({0.0, 1.0}, {0.0, 1.0}, {0.0, 0.5, 1.0}, {1, 1, static_cast<std::size_t>(world_ranks())});
        auto opts = base_flow_options();
        attach_box_walls(opts, false, WallCondition::NoSlip, WallCondition::MovingFreeSurfaceCap, WallCondition::Slip);
        opts.turbulence.model = TurbulenceModelType::SSTKOmega;
        opts.turbulence.wall_distance_boundaries = {"zmax"};
        EXPECT_THROW((void) GasMixtureSetup::create(mesh, opts), std::exception);
    }
}

TEST_F(LowMachTurbulenceTest, RankLocalSSTOptionsAndWallViscosityRejectCollectively)
{
    const auto ranks = static_cast<std::size_t>(world_ranks());
    auto mesh = make_box_mesh({0.0, 1.0}, {0.0, 1.0}, {0.0, 0.25, 0.5, 0.75, 1.0}, {1, 1, ranks});
    auto opts = base_flow_options();
    attach_box_walls(opts, false, WallCondition::NoSlip, WallCondition::NoSlip, WallCondition::Slip);
    opts.wall_momentum.stress = Flow::ViscousStressForm::LaplacianOnly;
    opts.turbulence.model = TurbulenceModelType::SSTKOmega;
    opts.turbulence.wall_treatment = TurbulenceWallTreatmentType::ResolvedLowReSST;
    opts.turbulence.include_isotropic_reynolds_stress = false;

    auto invalid = opts;
    if (my_rank() == 0)
        invalid.turbulence.wall_treatment = TurbulenceWallTreatmentType::StandardHighReKEpsilon;
    EXPECT_THROW((void) GasMixtureSetup::create(mesh, invalid), std::exception);
    if (ranks > 1)
    {
        auto distance = opts;
        auto resolved = opts;
        auto capacity = opts;
        if (my_rank() == 0)
        {
            distance.turbulence.wall_distance_boundaries = {"zmax"};
            resolved.turbulence.wall_options.boundary_names = {"zmax"};
            capacity.turbulence.mixture_specific_heat_capacity = [](auto, auto) { return 1000.0; };
        }
        EXPECT_THROW((void) GasMixtureSetup::create(mesh, distance), std::exception);
        EXPECT_THROW((void) GasMixtureSetup::create(mesh, resolved), std::exception);
        EXPECT_THROW((void) GasMixtureSetup::create(mesh, capacity), std::exception);
    }

    bool owns_top = false;
    for (const auto& [batch_id, batch] : mesh->boundary_batches())
        if (mesh->boundary_batch_name(batch_id) == "zmax")
            owns_top = std::ranges::any_of(batch.face_lids, [&](LO face) { return mesh->is_owned_face(face); });
    EXPECT_EQ(global_reduce(*mesh, int(owns_top)), 1);
    bool inject = false;
    opts.turbulence.wall_options.boundary_names = {"zmax"};
    opts.mixture_dynamic_viscosity = [&](auto, auto) { return inject && owns_top ? 0.0 : 0.01; };
    auto setup = GasMixtureSetup::create(mesh, opts);
    const auto before = setup.flow->state();
    inject = true;
    EXPECT_THROW((void) setup.flow->preview(0.01), std::exception);
    expect_exact_state_parity(setup.flow->state(), before);
    inject = false;
    EXPECT_NO_THROW((void) setup.flow->advance(0.01));
}

TEST_F(LowMachTurbulenceTest, ResolvedSlidingWallUsesMolecularViscosityForVelocityImpulseAndWork)
{
    const auto ranks = static_cast<std::size_t>(world_ranks());
    auto mesh = make_box_mesh({0.0, 0.25, 0.5, 0.75, 1.0}, {0.0, 1.0}, {0.0, 0.5, 1.0}, {ranks, 1, 1}, true);
    auto opts = base_flow_options();
    attach_box_walls(opts, true, WallCondition::NoSlip, WallCondition::PrescribedTangentialWall, WallCondition::Slip);
    opts.wall_momentum.patches["zmax"].tangential_velocity = {1.0, 0.0, 0.0};
    opts.turbulence.model = TurbulenceModelType::SSTKOmega;
    opts.turbulence.wall_treatment = TurbulenceWallTreatmentType::ResolvedLowReSST;
    opts.turbulence.initial_turbulent_kinetic_energy = 25.0;
    opts.turbulence.initial_specific_dissipation_rate = 100.0;
    opts.turbulence.include_isotropic_reynolds_stress = false;

    constexpr double molar_mass = 0.024, mu = 1.0e-3, dt = 0.05;
    auto setup = GasMixtureSetup::create(mesh, opts, molar_mass, molar_mass, mu);
    const double density = kRefPressure * molar_mass / (kGasConstant * kRefTemperature);
    ASSERT_TRUE(setup.flow->diagnostics().turbulence);
    EXPECT_GT(setup.flow->diagnostics().turbulence->min_mu_t, 10.0 * mu);

    const auto diagnostics = setup.flow->advance(dt);
    // Per unit area, the two z cells have molecular wall diffusion, effective
    // interior diffusion, and zero cross-traction in the sliding direction.
    const double wall_coefficient = 4.0 * mu;
    const double nu_t =
        opts.turbulence.initial_turbulent_kinetic_energy / opts.turbulence.initial_specific_dissipation_rate;
    const double interior_coefficient = 2.0 * (mu + density * nu_t);
    const double diagonal = 0.5 * density / dt + wall_coefficient + interior_coefficient;
    const double determinant = diagonal * diagonal - interior_coefficient * interior_coefficient;
    const double expected_bottom = interior_coefficient * wall_coefficient / determinant;
    const double expected_top = diagonal * wall_coefficient / determinant;
    for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
    {
        const double expected = mesh->cell_centroid(static_cast<LO>(c)).z < 0.5 ? expected_bottom : expected_top;
        EXPECT_NEAR(setup.flow->state().cells[c].velocity.x, expected, 1.0e-9 * expected);
    }
    const double top_impulse = dt * wall_coefficient * (1.0 - expected_top);
    const double bottom_impulse = -dt * wall_coefficient * expected_bottom;
    EXPECT_NEAR(diagnostics.wall_viscous_impulse.x, top_impulse + bottom_impulse, 1.0e-9 * top_impulse);
    EXPECT_NEAR(diagnostics.moving_wall_viscous_work_J, top_impulse, 1.0e-9 * top_impulse);
}

TEST_F(LowMachTurbulenceTest, MovingFreeSurfaceUsesSweptNormalVelocityForSSTAndSAS)
{
    const auto ranks = static_cast<std::size_t>(world_ranks());
    for (const auto scheme : {FVM::CellGradientScheme::LeastSquares, FVM::CellGradientScheme::GaussLinear})
    {
        SCOPED_TRACE(static_cast<int>(scheme));
        auto mesh = make_box_mesh({0.0, 1.0}, {0.0, 1.0}, {0.0, 0.25, 0.5, 0.75, 1.0}, {1, 1, ranks});
        auto opts = base_flow_options();
        attach_box_walls(opts, false, WallCondition::Slip, WallCondition::MovingFreeSurfaceCap, WallCondition::Slip);
        opts.wall_momentum.stress = Flow::ViscousStressForm::LaplacianOnly;
        opts.turbulence.model = TurbulenceModelType::SSTKOmegaSAS;
        opts.turbulence.sas.enabled = true;
        opts.turbulence.gradient_scheme = scheme;
        opts.turbulence.initial_wall_distance = 1.0;
        opts.turbulence.initial_turbulent_kinetic_energy = 0.5;
        opts.turbulence.initial_specific_dissipation_rate = 1.0;
        opts.turbulence.include_isotropic_reynolds_stress = false;

        auto setup = LiquidMixtureSetup::create(mesh, opts, 300.0, 1000.0, 4000.0, 2.0e-5, 1.0e-12);
        const auto initial = setup.flow->state();
        auto controls = setup.reacting_options();
        auto thermal = std::make_shared<MixtureVesselThermalOptions>();
        thermal->participant = std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"xmax"}, -2.5e8);
        thermal->recipient_phase = 0;
        controls.vessel_thermal = thermal;
        auto surface = std::make_shared<MixtureVentedSurfaceOptions>();
        surface->mesh = mesh;
        surface->top_boundary = "zmax";
        surface->ambient_pressure = kRefPressure;
        surface->vessel = {.bottom_elevation = 0.0, .top_elevation = 2.0, .cross_section_area = 1.0};
        surface->coupling.minimum_absolute_pressure = 10000.0;
        surface->coupling.maximum_absolute_pressure = 2000000.0;
        surface->escape_eqmom = false;
        controls.vented_surface = surface;

        Coupler coupled(setup.flow, controls);
        constexpr double dt = 0.25;
        const auto diagnostics = coupled.advance(dt);
        ASSERT_TRUE(diagnostics.vented_surface);
        ASSERT_TRUE(diagnostics.flow.turbulence);
        ASSERT_TRUE(diagnostics.flow.turbulence->sas.valid);
        const auto& sas_q = diagnostics.flow.turbulence->cells.sas_Q_applied;
        ASSERT_EQ(sas_q.size(), mesh->num_owned_cells());
        const double height = diagnostics.vented_surface->geometry_elevation;
        EXPECT_GT(height, 1.0);
        const double cap_speed = (height - 1.0) / dt;
        constexpr size_t layers = 4;
        const double dz = height / layers;
        const auto layer = [&](size_t cell)
        { return static_cast<size_t>(mesh->cell_centroid(static_cast<LO>(cell)).z / dz); };
        std::array<double, layers> local_u{}, axial_u{};
        for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
            local_u.at(layer(c)) = setup.flow->state().cells[c].velocity.z;
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, static_cast<int>(layers),
            local_u.data(), axial_u.data());

        const double initial_k = opts.turbulence.initial_turbulent_kinetic_energy;
        const double omega = opts.turbulence.initial_specific_dissipation_rate;
        const SSTKOmegaEquation sst(opts.turbulence.sst_coefficients);
        const SSTSASSource sas(opts.turbulence.sas);
        constexpr double liquid_molar_mass = 0.020, mu = 0.01;
        double local_k_balance = 0.0, local_k_inventory = 0.0;
        for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            const size_t i = layer(c);
            const auto& cell = setup.flow->state().cells[c];
            EXPECT_NEAR(std::hypot(cell.velocity.x, cell.velocity.y), 0.0, 1.0e-10 * cap_speed);
            ASSERT_TRUE(cell.turbulent_kinetic_energy);
            const bool bottom = i == 0, top = i + 1 == layers;
            const double lower = axial_u[i] - (bottom ? 0.0 : axial_u[i - 1]);
            const double upper = (top ? cap_speed : axial_u[i + 1]) - axial_u[i];
            const double lower_distance = bottom ? 0.5 * dz : dz;
            const double upper_distance = top ? 0.5 * dz : dz;
            // The half-cell cap sample sets both the axial strain and the
            // outward diffusive normal gradient of this Cartesian column.
            const double gradient = scheme == FVM::CellGradientScheme::GaussLinear
                                        ? ((bottom ? lower : 0.5 * lower) + (top ? upper : 0.5 * upper)) / dz
                                        : (lower_distance * lower + upper_distance * upper) /
                                              (lower_distance * lower_distance + upper_distance * upper_distance);
            const double laplacian = (upper / upper_distance - lower / lower_distance) / dz;
            const double strain_squared = 2.0 * gradient * gradient;
            const double mass = liquid_molar_mass * cell.phases[0].moles[0];
            const double old_mass = liquid_molar_mass * initial.cells[c].phases[0].moles[0];
            const auto blended =
                sst.blended_coefficients(sst.blending_function_1({initial_k, omega}, {mu * dz / mass, 1.0, 0.0, 0.0}));
            const double expected_sas = sas.evaluate({.state = {initial_k, omega},
                                                         .strain_squared = strain_squared,
                                                         .velocity_laplacian_magnitude = std::abs(laplacian),
                                                         .delta = std::cbrt(dz),
                                                         .time_step = dt,
                                                         .beta_star = sst.coefficients().beta_star,
                                                         .beta = blended.beta,
                                                         .gamma = blended.gamma,
                                                         .kappa = sst.coefficients().kappa})
                                            .Q_applied;
            EXPECT_NEAR(sas_q[c], expected_sas, 1.0e-9 * expected_sas);

            // Interior k fluxes telescope. Production is unlimited here and
            // vorticity is zero, giving nu_t = k_old / omega_old.
            const double updated_k = *cell.turbulent_kinetic_energy;
            local_k_balance += mass * ((1.0 + dt * sst.coefficients().beta_star * omega) * updated_k -
                                          dt * (initial_k / omega) * strain_squared) -
                               old_mass * initial_k;
            local_k_inventory += old_mass * initial_k;
        }
        const double k_balance = global_reduce(*mesh, local_k_balance);
        const double k_inventory = global_reduce(*mesh, local_k_inventory);
        EXPECT_NEAR(k_balance, 0.0, 1.0e-10 * k_inventory);

        // A manufactured affine field on the same moved geometry gives the
        // exact axial derivative and zero curvature, including at the cap.
        Flow::Traits::scalar_cell_type affine_z(mesh, "manufactured_affine_normal_velocity");
        Flow::Traits::vector_cell_type affine_u(mesh, "manufactured_affine_velocity");
        Flow::Traits::vector_cell_type affine_z_gradient(mesh, "manufactured_affine_normal_gradient");
        Flow::Traits::tensor_cell_type affine_gradient(mesh, "manufactured_affine_velocity_gradient");
        Flow::Traits::vector_cell_type affine_laplacian(mesh, "manufactured_affine_laplacian");
        const double slope = cap_speed / height;
        for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
        {
            const LO cell = static_cast<LO>(c);
            const double u_z = slope * mesh->cell_centroid(cell).z;
            affine_z.set_owned_value(cell, u_z);
            affine_u.set_owned_value(cell, {0.0, 0.0, u_z});
        }
        affine_z.sync_ghosts();
        affine_u.sync_ghosts();
        const auto value = [&](int batch, size_t)
        { return mesh->boundary_batch_name(batch) == "zmax" ? cap_speed : 0.0; };
        const auto condition = [&](int batch, size_t face)
        {
            const auto& name = mesh->boundary_batch_name(batch);
            return name == "zmin" || name == "zmax"
                       ? BoundaryCondition{BoundaryConditionType::Dirichlet, value(batch, face)}
                       : BoundaryCondition{BoundaryConditionType::Neumann, 0.0};
        };
        const FVM::TransportGeometryCache<Mesh> geometry(*mesh);
        if (scheme == FVM::CellGradientScheme::GaussLinear)
            FVM::moment_corrected_gauss_cell_gradient<1>(affine_z, condition, value, affine_z_gradient, geometry);
        else
            FVM::cell_gradient(affine_z, condition, value, affine_z_gradient, FVM::CellGradientCache<Pack, Mesh>(mesh));
        {
            auto gradient = affine_gradient.owned_write_view();
            for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
            {
                const LO cell = static_cast<LO>(c);
                const auto axial_gradient = affine_z_gradient.owned_value(cell);
                EXPECT_NEAR(axial_gradient.z, slope, 1.0e-12 * slope);
                for (size_t component = 0; component < 6; ++component)
                    gradient(cell, component) = 0.0;
                for (size_t direction = 0; direction < 3; ++direction)
                    gradient(cell, 6 + direction) = axial_gradient.component(direction);
            }
        }
        affine_gradient.sync_ghosts();
        FVM::unit_vector_laplacian(
            affine_u, affine_gradient, affine_laplacian, geometry,
            [&](int batch, size_t face) { return Vector{0.0, 0.0, value(batch, face)}; },
            [](int, size_t) { return BoundaryConditionType::Slip; }, true);
        for (size_t c = 0; c < mesh->num_owned_cells(); ++c)
            EXPECT_NEAR(affine_laplacian.owned_value(static_cast<LO>(c)).z, 0.0, 1.0e-12 * slope / dz);
    }
}

TEST_F(LowMachTurbulenceTest, SSTSASNonAffineLaplacianAndToggleParity)
{
    const ArrReal z_nodes{0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0};
    const std::array<std::size_t, 3> part{1, 1, static_cast<std::size_t>(world_ranks())};

    auto parabolic_vel = [](std::size_t, const Vector& p, Flow::CellState& cell, double)
    { cell.velocity = {4.0 * p.z * (1.0 - p.z), 0.0, 0.0}; };

    auto make_sas_setup = [&](TurbulenceModelType model, bool sas_enabled, bool moving_cap)
    {
        auto mesh = make_box_mesh({0.0, 0.5, 1.0}, {0.0, 1.0}, z_nodes, part, true);
        auto opts = base_flow_options();
        attach_box_walls(opts, true, WallCondition::NoSlip,
            moving_cap ? WallCondition::MovingCapNoSlip : WallCondition::NoSlip, WallCondition::Slip);
        opts.turbulence.model = model;
        opts.turbulence.wall_treatment = TurbulenceWallTreatmentType::ResolvedLowReSST;
        opts.turbulence.initial_turbulent_kinetic_energy = 0.2;
        opts.turbulence.initial_specific_dissipation_rate = 4.0;
        opts.turbulence.sas.enabled = sas_enabled;
        opts.turbulence.sas.time_limiter = false;
        return GasMixtureSetup::create(mesh, opts, 0.024, 0.024, 0.01, 0.0, false, parabolic_vel);
    };

    // 5a: SSTKOmegaSAS with sas.enabled=false matches SSTKOmega identically
    auto s_sst = make_sas_setup(TurbulenceModelType::SSTKOmega, false, false);
    auto s_sas_off = make_sas_setup(TurbulenceModelType::SSTKOmegaSAS, false, false);
    const auto d_sst = s_sst.flow->advance(0.05);
    const auto d_sas_off = s_sas_off.flow->advance(0.05);
    ASSERT_TRUE(d_sst.turbulence.has_value());
    ASSERT_TRUE(d_sas_off.turbulence.has_value());
    EXPECT_FALSE(d_sst.turbulence->sas_active);
    EXPECT_FALSE(d_sas_off.turbulence->sas_active);
    EXPECT_FALSE(d_sas_off.turbulence->sas.valid);
    EXPECT_DOUBLE_EQ(d_sas_off.turbulence->sas.max_source, 0.0);
    expect_exact_state_parity(s_sst.flow->state(), s_sas_off.flow->state());

    // 5b: SSTKOmegaSAS with sas.enabled=true on fixed grid detects non-affine Laplacian & boosts omega
    auto s_sas_on = make_sas_setup(TurbulenceModelType::SSTKOmegaSAS, true, false);
    const auto d_sas_on = s_sas_on.flow->advance(0.05);
    ASSERT_TRUE(d_sas_on.turbulence.has_value());
    EXPECT_TRUE(d_sas_on.turbulence->sas_active);
    EXPECT_TRUE(d_sas_on.turbulence->sas.valid);
    EXPECT_GT(d_sas_on.turbulence->sas.active_cell_fraction, 0.0);
    EXPECT_GT(d_sas_on.turbulence->sas.max_source, 0.0);
    EXPECT_GT(d_sas_on.turbulence->max_omega, d_sst.turbulence->max_omega);

    // 5c: SSTKOmegaSAS with sas.enabled=true under moving planar ALE (closed topology)
    auto m_ale = make_box_mesh({0.0, 0.5, 1.0}, {0.0, 1.0}, z_nodes, part, false);
    auto o_ale = base_flow_options();
    attach_box_walls(o_ale, false, WallCondition::NoSlip, WallCondition::MovingCapNoSlip, WallCondition::Slip);
    o_ale.turbulence.model = TurbulenceModelType::SSTKOmegaSAS;
    o_ale.turbulence.wall_treatment = TurbulenceWallTreatmentType::ResolvedLowReSST;
    o_ale.turbulence.initial_turbulent_kinetic_energy = 0.2;
    o_ale.turbulence.initial_specific_dissipation_rate = 4.0;
    o_ale.turbulence.sas.enabled = true;
    o_ale.turbulence.sas.time_limiter = false;
    auto s_ale =
        LiquidMixtureSetup::create(m_ale, o_ale, 300.0, 1000.0, 4000.0, 0.0, 0.0, 0.01, 0.0, parabolic_vel, true);
    auto r_ale = s_ale.reacting_options();
    r_ale.planar_motion = std::make_shared<MixturePlanarMotionProvider>(MixturePlanarMotionProvider{
        s_ale.mesh, {}, "sas-moving-lid", 1, [](double t, double dt) { return 1.0 + 0.2 * (t + dt); }});
    Coupler c_ale(s_ale.flow, r_ale);
    const auto d_ale = c_ale.advance(0.05);
    ASSERT_TRUE(d_ale.flow.turbulence.has_value());
    EXPECT_TRUE(d_ale.flow.turbulence->sas_active);
    EXPECT_TRUE(d_ale.flow.turbulence->sas.valid);
    EXPECT_GT(d_ale.flow.turbulence->sas.max_source, 0.0);
}

TEST_F(LowMachTurbulenceTest, CombinedVentedFreeSurfaceVesselThermalAndSSTClosure)
{
    const std::array<std::size_t, 3> part{1, 1, static_cast<std::size_t>(world_ranks())};
    auto mesh = make_box_mesh({0.0, 0.5, 1.0}, {0.0, 1.0}, {0.0, 0.25, 0.5, 0.75, 1.0}, part);
    auto opts = base_flow_options();
    opts.wall_momentum.policy = Flow::WallMomentumPolicy::PhysicalViscousWalls;
    opts.wall_momentum.patches["xmin"] = {.condition = WallCondition::Slip};
    opts.wall_momentum.patches["xmax"] = {.condition = WallCondition::NoSlip};
    opts.wall_momentum.patches["ymin"] = {.condition = WallCondition::Slip};
    opts.wall_momentum.patches["ymax"] = {.condition = WallCondition::Slip};
    opts.wall_momentum.patches["zmin"] = {.condition = WallCondition::NoSlip};
    opts.wall_momentum.patches["zmax"] = {.condition = WallCondition::MovingFreeSurfaceCap};

    opts.turbulence.model = TurbulenceModelType::SSTKOmega;
    opts.turbulence.wall_treatment = TurbulenceWallTreatmentType::ResolvedLowReSST;
    opts.turbulence.initial_turbulent_kinetic_energy = 0.5;
    opts.turbulence.initial_specific_dissipation_rate = 5.0;

    auto setup = LiquidMixtureSetup::create(mesh, opts, 300.0, 1000.0, 4000.0, 0.002, 1.0e-7, 0.01, 0.0,
        [](std::size_t, const Vector& p, Flow::CellState& cell, double) { cell.velocity = {0.0, 0.3 * p.z, 0.0}; });

    auto participant = std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"xmax"}, -2.5e6);
    auto ropts = setup.reacting_options();
    auto vt = std::make_shared<MixtureVesselThermalOptions>();
    vt->participant = participant;
    vt->recipient_phase = 0;
    ropts.vessel_thermal = vt;

    MixtureVentedSurfaceOptions vs;
    vs.mesh = mesh;
    vs.top_boundary = "zmax";
    vs.ambient_pressure = kRefPressure;
    vs.vessel = {.bottom_elevation = 0.0, .top_elevation = 2.0, .cross_section_area = 1.0};
    vs.coupling.minimum_absolute_pressure = 10000.0;
    vs.coupling.maximum_absolute_pressure = 2000000.0;
    vs.escape_eqmom = false;
    ropts.vented_surface = std::make_shared<MixtureVentedSurfaceOptions>(vs);

    Coupler coupler(setup.flow, ropts);
    const double u0 = fluid_internal_energy(*mesh, setup.flow->state());
    double total_heat_added = 0.0;
    double total_pressure_work = 0.0;
    double total_viscous_work = 0.0;
    Coupler::Diagnostics last_diag;
    for (int step = 0; step < 2; ++step)
    {
        last_diag = coupler.advance(0.25);
        ASSERT_TRUE(last_diag.vented_surface.has_value());
        ASSERT_TRUE(last_diag.vessel_thermal.has_value());
        ASSERT_TRUE(last_diag.flow.turbulence.has_value());
        total_heat_added += last_diag.vessel_thermal->fluid_heat_added_j;
        total_pressure_work += last_diag.flow.pressure_work;
        total_viscous_work += last_diag.flow.moving_wall_viscous_work_J;
        EXPECT_LT(std::abs(last_diag.flow.mass_error), 1.0e-10);
        EXPECT_LT(std::abs(last_diag.flow.internal_energy_error), 1.0e-4);
        EXPECT_LT(std::hypot(last_diag.flow.momentum_error.x, last_diag.flow.momentum_error.y,
                      last_diag.flow.momentum_error.z),
            1.0e-9);
    }
    const double u1 = fluid_internal_energy(*mesh, setup.flow->state());
    EXPECT_GT(last_diag.vented_surface->geometry_elevation, 1.0);
    EXPECT_NEAR(total_heat_added, -participant->committed_outward_energy(), 1.0e-4);
    EXPECT_NEAR(u1 - u0, total_heat_added + total_pressure_work, 1.0e-4);
    EXPECT_GT(last_diag.flow.turbulence->min_k, 0.0);
    EXPECT_GT(last_diag.flow.turbulence->min_omega, 0.0);
    EXPECT_GT(last_diag.flow.turbulence->min_mu_t, 0.0);
    EXPECT_GT(last_diag.flow.turbulence->min_k_t, 0.0);
    EXPECT_EQ(last_diag.flow.turbulence->wall_distance_epoch, last_diag.flow.turbulence->geometry_epoch);
    EXPECT_GT(last_diag.flow.turbulence->wall_distance_epoch, 0U);
}

TEST_F(LowMachTurbulenceTest, MultiRankRetainedPreviewRollbackEmptyRanksAndNegativeControls)
{
    const int ranks = world_ranks();
    const std::array<std::size_t, 3> layout =
        ranks == 4 ? std::array<std::size_t, 3>{1, 2, 2}
                   : (ranks == 2 ? std::array<std::size_t, 3>{1, 1, 2} : std::array<std::size_t, 3>{1, 1, 1});
    // Partition z in [0, 1, 2] with only zmin NoSlip => top z ranks have ZERO local solid walls!
    auto make_tank = [&]() { return make_box_mesh({0.0, 1.0}, {0.0, 0.5, 1.0}, {0.0, 1.0, 2.0}, layout, false, true); };

    auto make_coupled_case = [&](int fail_rank)
    {
        auto mesh = make_tank();
        auto opts = base_flow_options();
        attach_box_walls(opts, false, WallCondition::NoSlip, WallCondition::Slip, WallCondition::Slip);
        opts.turbulence.model = TurbulenceModelType::SSTKOmegaSAS;
        opts.turbulence.wall_treatment = TurbulenceWallTreatmentType::ResolvedLowReSST;
        opts.turbulence.initial_turbulent_kinetic_energy = 1.2;
        opts.turbulence.initial_specific_dissipation_rate = 6.0;
        opts.turbulence.sas.enabled = true;

        auto setup = LiquidMixtureSetup::create(mesh, opts, 300.0, 1000.0, 4000.0, 0.0, 1.0e-9, 0.01, 0.0,
            [](std::size_t, const Vector& p, Flow::CellState& cell, double)
            { cell.velocity = {0.4 * p.z * (2.0 - p.z), 0.0, 0.0}; });
        auto part = std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"zmin"}, -5.0e3, fail_rank);
        auto ropts = setup.reacting_options();
        auto vt = std::make_shared<MixtureVesselThermalOptions>();
        vt->participant = part;
        vt->recipient_phase = 0;
        ropts.vessel_thermal = vt;
        return std::tuple{mesh, setup, part, ropts};
    };

    const double dt1 = 0.2;
    const double dt2 = 0.1;

    // Control sequence
    auto [c_mesh, c_setup, c_part, c_ropts] = make_coupled_case(-1);
    Coupler ctrl(c_setup.flow, c_ropts);
    const auto cd1 = ctrl.advance(dt1);
    const auto c_state_1 = c_setup.flow->state();
    const auto cd2 = ctrl.advance(dt2);

    // Fault-injected multi-preview sequence
    const int fail_rank = ranks >= 2 ? 1 : 0;
    auto [t_mesh, t_setup, t_part, t_ropts] = make_coupled_case(fail_rank);
    Coupler test_c(t_setup.flow, t_ropts);
    const auto state_step0 = t_setup.flow->state();

    auto p1 = test_c.preview(dt1);
    auto p2 = test_c.preview(dt1 * 0.5);
    expect_exact_state_parity(t_setup.flow->state(), state_step0);

    // Inject rank-local error during preview_trial and inside residual after projection
    t_part->arm(true, false, false);
    EXPECT_THROW((void) test_c.preview(dt1), std::runtime_error);
    t_part->arm(false, false, false);
    expect_exact_state_parity(t_setup.flow->state(), state_step0);

    t_part->arm(false, true, false);
    EXPECT_THROW((void) test_c.preview(dt1), std::runtime_error);
    t_part->arm(false, false, false);
    expect_exact_state_parity(t_setup.flow->state(), state_step0);

    // Commit FIRST retained preview p1; p2 must be stale; step 1 matches control cd1 bit-for-bit
    ASSERT_NO_THROW(test_c.commit(p1));
    EXPECT_THROW(test_c.commit(p2), std::invalid_argument);
    expect_turbulence_diagnostics_eq(*t_setup.flow->diagnostics().turbulence, *cd1.flow.turbulence);
    expect_exact_state_parity(t_setup.flow->state(), c_state_1);
    EXPECT_DOUBLE_EQ(t_setup.flow->state().time, dt1);

    // Inject validate_commit failure on step 2, verify atomic rollback, then clean advance matches cd2 identically
    {
        auto bad_t2 = test_c.preview(dt2);
        t_part->arm(false, false, true);
        EXPECT_THROW(test_c.commit(bad_t2), std::runtime_error);
        t_part->arm(false, false, false);
        EXPECT_DOUBLE_EQ(t_setup.flow->state().time, dt1);
        expect_turbulence_diagnostics_eq(*t_setup.flow->diagnostics().turbulence, *cd1.flow.turbulence);
    }
    const auto td2 = test_c.advance(dt2);
    expect_exact_state_parity(t_setup.flow->state(), c_setup.flow->state());
    expect_turbulence_diagnostics_eq(*td2.flow.turbulence, *cd2.flow.turbulence);
    EXPECT_DOUBLE_EQ(t_part->committed_outward_energy(), c_part->committed_outward_energy());

    // Checkpoint / advance / restore rolls back turbulence fields, epoch, and diagnostics cleanly
    const auto cp = test_c.checkpoint();
    (void) test_c.advance(dt2);
    EXPECT_GT(t_setup.flow->state().time, dt1 + dt2);
    test_c.restore(cp);
    expect_exact_state_parity(t_setup.flow->state(), c_setup.flow->state());
    expect_turbulence_diagnostics_eq(*t_setup.flow->diagnostics().turbulence, *cd2.flow.turbulence);

    // Explicit empty cell owner rank on 4 ranks (4 partitions across 3 cells)
    if (ranks == 4)
    {
        auto empty_mesh = make_box_mesh({0.0, 1.0, 2.0, 3.0}, {0.0, 1.0}, {0.0, 1.0}, {4, 1, 1}, false, true);
        EXPECT_EQ(global_reduce(*empty_mesh, static_cast<int>(empty_mesh->num_owned_cells() == 0)), 1);
        auto e_opts = base_flow_options();
        attach_box_walls(e_opts, false, WallCondition::NoSlip, WallCondition::NoSlip, WallCondition::NoSlip);
        e_opts.turbulence.model = TurbulenceModelType::SSTKOmega;
        e_opts.turbulence.wall_treatment = TurbulenceWallTreatmentType::ResolvedLowReSST;
        auto es = LiquidMixtureSetup::create(empty_mesh, e_opts, 300.0, 1000.0, 4000.0, 0.0, 0.0, 0.01, 0.0);
        const auto ed = es.flow->advance(0.1);
        ASSERT_TRUE(ed.turbulence.has_value());
        EXPECT_GT(ed.turbulence->min_wall_distance, 0.0);
        EXPECT_GT(ed.turbulence->min_mu_t, 0.0);
    }

    // Legacy discrete portable restart rejected collectively (fixed and planar, Flow and Coupler)
    EXPECT_THROW((void) test_c.serialize_qbmm_restart(), std::exception);
    EXPECT_THROW(test_c.restore_qbmm_restart(std::span<const std::byte>{}), std::exception);
    EXPECT_THROW((void) t_setup.flow->serialize_qbmm_restart(), std::exception);
    EXPECT_THROW(t_setup.flow->restore_qbmm_restart(std::span<const std::byte>{}), std::exception);

    // Collective negative controls
    const auto neg_mesh =
        make_box_mesh({0.0, 0.5, 1.0}, {0.0, 1.0}, {0.0, 1.0}, {static_cast<std::size_t>(ranks), 1, 1});
    const auto valid_turb = [&]()
    {
        auto o = base_flow_options();
        attach_box_walls(o, false, WallCondition::NoSlip, WallCondition::NoSlip, WallCondition::NoSlip);
        o.turbulence.model = TurbulenceModelType::SSTKOmega;
        return o;
    };

    // 1. SeparatePhaseTemperatures rejected
    {
        auto o = valid_turb();
        o.thermal_mode = PhaseThermalMode::SeparatePhaseTemperatures;
        EXPECT_THROW((void) LiquidMixtureSetup::create(neg_mesh, o), std::exception);
    }
    // 2. Non-SST model rejected
    {
        auto o = valid_turb();
        o.turbulence.model = TurbulenceModelType::StandardKEpsilon;
        EXPECT_THROW((void) LiquidMixtureSetup::create(neg_mesh, o), std::exception);
    }
    // 3. Non-SST wall treatment rejected
    {
        auto o = valid_turb();
        o.turbulence.wall_treatment = TurbulenceWallTreatmentType::StandardHighReKEpsilon;
        EXPECT_THROW((void) LiquidMixtureSetup::create(neg_mesh, o), std::exception);
    }
    // 4. SuppliedPhaseSlip QBMM velocity rejected
    {
        auto o = valid_turb();
        o.qbmm_model.velocity = QbmmModelOptions::Velocity::SuppliedPhaseSlip;
        EXPECT_THROW((void) GasMixtureSetup::create(neg_mesh, o, 0.024, 0.072, 0.01, 0.0, true), std::exception);
    }
    // 5. Nonzero per-cell drift_velocity rejected on initialize
    {
        auto o = valid_turb();
        EXPECT_THROW((void) GasMixtureSetup::create(neg_mesh, o, 0.024, 0.072, 0.01, 0.0, false,
                         [](std::size_t c, const Vector&, Flow::CellState& cell, double)
                         {
                             if (c == 0)
                                 cell.drift_velocity = {{0.1, 0.0, 0.0}};
                         }),
            std::exception);
    }
    // 6. Rank-divergent turbulence options rejected collectively on MPI
    if (ranks >= 2)
    {
        auto o = valid_turb();
        if (my_rank() == 1)
            o.turbulence.turbulent_prandtl_number = 0.7;
        EXPECT_THROW((void) LiquidMixtureSetup::create(neg_mesh, o), std::exception);
    }
}
} // namespace
} // namespace SimpleFluid::Reacting
