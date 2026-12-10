/** @file testLowMachVesselThermal.cc
 * @brief Phase 4 integration, conservation, multi-preview rollback, and MPI tests for VesselThermal participants.
 */
#include "MoM/QbmmPopulationSchema.hh"
#include "MoM/quadratures/EqmomMoments.hh"
#include "equations/LumpedInnerCavityModel.hh"
#include "equations/SolidHeatConductionEquation.hh"
#include "geometry/MeshHandle.hh"
#include "geometry/mesh/OrthogonalCartesian3D.hh"
#include "geometry/unitTests/test_mesh_helpers.hh"
#include "solvers/LumpedInnerCavityDriver.hh"
#include "solvers/ReactingMixtureCoupler.hh"
#include "solvers/SolidHeatSolveDriver.hh"
#include "utils/testing_environment.hh"

#include <Teuchos_CommHelpers.hpp>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <map>
#include <memory>
#include <numbers>
#include <numeric>
#include <optional>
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
using Pack = Flow::Pack;
using Mesh = Flow::Mesh;
using Field = Flow::Traits::scalar_cell_type;
using LO = Pack::local_ordinal_type;
using Vector = Flow::Vector;

constexpr std::size_t liquid_phase = 0;
constexpr std::size_t gas_phase = 1;
constexpr SpeciesId liquid_id = 1;
constexpr SpeciesId gas_id = 2;

int world_ranks()
{
    return Tpetra::getDefaultComm()->getSize();
}

int my_rank()
{
    return Tpetra::getDefaultComm()->getRank();
}

template<class M, class T> T global_sum(const M& mesh, T local)
{
    T out{};
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local, &out);
    return out;
}

std::shared_ptr<Mesh> make_box_mesh(
    ArrReal x, ArrReal y, ArrReal z, std::array<std::size_t, 3> partitions, bool allow_empty = true)
{
    Mesh::DistributionOptions dist;
    dist.allow_empty_partitions = allow_empty;
    dist.orthogonal_partitions = partitions;
    return std::make_shared<Mesh>(
        std::make_shared<Mesh::Cartesian>(Vec3D<ArrReal>{std::move(x), std::move(y), std::move(z)}), dist);
}

struct PrescribedFluxParticipant final : public ThermalStepParticipant<Pack>
{
    enum class RestoreFailure
    {
        AnyState,
        InitialBaseline
    };

    struct Saved final : State
    {
        double time = 0.0;
        double dt = 0.0;
        double trial_outward_energy = 0.0;
        double committed_outward_energy = 0.0;
        int commits = 0;
        int trials_since_substep = 0;
        std::vector<double> last_guess;
    };

    explicit PrescribedFluxParticipant(std::vector<std::string> patches, double outward_flux_w_per_m2,
        std::string sig = "prescribed-flux-v1", int inject_throw_rank = -1, bool throw_in_preview = false,
        bool throw_in_residual = false, bool emit_nonfinite_flux = false)
        : d_patches(std::move(patches)), d_flux(outward_flux_w_per_m2), d_signature(std::move(sig)),
          d_inject_throw_rank(inject_throw_rank), d_throw_in_preview(throw_in_preview),
          d_throw_in_residual(throw_in_residual), d_emit_nonfinite_flux(emit_nonfinite_flux)
    {
    }

    std::string configuration_signature() const override { return d_signature; }

    SP<const State> capture_state() const override { return std::make_shared<const Saved>(d_state); }

    void restore_state(const State& state) override
    {
        ++d_restore_calls;
        d_state = dynamic_cast<const Saved&>(state);
        Tpetra::getDefaultComm()->barrier();
        if (d_restore_failure && (*d_restore_failure == RestoreFailure::AnyState || d_state.dt == 0.0))
        {
            d_restore_failure.reset();
            if (my_rank() == d_inject_throw_rank)
                throw std::runtime_error("Injected thermal participant failure after restore mutation.");
        }
    }

    void begin_substep(scalar_type time, scalar_type time_step) override
    {
        d_state.time = time;
        d_state.dt = time_step;
        d_state.trial_outward_energy = 0.0;
        d_state.trials_since_substep = 0;
    }

    SP<const boundary_cache_type> preview_trial(SP<const mesh_type> mesh, const field_type& guess) override
    {
        ++d_preview_calls;
        ++d_state.trials_since_substep;
        const auto view = guess.owned_read_view();
        d_state.last_guess.resize(mesh->num_owned_cells());
        for (std::size_t c = 0; c < d_state.last_guess.size(); ++c)
            d_state.last_guess[c] = view(static_cast<LO>(c), 0);

        auto cache = std::make_shared<boundary_cache_type>();
        cache->mesh = mesh;
        double local_power = 0.0;
        for (const auto& [id, batch] : mesh->boundary_batches())
        {
            const auto& name = mesh->boundary_batch_name(id);
            const bool active = std::ranges::find(d_patches, name) != d_patches.end();
            if (!active)
                continue;
            const double val =
                (d_emit_nonfinite_flux && mesh->owned_cell_map()->getComm()->getRank() == d_inject_throw_rank)
                    ? std::numeric_limits<double>::quiet_NaN()
                    : d_flux;
            cache->value[id] = Arr<double>(batch.face_lids.size(), val);
            for (const auto face : batch.face_lids)
                if (mesh->is_owned_face(face) && mesh->is_owned_cell(mesh->owner_cell(face)))
                    local_power += mesh->face_area(face) * d_flux;
        }
        double global_power = 0.0;
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_power, &global_power);
        d_state.trial_outward_energy = global_power * d_state.dt;
        if (d_arm_throw && d_throw_in_preview && mesh->owned_cell_map()->getComm()->getRank() == d_inject_throw_rank)
            throw std::runtime_error("Injected rank-local failure during thermal preview.");
        return cache;
    }

    scalar_type residual(const field_type& solved) const override
    {
        double local = 0.0;
        const auto view = solved.owned_read_view();
        for (std::size_t c = 0; c < d_state.last_guess.size(); ++c)
            local = std::max(local, std::abs(view(static_cast<LO>(c), 0) - d_state.last_guess[c]) / 1.0e-10);
        double global = 0.0;
        Teuchos::reduceAll(*solved.mesh().owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local, &global);
        if (d_arm_throw && d_throw_in_residual &&
            solved.mesh().owned_cell_map()->getComm()->getRank() == d_inject_throw_rank)
            throw std::runtime_error("Injected rank-local failure after projection in residual.");
        return global;
    }

    void validate_commit() const override
    {
        ++d_validate_commit_calls;
        Tpetra::getDefaultComm()->barrier();
        if (d_arm_throw && d_throw_in_validate && Tpetra::getDefaultComm()->getRank() == d_inject_throw_rank)
            throw std::runtime_error("Injected failure in validate_commit.");
    }

    void commit() noexcept override
    {
        d_state.committed_outward_energy += d_state.trial_outward_energy;
        ++d_state.commits;
    }

    double committed_outward_energy() const noexcept { return d_state.committed_outward_energy; }
    int commits() const noexcept { return d_state.commits; }
    int preview_calls() const noexcept { return d_preview_calls; }
    int restore_calls() const noexcept { return d_restore_calls; }
    int validate_commit_calls() const noexcept { return d_validate_commit_calls; }
    void fail_next_restore(RestoreFailure failure) { d_restore_failure = failure; }
    void arm_failure(bool arm, bool in_preview = false, bool in_residual = false, bool in_validate = false)
    {
        d_arm_throw = arm;
        d_throw_in_preview = in_preview;
        d_throw_in_residual = in_residual;
        d_throw_in_validate = in_validate;
    }

private:
    std::vector<std::string> d_patches;
    double d_flux = 0.0;
    std::string d_signature;
    int d_inject_throw_rank = -1;
    bool d_arm_throw = false;
    bool d_throw_in_preview = false;
    bool d_throw_in_residual = false;
    bool d_throw_in_validate = false;
    bool d_emit_nonfinite_flux = false;
    int d_preview_calls = 0;
    int d_restore_calls = 0;
    mutable int d_validate_commit_calls = 0;
    std::optional<RestoreFailure> d_restore_failure;
    Saved d_state;
};

/** Coupled two-capacity lumped wall node solved backward-Euler from the accepted wall state. */
struct TwoCapacityParticipant final : public ThermalStepParticipant<Pack>
{
    struct Saved final : State
    {
        double wall_temperature = 300.0;
        double candidate_wall_temperature = 300.0;
        double time = 0.0;
        double dt = 0.0;
        double trial_outward_energy = 0.0;
        double committed_outward_energy = 0.0;
        int commits = 0;
        std::vector<double> guess;
    };

    TwoCapacityParticipant(
        std::string patch, double wall_capacity_j_per_k, double conductance_w_per_m2k, double initial_wall_temperature)
        : d_patch(std::move(patch)), d_wall_capacity(wall_capacity_j_per_k), d_h(conductance_w_per_m2k)
    {
        d_state.wall_temperature = initial_wall_temperature;
        d_state.candidate_wall_temperature = initial_wall_temperature;
    }

    std::string configuration_signature() const override
    {
        return "two-capacity:" + d_patch + ":" + std::to_string(d_wall_capacity) + ":" + std::to_string(d_h);
    }

    SP<const State> capture_state() const override { return std::make_shared<const Saved>(d_state); }
    void restore_state(const State& state) override { d_state = dynamic_cast<const Saved&>(state); }

    void begin_substep(scalar_type time, scalar_type time_step) override
    {
        d_state.time = time;
        d_state.dt = time_step;
        d_state.candidate_wall_temperature = d_state.wall_temperature;
        d_state.trial_outward_energy = 0.0;
    }

    SP<const boundary_cache_type> preview_trial(SP<const mesh_type> mesh, const field_type& guess) override
    {
        const auto view = guess.owned_read_view();
        d_state.guess.resize(mesh->num_owned_cells());
        for (std::size_t c = 0; c < d_state.guess.size(); ++c)
            d_state.guess[c] = view(static_cast<LO>(c), 0);

        double local_area = 0.0;
        double local_weighted_T = 0.0;
        for (const auto& [id, batch] : mesh->boundary_batches())
        {
            if (mesh->boundary_batch_name(id) != d_patch)
                continue;
            for (const auto face : batch.face_lids)
            {
                if (!mesh->is_owned_face(face) || !mesh->is_owned_cell(mesh->owner_cell(face)))
                    continue;
                const LO owner = mesh->owner_cell(face);
                const double area = mesh->face_area(face);
                local_area += area;
                local_weighted_T += area * view(owner, 0);
            }
        }
        std::array<double, 2> local{local_area, local_weighted_T}, global{};
        Teuchos::reduceAll(*mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 2, local.data(), global.data());
        const double total_area = global[0];
        const double Tf = total_area > 0.0 ? global[1] / total_area : d_state.wall_temperature;

        const double K = d_h * total_area;
        const double Tw_new =
            (d_wall_capacity * d_state.wall_temperature + d_state.dt * K * Tf) / (d_wall_capacity + d_state.dt * K);
        d_state.candidate_wall_temperature = Tw_new;

        auto cache = std::make_shared<boundary_cache_type>();
        cache->mesh = mesh;
        double local_energy = 0.0;
        for (const auto& [id, batch] : mesh->boundary_batches())
        {
            if (mesh->boundary_batch_name(id) != d_patch)
                continue;
            cache->value[id] = Arr<double>(batch.face_lids.size(), 0.0);
            for (std::size_t i = 0; i < batch.face_lids.size(); ++i)
            {
                const LO face = batch.face_lids[i];
                const double Tface = mesh->is_owned_face(face) ? view(mesh->owner_cell(face), 0) : Tf;
                const double q = d_h * (Tface - Tw_new);
                cache->value[id][i] = q;
                if (mesh->is_owned_face(face) && mesh->is_owned_cell(mesh->owner_cell(face)))
                    local_energy += d_state.dt * mesh->face_area(face) * q;
            }
        }
        Teuchos::reduceAll(
            *mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_energy, &d_state.trial_outward_energy);
        return cache;
    }

    scalar_type residual(const field_type& solved) const override
    {
        double local = 0.0, global = 0.0;
        const auto view = solved.owned_read_view();
        for (std::size_t c = 0; c < d_state.guess.size(); ++c)
            local = std::max(local, std::abs(view(static_cast<LO>(c), 0) - d_state.guess[c]) / 1.0e-10);
        Teuchos::reduceAll(*solved.mesh().owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local, &global);
        return global;
    }

    void validate_commit() const override
    {
        if (!std::isfinite(d_state.candidate_wall_temperature))
            throw std::runtime_error("Invalid candidate wall temperature.");
    }

    void commit() noexcept override
    {
        d_state.wall_temperature = d_state.candidate_wall_temperature;
        d_state.committed_outward_energy += d_state.trial_outward_energy;
        ++d_state.commits;
    }

    double wall_temperature() const noexcept { return d_state.wall_temperature; }
    double committed_outward_energy() const noexcept { return d_state.committed_outward_energy; }

private:
    std::string d_patch;
    double d_wall_capacity = 1.0;
    double d_h = 1.0;
    Saved d_state;
};

/** Real in-repo composition: SolidHeatSolveDriver slab + LumpedInnerCavityDriver::preview. */
struct RealSolidCavityParticipant final : public ThermalStepParticipant<Pack>
{
    using SolidMesh = SolidSubdomain<Pack>;
    using SolidField = ScalarCellFieldStored<Pack, SolidMesh>;
    using SolidEq = SolidHeatConductionEquation<Pack>;

    struct Saved final : State
    {
        std::vector<double> baseline_solid_T;
        std::vector<double> candidate_solid_T;
        LumpedInnerCavityState baseline_cavity;
        LumpedInnerCavityState candidate_cavity;
        double dt = 0.0;
        double trial_outward_energy = 0.0;
        double trial_cavity_energy_transfer = 0.0;
        double committed_outward_energy = 0.0;
        int commits = 0;
        std::vector<double> guess;
    };

    RealSolidCavityParticipant(double solid_rho, double solid_cp, double solid_k, double h_sf, double h_cav,
        double initial_T, std::string fluid_patch)
        : d_solid_rho(solid_rho), d_solid_cp(solid_cp), d_solid_k(solid_k), d_h_sf(h_sf), d_h_cav(h_cav),
          d_fluid_patch(std::move(fluid_patch))
    {
        Mesh::DistributionOptions sdist;
        sdist.allow_empty_partitions = true;
        sdist.orthogonal_partitions = {1, 1, static_cast<std::size_t>(world_ranks())};
        auto cart = std::make_shared<Mesh::Cartesian>(
            Vec3D<ArrReal>{ArrReal{0.0, d_solid_dx}, ArrReal{0.0, 1.0}, ArrReal{0.0, 0.25, 0.5, 0.75, 1.0}});
        auto parent = std::make_shared<Mesh>(std::move(cart), sdist);
        d_solid_mesh = std::make_shared<SolidMesh>(
            std::move(parent), [](Pack::global_ordinal_type, const SolidMesh::Vec3&) { return true; });
        d_solid_T = std::make_unique<SolidField>(d_solid_mesh, initial_T, "solid_T");
        d_solid_driver = std::make_unique<SolidHeatSolveDriver<Pack>>(d_solid_mesh);

        BoussinesqModelOptions mat_opts;
        mat_opts.reference_density = mat_opts.density = solid_rho;
        mat_opts.specific_heat_capacity = solid_cp;
        mat_opts.thermal_conductivity = solid_k;
        d_solid_mat =
            std::make_unique<MaterialPropertyFields<Pack, SolidMesh>>(d_solid_mesh, mat_opts, TimeStepperOptions{});

        LumpedInnerCavityOptions cav_opts;
        cav_opts.volume = 1.0;
        cav_opts.dry_air_mass = 2.0;
        cav_opts.dry_air_cp = 1000.0;
        cav_opts.saturation_pressure = [](real_t t) { return 3000.0 * std::exp(0.05 * (t - 300.0)); };
        d_cavity_model = std::make_unique<LumpedInnerCavityModel>(cav_opts, LumpedInnerCavityState{initial_T, 0.0});

        d_state.baseline_solid_T = read_solid();
        d_state.candidate_solid_T = d_state.baseline_solid_T;
        d_state.baseline_cavity = d_cavity_model->state();
        d_state.candidate_cavity = d_state.baseline_cavity;
    }

    std::string configuration_signature() const override { return "real-solid-cavity-v1:" + d_fluid_patch; }

    SP<const State> capture_state() const override { return std::make_shared<const Saved>(d_state); }

    void restore_state(const State& state) override
    {
        d_state = dynamic_cast<const Saved&>(state);
        write_solid(d_state.candidate_solid_T);
        d_cavity_model->set_state(d_state.baseline_cavity);
    }

    void begin_substep(scalar_type, scalar_type time_step) override
    {
        d_state.dt = time_step;
        d_state.candidate_solid_T = d_state.baseline_solid_T;
        d_state.candidate_cavity = d_state.baseline_cavity;
        d_state.trial_outward_energy = 0.0;
        d_state.trial_cavity_energy_transfer = 0.0;
        write_solid(d_state.baseline_solid_T);
    }

    SP<const boundary_cache_type> preview_trial(SP<const mesh_type> fluid_mesh, const field_type& guess) override
    {
        const auto view = guess.owned_read_view();
        d_state.guess.resize(fluid_mesh->num_owned_cells());
        double local_Tf_sum = 0.0, local_area = 0.0;
        for (std::size_t c = 0; c < d_state.guess.size(); ++c)
            d_state.guess[c] = view(static_cast<LO>(c), 0);
        for (const auto& [id, batch] : fluid_mesh->boundary_batches())
        {
            if (fluid_mesh->boundary_batch_name(id) != d_fluid_patch)
                continue;
            for (const auto face : batch.face_lids)
                if (fluid_mesh->is_owned_face(face) && fluid_mesh->is_owned_cell(fluid_mesh->owner_cell(face)))
                {
                    const double area = fluid_mesh->face_area(face);
                    local_area += area;
                    local_Tf_sum += area * view(fluid_mesh->owner_cell(face), 0);
                }
        }
        std::array<double, 2> lval{local_area, local_Tf_sum}, gval{};
        Teuchos::reduceAll(*fluid_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 2, lval.data(), gval.data());
        const double Tf = gval[0] > 0.0 ? gval[1] / gval[0] : 300.0;

        const double k_half = 2.0 * d_solid_k / d_solid_dx;
        SolidField old_T(d_solid_mesh, 0.0, "old_solid_T");
        for (std::size_t c = 0; c < d_state.baseline_solid_T.size(); ++c)
            old_T.set_owned_value(static_cast<LO>(c), d_state.baseline_solid_T[c]);
        old_T.sync_ghosts();

        LumpedInnerCavityState cav_iter = d_state.baseline_cavity;
        SolidField trial_T(d_solid_mesh, 0.0, "trial_solid_T");
        trial_T.owned_data().update(1.0, old_T.owned_data(), 0.0);
        trial_T.sync_ghosts();
        LumpedInnerCavityStep cav_step{};
        const double k_cav_eff = k_half * d_h_cav / (k_half + d_h_cav);

        for (int it = 0; it < 20; ++it)
        {
            BoundaryConditionSet bcs;
            bcs.convection["xmin"].heat_transfer_coefficient = d_h_sf;
            bcs.convection["xmin"].ambient_temperature = Tf;
            bcs.convection["xmax"].heat_transfer_coefficient = d_h_cav;
            bcs.convection["xmax"].ambient_temperature = cav_iter.temperature;
            SolidEq eq(d_solid_mesh, bcs);
            LinearSolverOptions lopts;
            lopts.tolerance = 1.0e-13;
            d_solid_driver->advance(
                eq, old_T, d_state.dt, *d_solid_mat, trial_T, FVM::NonOrthogonalTreatment::Implicit, lopts);

            double local_Ts = 0.0, local_sarea = 0.0;
            for (const auto& [id, batch] : d_solid_mesh->boundary_batches())
                if (d_solid_mesh->boundary_batch_name(id) == "xmax")
                    for (const auto face : batch.face_lids)
                        if (d_solid_mesh->is_owned_face(face))
                        {
                            const double Ts = trial_T.value(d_solid_mesh->owner_cell(face));
                            const double a = d_solid_mesh->face_area(face);
                            local_Ts += a * Ts;
                            local_sarea += a;
                        }
            std::array<double, 2> sl{local_sarea, local_Ts}, sg{};
            Teuchos::reduceAll(
                *d_solid_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 2, sl.data(), sg.data());
            const double Ts_cell_xmax = sg[0] > 0.0 ? sg[1] / sg[0] : 300.0;
            const double Ts_surf_xmax = (k_half * Ts_cell_xmax + d_h_cav * cav_iter.temperature) / (k_half + d_h_cav);

            InnerCavitySurface surf;
            surf.name = "xmax";
            surf.area = sg[0];
            surf.temperature = Ts_surf_xmax;
            surf.convection.heat_transfer_coefficient = d_h_cav;
            LumpedInnerCavityModel snapshot(d_cavity_model->options(), d_state.baseline_cavity);
            cav_step = d_cavity_driver.preview(snapshot, d_state.dt, std::array{surf});
            const double dTc = std::abs(cav_step.state.temperature - cav_iter.temperature);
            cav_iter = cav_step.state;
            if (dTc < 1.0e-12)
                break;
        }
        (void) k_cav_eff;

        d_state.candidate_solid_T.resize(d_solid_mesh->num_owned_cells());
        for (std::size_t c = 0; c < d_state.candidate_solid_T.size(); ++c)
            d_state.candidate_solid_T[c] = trial_T.local_value(static_cast<LO>(c));
        write_solid(d_state.candidate_solid_T);
        d_state.candidate_cavity = cav_step.state;
        d_state.trial_cavity_energy_transfer = cav_step.exchange.air_energy_rate * d_state.dt;

        double local_Ts_xmin = 0.0, local_xmin_a = 0.0;
        for (const auto& [id, batch] : d_solid_mesh->boundary_batches())
            if (d_solid_mesh->boundary_batch_name(id) == "xmin")
                for (const auto face : batch.face_lids)
                    if (d_solid_mesh->is_owned_face(face))
                    {
                        local_Ts_xmin += d_solid_mesh->face_area(face) * trial_T.value(d_solid_mesh->owner_cell(face));
                        local_xmin_a += d_solid_mesh->face_area(face);
                    }
        std::array<double, 2> xloc{local_xmin_a, local_Ts_xmin}, xg{};
        Teuchos::reduceAll(*d_solid_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 2, xloc.data(), xg.data());
        const double Ts_cell_xmin = xg[0] > 0.0 ? xg[1] / xg[0] : 300.0;
        const double k_sf_eff = (k_half * d_h_sf) / (k_half + d_h_sf);

        auto cache = std::make_shared<boundary_cache_type>();
        cache->mesh = fluid_mesh;
        double local_power = 0.0;
        for (const auto& [id, batch] : fluid_mesh->boundary_batches())
        {
            if (fluid_mesh->boundary_batch_name(id) != d_fluid_patch)
                continue;
            cache->value[id] = Arr<double>(batch.face_lids.size(), 0.0);
            for (std::size_t i = 0; i < batch.face_lids.size(); ++i)
            {
                const LO face = batch.face_lids[i];
                const double Tcell = fluid_mesh->is_owned_face(face) ? view(fluid_mesh->owner_cell(face), 0) : Tf;
                const double q = k_sf_eff * (Tcell - Ts_cell_xmin);
                cache->value[id][i] = q;
                if (fluid_mesh->is_owned_face(face) && fluid_mesh->is_owned_cell(fluid_mesh->owner_cell(face)))
                    local_power += fluid_mesh->face_area(face) * q;
            }
        }
        double global_power = 0.0;
        Teuchos::reduceAll(
            *fluid_mesh->owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, 1, &local_power, &global_power);
        d_state.trial_outward_energy = global_power * d_state.dt;
        return cache;
    }

    scalar_type residual(const field_type& solved) const override
    {
        double local = 0.0, global = 0.0;
        const auto view = solved.owned_read_view();
        for (std::size_t c = 0; c < d_state.guess.size(); ++c)
            local = std::max(local, std::abs(view(static_cast<LO>(c), 0) - d_state.guess[c]) / 1.0e-10);
        Teuchos::reduceAll(*solved.mesh().owned_cell_map()->getComm(), Teuchos::REDUCE_MAX, 1, &local, &global);
        return global;
    }

    void validate_commit() const override
    {
        for (double t : d_state.candidate_solid_T)
            if (!(std::isfinite(t) && t > 0.0))
                throw std::runtime_error("Invalid candidate solid temperature.");
        if (!std::isfinite(d_state.candidate_cavity.temperature))
            throw std::runtime_error("Invalid candidate cavity state.");
    }

    void commit() noexcept override
    {
        d_state.baseline_solid_T = d_state.candidate_solid_T;
        d_state.baseline_cavity = d_state.candidate_cavity;
        d_state.committed_outward_energy += d_state.trial_outward_energy;
        ++d_state.commits;
        d_cavity_model->set_state(d_state.baseline_cavity);
    }

    double solid_internal_energy() const
    {
        double local = 0.0;
        for (std::size_t c = 0; c < d_state.baseline_solid_T.size(); ++c)
            local +=
                d_solid_rho * d_solid_cp * d_solid_mesh->cell_volume(static_cast<LO>(c)) * d_state.baseline_solid_T[c];
        return global_sum(*d_solid_mesh, local);
    }
    double cavity_internal_energy() const { return d_cavity_model->internal_energy(); }
    double committed_outward_energy() const noexcept { return d_state.committed_outward_energy; }

private:
    std::vector<double> read_solid() const
    {
        std::vector<double> vals(d_solid_mesh->num_owned_cells());
        for (std::size_t c = 0; c < vals.size(); ++c)
            vals[c] = d_solid_T->local_value(static_cast<LO>(c));
        return vals;
    }
    void write_solid(const std::vector<double>& vals)
    {
        for (std::size_t c = 0; c < vals.size(); ++c)
            d_solid_T->set_owned_value(static_cast<LO>(c), vals[c]);
        d_solid_T->sync_ghosts();
    }

    double d_solid_rho, d_solid_cp, d_solid_k, d_h_sf, d_h_cav;
    double d_solid_dx = 0.1;
    std::string d_fluid_patch;
    SP<const SolidMesh> d_solid_mesh;
    std::unique_ptr<SolidField> d_solid_T;
    std::unique_ptr<SolidHeatSolveDriver<Pack>> d_solid_driver;
    std::unique_ptr<MaterialPropertyFields<Pack, SolidMesh>> d_solid_mat;
    std::unique_ptr<LumpedInnerCavityModel> d_cavity_model;
    LumpedInnerCavityDriver d_cavity_driver;
    Saved d_state;
};

struct LiquidSetup
{
    std::shared_ptr<Mesh> mesh;
    std::shared_ptr<const SpeciesCatalog> catalog;
    std::shared_ptr<const ReactionMechanism> mechanism;
    std::shared_ptr<const MixtureThermodynamics> liquid;
    std::shared_ptr<const MixtureThermodynamics> gas;
    std::shared_ptr<Flow> flow;
    double cp_liquid = 4000.0;
    double rho_liquid = 1000.0;
    double initial_T = 300.0;
    double initial_p = 100000.0;

    static LiquidSetup create(std::shared_ptr<Mesh> grid, double T0 = 300.0, double rho0 = 1000.0, double cp = 4000.0,
        double expansion = 0.0, double compressibility = 0.0, bool separate_mode = false, bool dry_liquid = false,
        bool partial_dry_xmax = false, ThermodynamicBounds eos_bounds = {200.0, 2000.0, 10000.0, 2000000.0})
    {
        LiquidSetup s;
        s.mesh = std::move(grid);
        s.initial_T = T0;
        s.rho_liquid = rho0;
        s.cp_liquid = cp;
        s.catalog = std::make_shared<const SpeciesCatalog>(
            std::vector<SpeciesDefinition>{{liquid_id, "water", 1.0, {{"H2O", 1}}, {SpeciesPhase::Liquid}},
                {gas_id, "air", 1.0, {{"N2", 1}}, {SpeciesPhase::Dissolved, SpeciesPhase::Resolved}}});
        s.mechanism = std::make_shared<const ReactionMechanism>(
            s.catalog, std::vector<ReactionDefinition>{}, EnergyConvention::SensibleEnergy);
        s.liquid = make_linear_compressible_mixture_liquid(
            s.catalog, eos_bounds,
            [T0, rho0, cp, expansion, compressibility](std::span<const double>)
            {
                return LinearCompressibleMixtureLiquid{
                    T0, 100000.0, rho0, cp, expansion, compressibility, 0.0, 0.0, 0.6};
            },
            EnergyConvention::SensibleEnergy);
        s.gas = make_ideal_gas_mixture(s.catalog, std::vector<IdealGasCaloricSpecies>(2, {1000.0, T0, 0.0}), eos_bounds,
            EnergyConvention::SensibleEnergy, 1.0);

        Flow::Options opts;
        opts.thermal_mode = separate_mode ? PhaseThermalMode::SeparatePhaseTemperatures : PhaseThermalMode::Equilibrium;
        opts.minimum_pressure = 10000.0;
        opts.maximum_pressure = 2000000.0;
        opts.linear.preconditioner = LinearPreconditioner::None;
        opts.linear.tolerance = 1.0e-12;
        opts.thermal_relative_tolerance = 1.0e-11;
        opts.conservation_relative_tolerance = 1.0e-10;
        opts.volume_relative_tolerance = 1.0e-10;
        opts.maximum_correctors = 25;
        opts.phase_roles = {{Flow::PhaseRole::BulkLiquid, "liquid"}, {Flow::PhaseRole::BulkGas, "gas"}};

        s.flow = std::make_shared<Flow>(s.mesh, std::vector{s.liquid, s.gas}, opts);

        Flow::State st;
        st.thermodynamic_pressure = s.initial_p;
        st.time = 0.0;
        for (std::size_t c = 0; c < s.mesh->num_owned_cells(); ++c)
        {
            const LO cell_lid = static_cast<LO>(c);
            const double vol = s.mesh->cell_volume(cell_lid);
            const auto center = s.mesh->cell_centroid(cell_lid);
            const bool is_dry_cell = dry_liquid || (partial_dry_xmax && center.x > 1.0);
            auto& cell = st.cells.emplace_back();
            if (is_dry_cell)
            {
                const double mg = s.gas->evaluate(T0, s.initial_p, std::array{0.0, 1.0}).density * vol;
                cell.phases = {{s.liquid, {0.0, 0.0}, s.initial_p, 0.0, 0.0}, {s.gas, {0.0, mg}, s.initial_p, 0.0, T0}};
            }
            else
            {
                const double ml = rho0 * vol;
                cell.phases = {{s.liquid, {ml, 0.0}, s.initial_p, 0.0, T0}, {s.gas, {0.0, 0.0}, s.initial_p, 0.0, 0.0}};
            }
        }
        s.flow->initialize(st);
        return s;
    }

    ReactingMixtureOptions reacting_options(
        SP<ThermalStepParticipant<Pack>> participant = nullptr, std::size_t recipient = liquid_phase) const
    {
        ReactingMixtureOptions ropts;
        ropts.mechanism = mechanism;
        ropts.phases = {{SpeciesPhase::Liquid, {}, {SpeciesPhase::Liquid, SpeciesPhase::Dissolved}},
            {SpeciesPhase::Resolved, "", {}}};
        ropts.liquid_phase = liquid_phase;
        ropts.heat_phase = liquid_phase;
        ropts.maximum_correctors = 25;
        ropts.source_relative_tolerance = 1.0e-10;
        if (participant)
        {
            auto vt = std::make_shared<MixtureVesselThermalOptions>();
            vt->participant = std::move(participant);
            vt->recipient_phase = recipient;
            vt->minimum_relaxation = 0.1;
            ropts.vessel_thermal = vt;
        }
        return ropts;
    }
};

double fluid_internal_energy(const Mesh& mesh, const Flow::State& state)
{
    double local = 0.0;
    for (const auto& cell : state.cells)
        for (const auto& phase : cell.phases)
            local += phase.internal_energy;
    return global_sum(mesh, local);
}

class LowMachVesselThermal : public testing::Test
{
    void SetUp() override
    {
        if (const auto* expected = std::getenv("SIMPLEFLUID_VESSEL_THERMAL_RANKS"))
            ASSERT_EQ(world_ranks(), std::stoi(expected));
        RecordProperty("actual_mpi_ranks", world_ranks());
    }
};

TEST_F(LowMachVesselThermal, LegacyQbmmRestartAndMigrationRejectLiveVesselState)
{
    constexpr double p0 = 1.e5, t0 = 300., rho = 1000., cp = 4000.;
    const auto mesh = make_box_mesh({0., 1.}, {0., 1.}, {0., 1.}, {static_cast<std::size_t>(world_ranks()), 1, 1});
    const auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{liquid_id, "water", 1., {{"H2O", 1}}, {SpeciesPhase::Liquid}},
            {gas_id, "air", 1., {{"N2", 1}}, {SpeciesPhase::Dissolved, SpeciesPhase::Dispersed}}});
    const ThermodynamicBounds bounds{200., 2000., 10000., 2000000.};
    const auto liquid = make_linear_compressible_mixture_liquid(catalog, bounds,
        [](std::span<const double>) { return LinearCompressibleMixtureLiquid{t0, p0, rho, cp, 0., 0., 0., 0., 0.6}; });
    const auto gas = make_ideal_gas_mixture(
        catalog, std::vector<IdealGasCaloricSpecies>(2, {1000., t0, 0.}), bounds, liquid->energy_convention(), 1.);
    const std::vector eos{liquid, gas};
    Flow::Options options;
    options.minimum_pressure = bounds.minimum_pressure;
    options.maximum_pressure = bounds.maximum_pressure;
    options.linear.preconditioner = LinearPreconditioner::None;
    options.phase_roles = {{Flow::PhaseRole::BulkLiquid, "liquid"}, {Flow::PhaseRole::DispersedGas, "bubbles"}};
    options.qbmm_eos_law_identities = {
        ThermalLawIdentity{"legacy restart test liquid", 1, catalog->fingerprint()}, std::nullopt};

    Flow::State initial;
    initial.thermodynamic_pressure = p0;
    Flow::QbmmInitialization shapes;
    for (std::size_t c = 0; c < mesh->num_owned_cells(); ++c)
    {
        auto& cell = initial.cells.emplace_back();
        cell.phases = {{liquid, {rho, 0.}, p0, 0., t0}, {gas, {0., 0.}, p0, 0., 0.}};
        cell.phase_numbers = {std::nullopt, 0.};
        shapes.cells.push_back({std::nullopt, Flow::QbmmMonodisperse{}});
    }
    Flow count_only(mesh, eos, options);
    count_only.initialize(initial);
    const auto saved = count_only.checkpoint();

    options.qbmm_families = {
        nullptr, std::make_shared<const QbmmPopulationSchema>(catalog, catalog->fingerprint(), "bubbles",
                     options.phase_roles[gas_phase], 1., std::vector<QbmmMassFraction>{{liquid_id, 0.}, {gas_id, 1.}})};
    auto flow = std::make_shared<Flow>(mesh, eos, options);
    flow->initialize_qbmm(initial, shapes);
    const auto legacy = flow->serialize_qbmm_restart();
    ASSERT_FALSE(legacy.empty());
    EXPECT_NO_THROW(flow->restore_qbmm_checkpoint(count_only, saved, shapes));

    auto participant = std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"xmax"}, -100.);
    ReactingMixtureOptions reacting;
    reacting.mechanism = std::make_shared<const ReactionMechanism>(
        catalog, std::vector<ReactionDefinition>{}, liquid->energy_convention());
    reacting.phases = {{SpeciesPhase::Liquid, {}, {SpeciesPhase::Liquid, SpeciesPhase::Dissolved}},
        {SpeciesPhase::Dispersed, "bubbles", {}}};
    reacting.vessel_thermal =
        std::make_shared<const MixtureVesselThermalOptions>(MixtureVesselThermalOptions{participant, liquid_phase});
    Coupler controller(flow, std::move(reacting));
    controller.advance(.01);
    const auto accepted_time = flow->state().time;
    const auto accepted_revision = flow->state().revision;
    const auto wall_energy = participant->committed_outward_energy();
    ASSERT_NE(wall_energy, 0.);

    EXPECT_THROW((void) flow->serialize_qbmm_restart(), std::invalid_argument);
    EXPECT_THROW((void) controller.serialize_qbmm_restart(), std::invalid_argument);
    EXPECT_THROW(controller.restore_qbmm_restart(legacy), std::invalid_argument);
    EXPECT_THROW(controller.restore_qbmm_checkpoint(count_only, saved, shapes), std::invalid_argument);
    EXPECT_EQ(flow->state().time, accepted_time);
    EXPECT_EQ(flow->state().revision, accepted_revision);
    EXPECT_EQ(participant->committed_outward_energy(), wall_energy);
    EXPECT_EQ(participant->commits(), 1);
}

TEST_F(LowMachVesselThermal, ZeroFluxMatchesParticipantDisabledBitForBit)
{
    const auto mesh_a =
        make_box_mesh({0.0, 0.5, 1.0}, {0.0, 1.0}, {0.0, 1.0}, {static_cast<std::size_t>(world_ranks()), 1, 1});
    const auto mesh_b =
        make_box_mesh({0.0, 0.5, 1.0}, {0.0, 1.0}, {0.0, 1.0}, {static_cast<std::size_t>(world_ranks()), 1, 1});

    auto a = LiquidSetup::create(mesh_a, 300.0, 1000.0, 4000.0, 0.0, 1.0e-9);
    auto b = LiquidSetup::create(mesh_b, 300.0, 1000.0, 4000.0, 0.0, 1.0e-9);

    auto zero_part = std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"xmax"}, 0.0);
    Coupler ca(a.flow, a.reacting_options(nullptr));
    Coupler cb(b.flow, b.reacting_options(zero_part));

    const auto da = ca.advance(0.25);
    const auto db = cb.advance(0.25);

    ASSERT_FALSE(da.vessel_thermal.has_value());
    ASSERT_TRUE(db.vessel_thermal.has_value());
    EXPECT_EQ(db.vessel_thermal->outward_energy_j, 0.0);
    EXPECT_EQ(db.vessel_thermal->fluid_heat_added_j, 0.0);
    EXPECT_EQ(db.vessel_thermal->recipient_phase, liquid_phase);
    EXPECT_EQ(db.correctors, da.correctors);
    EXPECT_EQ(zero_part->committed_outward_energy(), 0.0);
    EXPECT_EQ(zero_part->commits(), 1);
    EXPECT_EQ(db.flow.pressure_work, da.flow.pressure_work);
    EXPECT_EQ(db.chemical_heat, da.chemical_heat);
    EXPECT_EQ(db.external_heat, da.external_heat);

    ASSERT_EQ(a.flow->state().cells.size(), b.flow->state().cells.size());
    for (std::size_t c = 0; c < a.flow->state().cells.size(); ++c)
    {
        EXPECT_EQ(b.flow->state().cells[c].phases[liquid_phase].internal_energy,
            a.flow->state().cells[c].phases[liquid_phase].internal_energy);
        EXPECT_EQ(b.flow->state().cells[c].phases[liquid_phase].temperature,
            a.flow->state().cells[c].phases[liquid_phase].temperature);
    }

    // Prescribed ALE zero-flux parity (compressible liquid + bounded lid displacement within EOS pressure bounds)
    auto ma = make_box_mesh({0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}, {static_cast<std::size_t>(world_ranks()), 1, 1});
    auto mb = make_box_mesh({0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}, {static_cast<std::size_t>(world_ranks()), 1, 1});
    auto sa = LiquidSetup::create(ma, 300.0, 1000.0, 4000.0, 0.0, 1.0e-6);
    auto sb = LiquidSetup::create(mb, 300.0, 1000.0, 4000.0, 0.0, 1.0e-6);
    auto roa = sa.reacting_options(nullptr);
    auto rob = sb.reacting_options(std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"xmax"}, 0.0));
    auto motion = [](std::shared_ptr<Mesh> gm)
    {
        return std::make_shared<MixturePlanarMotionProvider>(MixturePlanarMotionProvider{
            std::move(gm), {}, "zero_flux_expansion", 1, [](double t, double dt) { return 1.0 + 0.02 * (t + dt); }});
    };
    roa.planar_motion = motion(ma);
    rob.planar_motion = motion(mb);
    Coupler caa(sa.flow, roa);
    Coupler cbb(sb.flow, rob);
    const auto daa = caa.advance(0.5);
    const auto dbb = cbb.advance(0.5);
    EXPECT_EQ(dbb.vessel_thermal->outward_energy_j, 0.0);
    EXPECT_EQ(fluid_internal_energy(*mb, sb.flow->state()), fluid_internal_energy(*ma, sa.flow->state()));
}

TEST_F(LowMachVesselThermal, HotAndColdWallFluxesConserveSignedJoulesAndSeparateReceipts)
{
    const double dt = 0.5;
    const double wall_flux_out_hot = -2.0e5;  // Negative outward => heats fluid
    const double wall_flux_out_cold = +1.5e5; // Positive outward => cools fluid

    auto run_case = [&](double flux, bool with_internal_source)
    {
        auto mesh = make_box_mesh({0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}, {static_cast<std::size_t>(world_ranks()), 1, 1});
        auto setup = LiquidSetup::create(mesh, 320.0, 1000.0, 4000.0, 0.0, 0.0);
        auto part =
            std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"xmax"}, flux, "hot-cold-check");
        auto ropts = setup.reacting_options(part);
        if (with_internal_source)
        {
            ropts.source_identity = "independent-source-energy";
            ropts.source = [](const CoupledReactionContext&, double)
            {
                ReactionSourceInput in;
                in.heat.integratedEnergy = 2.0e4; // W/m^3 * 1m^3 * dt
                return in;
            };
        }
        Coupler coupler(setup.flow, ropts);
        const double u0 = fluid_internal_energy(*mesh, setup.flow->state());
        const auto diag = coupler.advance(dt);
        const double u1 = fluid_internal_energy(*mesh, setup.flow->state());
        return std::tuple{diag, u1 - u0, part->committed_outward_energy(), setup.flow->state()};
    };

    const auto [d_hot, du_hot, host_hot, state_hot] = run_case(wall_flux_out_hot, true);
    ASSERT_TRUE(d_hot.vessel_thermal.has_value());
    ASSERT_TRUE(d_hot.flow.vessel_thermal.has_value());
    EXPECT_LT(d_hot.vessel_thermal->outward_energy_j, 0.0);
    EXPECT_GT(d_hot.vessel_thermal->fluid_heat_added_j, 0.0);
    EXPECT_NEAR(d_hot.vessel_thermal->outward_energy_j, dt * wall_flux_out_hot, 1.0e-10);
    EXPECT_NEAR(d_hot.vessel_thermal->fluid_heat_added_j, -dt * wall_flux_out_hot, 1.0e-10);
    EXPECT_NEAR(host_hot, d_hot.vessel_thermal->outward_energy_j, 1.0e-10);
    EXPECT_NEAR(d_hot.external_heat, 2.0e4, 1.0e-8);
    EXPECT_NEAR(du_hot, d_hot.external_heat + d_hot.vessel_thermal->fluid_heat_added_j + d_hot.flow.pressure_work,
        1.0e-10 * std::max(1.0, std::abs(du_hot)));
    if (!state_hot.cells.empty())
        EXPECT_GT(state_hot.cells[0].phases[liquid_phase].temperature, 320.0);

    const auto [d_cold, du_cold, host_cold, state_cold] = run_case(wall_flux_out_cold, false);
    ASSERT_TRUE(d_cold.vessel_thermal.has_value());
    EXPECT_GT(d_cold.vessel_thermal->outward_energy_j, 0.0);
    EXPECT_LT(d_cold.vessel_thermal->fluid_heat_added_j, 0.0);
    EXPECT_NEAR(d_cold.vessel_thermal->outward_energy_j, dt * wall_flux_out_cold, 1.0e-10);
    EXPECT_NEAR(host_cold, d_cold.vessel_thermal->outward_energy_j, 1.0e-10);
    EXPECT_EQ(d_cold.external_heat, 0.0);
    EXPECT_EQ(d_cold.chemical_heat, 0.0);
    EXPECT_NEAR(du_cold, d_cold.vessel_thermal->fluid_heat_added_j + d_cold.flow.pressure_work,
        1.0e-10 * std::max(1.0, std::abs(du_cold)));
    if (!state_cold.cells.empty())
        EXPECT_LT(state_cold.cells[0].phases[liquid_phase].temperature, 320.0);

    if (d_cold.flow.vessel_thermal->face_receipts.size() == 1U)
    {
        const auto& fr = d_cold.flow.vessel_thermal->face_receipts.front();
        EXPECT_DOUBLE_EQ(fr.trial_face_area_m2, 1.0);
        EXPECT_DOUBLE_EQ(fr.outward_heat_flux_w_per_m2, wall_flux_out_cold);
        EXPECT_DOUBLE_EQ(fr.outward_energy_j, dt * wall_flux_out_cold);
    }
}

TEST_F(LowMachVesselThermal, SectionalSourceAndWallHeatUseLaplaceShiftedGasPressure)
{
    constexpr double p0 = 8.0, T0 = 2.0, sigma = 0.5, radius = 0.25, count = 4.0;
    constexpr double sphere = 4.0 * std::numbers::pi / 3.0;
    constexpr double gas_volume = count * sphere * radius * radius * radius;
    constexpr double gas_mass_per_bubble = (p0 + 2 * sigma / radius) * (gas_volume / count) / T0;
    constexpr double gas_mass = count * gas_mass_per_bubble, liquid_mass = 16.0 * (1.0 - gas_volume);
    constexpr double cv = 2.0, dt = 0.125, outward_flux = -2.0;
    constexpr ThermodynamicBounds gas_bounds{0.25, 12.0, 10.0, 128.0};
    auto mesh = make_box_mesh({0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}, {static_cast<std::size_t>(world_ranks()), 1, 1});
    auto catalog = std::make_shared<const SpeciesCatalog>(
        std::vector<SpeciesDefinition>{{liquid_id, "solvent", 1.0, {{"L", 1}}, {SpeciesPhase::Liquid}},
            {gas_id, "vapor", 1.0, {{"G", 1}}, {SpeciesPhase::Dissolved, SpeciesPhase::Dispersed}}});
    const auto liquid =
        make_linear_compressible_mixture_liquid(catalog, {0.25, 12.0, 2.0, 128.0}, [](std::span<const double>)
            { return LinearCompressibleMixtureLiquid{T0, p0, 16.0, cv, 0.0, 0.0, 0.0, 0.0, 0.0}; });
    const auto gas = make_ideal_gas_mixture(catalog, std::vector<IdealGasCaloricSpecies>(2, {cv, T0, 0.0}), gas_bounds,
        EnergyConvention::IncludesFormationEnergy, 1.0);

    Flow::Options opts;
    opts.minimum_pressure = 2.0;
    opts.maximum_pressure = 32.0;
    opts.linear.preconditioner = LinearPreconditioner::None;
    opts.linear.tolerance = 1.0e-12;
    opts.phase_roles = {{Flow::PhaseRole::BulkLiquid, "solution"}, {Flow::PhaseRole::DispersedGas, "bubbles"}};
    const auto family = std::make_shared<const EqmomPopulationSchema>(catalog, catalog->fingerprint(), "bubbles",
        opts.phase_roles[gas_phase], 1.0, std::vector<EqmomMassFraction>{{liquid_id, 0.0}, {gas_id, 1.0}},
        std::vector<EqmomSegmentSpec>{{0.125, 1.0, EqmomKernelKind::Beta, 2, 4}},
        EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum, EqmomUpperBoundaryPolicy::FiniteOutletRequired,
        EqmomClosureVersions{EqmomInversionVersion::StrictCentered});
    opts.eqmom_families = {nullptr, family};
    opts.eqmom_surface_tension_laws = {
        nullptr, std::make_shared<const SurfaceTensionLaw>(
                     make_constant_surface_tension_law(sigma, "wall heat test", 1, 0.25, 12.0))};
    opts.eqmom_model.capillary_domain = {true, true};
    auto flow = std::make_shared<Flow>(mesh, std::vector{liquid, gas}, opts);
    Flow::State initial;
    initial.thermodynamic_pressure = p0;
    for (std::size_t c = 0; c < mesh->num_owned_cells(); ++c)
    {
        auto& cell = initial.cells.emplace_back();
        cell.phases = {{liquid, {liquid_mass, 0.0}, p0, 0.0, T0}, {gas, {0.0, gas_mass}, p0, 0.0, T0}};
        cell.phase_numbers = {std::nullopt, count};
        cell.eqmom_shape = {std::nullopt, eqmom_migrate_mass_pivots(*family, count, cell.phases[gas_phase].moles,
                                              std::array{QbmmAtom{count, gas_mass_per_bubble}})};
    }
    flow->initialize(initial);

    auto participant = std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"xmin"}, outward_flux);
    ReactingMixtureOptions reacting;
    reacting.mechanism =
        std::make_shared<const ReactionMechanism>(catalog, std::vector<ReactionDefinition>{}, gas->energy_convention());
    reacting.phases = {{SpeciesPhase::Liquid, {}, {SpeciesPhase::Liquid, SpeciesPhase::Dissolved}},
        {SpeciesPhase::Dispersed, "bubbles", {}}};
    reacting.vessel_thermal =
        std::make_shared<const MixtureVesselThermalOptions>(MixtureVesselThermalOptions{participant, liquid_phase});
    int source_calls = 0;
    reacting.eqmom_population = std::make_shared<const MixtureEqmomProvider>(MixtureEqmomProvider{
        {"sectional no-change source", 1, catalog->fingerprint()}, [&](const MixtureEqmomContext& ctx)
        {
            ++source_calls;
            const auto& phase = ctx.phases[gas_phase];
            const double volume = ctx.phase_volumes[gas_phase];
            const double r = std::cbrt(volume / (count * sphere));
            const double pressure = phase.absolute_pressure + 2 * sigma / r;
            EXPECT_LT(phase.absolute_pressure, gas_bounds.minimum_pressure);
            EXPECT_GT(pressure, gas_bounds.minimum_pressure);
            EXPECT_NEAR(pressure * volume, gas_mass * phase.temperature, 1.0e-9 * pressure * volume);
            return EqmomEventBatch{};
        }});
    Coupler controller(flow, reacting);
    const auto diagnostics = controller.advance(dt);
    EXPECT_GT(global_sum(*mesh, source_calls), 0);
    ASSERT_TRUE(diagnostics.vessel_thermal);
    EXPECT_GT(diagnostics.vessel_thermal->evaluations, 1);
    EXPECT_NEAR(diagnostics.vessel_thermal->fluid_heat_added_j, -dt * outward_flux, 1.0e-10 * dt);

    // Incompressible liquid fixes the bubble radius, so p0 rises with temperature and net p dV work is zero.
    const double heated_temperature = T0 - dt * outward_flux / (cv * (liquid_mass + gas_mass));
    const double heated_pressure = gas_mass * heated_temperature / gas_volume - 2 * sigma / radius;
    EXPECT_NEAR(flow->state().thermodynamic_pressure, heated_pressure, 1.0e-8 * heated_pressure);
    EXPECT_NEAR(fluid_internal_energy(*mesh, flow->state()), -dt * outward_flux, 1.0e-8 * dt);
    for (const auto& cell : flow->state().cells)
    {
        EXPECT_NEAR(cell.phases[gas_phase].temperature, heated_temperature, 1.0e-8 * heated_temperature);
        EXPECT_EQ(cell.phase_numbers[gas_phase], count);
        EXPECT_DOUBLE_EQ(cell.phases[gas_phase].moles[1], gas_mass);
    }
}

TEST_F(LowMachVesselThermal, WallHeatEntersTheConditionedCaloricPressureCertificate)
{
    constexpr double dt = 0.125, T0 = 1.125, p0 = 1.0;
    constexpr ThermodynamicBounds bounds{1.0, 1.25, 0.5, 2.375};
    auto mesh = make_box_mesh({0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}, {static_cast<std::size_t>(world_ranks()), 1, 1});
    const auto catalog = std::make_shared<const SpeciesCatalog>(std::vector<SpeciesDefinition>{
        {liquid_id, "solvent", 1.0, {{"L", 1}}, {SpeciesPhase::Liquid, SpeciesPhase::Resolved}}});
    const auto liquid = make_linear_compressible_mixture_liquid(catalog, bounds,
        [](std::span<const double>) { return LinearCompressibleMixtureLiquid{1, 1, 2, 1, 0, 0, 0, 0, 0}; });
    const auto gas =
        make_ideal_gas_mixture(catalog, {{1, 1, 0}}, bounds, EnergyConvention::IncludesFormationEnergy, 1.0);

    Flow::Options options;
    options.minimum_pressure = bounds.minimum_pressure;
    options.maximum_pressure = bounds.maximum_pressure;
    options.linear.preconditioner = LinearPreconditioner::None;
    options.linear.tolerance = 1.0e-12;
    options.phase_roles = {{Flow::PhaseRole::BulkLiquid, "liquid"}, {Flow::PhaseRole::BulkGas, "gas"}};
    auto flow = std::make_shared<Flow>(mesh, std::vector{liquid, gas}, options);
    Flow::State initial;
    initial.thermodynamic_pressure = p0;
    if (mesh->num_owned_cells() != 0)
        initial.cells.emplace_back().phases = {{liquid, {2}, p0, 0.25, T0}, {gas, {0}, p0, 0, 0}};
    flow->initialize(initial);

    int certificates = 0;
    const auto identity = [&](const char* name) { return ThermalLawIdentity{name, 1, catalog->fingerprint()}; };
    InterphaseConfiguration transfer;
    transfer.metadata = identity("convert one mole of liquid to gas");
    transfer.stages = {{"evaporate", InterphaseStageKind::Material, {{liquid_id, liquid_phase, gas_phase}}, {}}};
    transfer.phase_enthalpy = {
        std::make_shared<const PartialMolarEnthalpyLaw>(PartialMolarEnthalpyLaw{
            identity("incompressible liquid enthalpy"), bounds, [](double T, double p, std::span<const double>)
            { return PartialMolarEnthalpyPoint{{T - 1 + 0.5 * p}, {1}, {0.5}}; }}),
        nullptr};
    transfer.caloric_domain = std::make_shared<const ConditionedCaloricDomainProvider>(ConditionedCaloricDomainProvider{
        identity("analytic liquid and gas caloric interval"), [&](const ConditionedCaloricQuery& query)
        {
            ++certificates;
            double energy = 0.0;
            for (std::size_t a = 0; a < query.advected_energy.size(); ++a)
            {
                energy += query.advected_energy[a];
                for (const auto term : query.plan.raw_static_energy[a])
                    energy += static_cast<double>(term);
            }
            // One mole of each phase gives H = 3*T - 2 + p/2. The old volume is one.
            // A = -0.25 (without the wall) gives p_min = 2.5, above the supplied upper bound.
            EXPECT_NEAR(energy, 0.25, 1.0e-12);
            const double minimum = 2 * (3 * bounds.minimum_temperature - 2 - energy) - query.mechanical_offset;
            const double maximum = 2 * (3 * bounds.maximum_temperature - 2 - energy) - query.mechanical_offset;
            const double lo = std::max(query.reference_pressure.lower, minimum);
            const double hi = std::min(query.reference_pressure.upper, maximum);
            if (lo > hi)
                return CaloricPressureDomain{CaloricDomainKnowledge::CertifiedEmpty, std::nullopt};
            return CaloricPressureDomain{
                CaloricDomainKnowledge::CertifiedConnected, CaloricPressureInterval{std::nextafter(lo, hi), hi}};
        }});
    ReactingMixtureOptions reacting;
    reacting.mechanism =
        std::make_shared<const ReactionMechanism>(catalog, std::vector<ReactionDefinition>{}, gas->energy_convention());
    reacting.phases = {{SpeciesPhase::Liquid, {}, {}}, {SpeciesPhase::Resolved, {}, {}}};
    reacting.source_identity = "constant extracted half joule";
    reacting.source = [](const auto&, double)
    {
        ReactionSourceInput heat;
        heat.heat.integratedEnergy = -0.5;
        return heat;
    };
    reacting.interphase = std::make_shared<const MixtureInterphaseEventProvider>(MixtureInterphaseEventProvider{
        identity("one mole per interval"), std::make_shared<const InterphaseConfiguration>(std::move(transfer)),
        [](const auto&) { return std::vector<std::vector<double>>{{1.0}}; }});
    auto wall = std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"xmin"}, -0.5 / dt);
    reacting.vessel_thermal =
        std::make_shared<const MixtureVesselThermalOptions>(MixtureVesselThermalOptions{wall, liquid_phase});
    Coupler coupler(flow, std::move(reacting));
    const auto result = coupler.advance(dt);
    EXPECT_GT(global_sum(*mesh, certificates), 0);
    ASSERT_TRUE(result.vessel_thermal);
    EXPECT_NEAR(result.vessel_thermal->fluid_heat_added_j, 0.5, 1.0e-12);
    EXPECT_NEAR(flow->state().thermodynamic_pressure, 2 * T0, 1.0e-9);
    for (const auto& cell : flow->state().cells)
    {
        EXPECT_EQ(cell.phases[liquid_phase].moles, std::vector{1.0});
        EXPECT_EQ(cell.phases[gas_phase].moles, std::vector{1.0});
        EXPECT_NEAR(cell.phases[liquid_phase].temperature, T0, 1.0e-9);
        EXPECT_NEAR(cell.phases[gas_phase].temperature, T0, 1.0e-9);
    }
}

TEST_F(LowMachVesselThermal, PrescribedPlanarALEAndVentedSurfaceUseTrialWettedArea)
{
    // 3a: Prescribed planar ALE expanding zmax from 1.0 -> 1.05, side wall "xmax" wetted area grows 1.0 -> 1.05 m^2
    {
        const double dt = 0.5;
        const double flux_out = -1.0e5; // heating
        auto mesh = make_box_mesh({0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}, {static_cast<std::size_t>(world_ranks()), 1, 1});
        auto setup = LiquidSetup::create(mesh, 300.0, 1000.0, 4000.0, 0.0, 1.0e-6);
        auto part =
            std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"xmax"}, flux_out, "ale-wetted-v1");
        auto ropts = setup.reacting_options(part);
        ropts.planar_motion = std::make_shared<MixturePlanarMotionProvider>(MixturePlanarMotionProvider{
            mesh, {}, "expanding_lid", 1, [](double t, double step) { return 1.0 + 0.1 * (t + step); }});
        Coupler coupler(setup.flow, ropts);
        const double u0 = fluid_internal_energy(*mesh, setup.flow->state());
        const auto diag = coupler.advance(dt);
        const double u1 = fluid_internal_energy(*mesh, setup.flow->state());

        const double expected_area = 1.05; // zmax(0.5) = 1.05 => xmax face area = 1.05
        const double expected_heat_added = -dt * expected_area * flux_out;
        EXPECT_NEAR(diag.vessel_thermal->fluid_heat_added_j, expected_heat_added, 1.0e-8);
        EXPECT_NEAR(part->committed_outward_energy(), -expected_heat_added, 1.0e-8);
        EXPECT_NEAR(u1 - u0, expected_heat_added + diag.flow.pressure_work, 1.0e-6);
    }

    // 3b: Phase 3 vented free surface planar ALE: liquid heats up -> thermally expands -> surface rises -> area grows
    {
        const double dt = 0.5;
        const double rho0 = 1000.0;
        const double beta = 0.002; // keeps rho(T,p) > 0 everywhere on [250, 400] K while expanding clearly
        const double cp = 4000.0;
        const double T0 = 300.0;
        const double p_amb = 100000.0;
        const double flux_out = -4.0e6; // heats liquid cleanly on side wall "xmax"

        auto mesh =
            make_box_mesh({0.0, 1.0}, {0.0, 1.0}, {0.0, 0.5, 1.0}, {static_cast<std::size_t>(world_ranks()), 1, 1});
        auto setup = LiquidSetup::create(mesh, T0, rho0, cp, beta, 1.0e-7, false, false, false,
            ThermodynamicBounds{250.0, 400.0, 10000.0, 2000000.0});
        auto part =
            std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"xmax"}, flux_out, "vented-wetted-v1");
        auto ropts = setup.reacting_options(part);

        MixtureVentedSurfaceOptions vs;
        vs.mesh = mesh;
        vs.top_boundary = "zmax";
        vs.ambient_pressure = p_amb;
        vs.vessel = {.bottom_elevation = 0.0, .top_elevation = 2.0, .cross_section_area = 1.0};
        vs.coupling.minimum_absolute_pressure = 10000.0;
        vs.coupling.maximum_absolute_pressure = 2000000.0;
        vs.escape_eqmom = false;
        ropts.vented_surface = std::make_shared<MixtureVentedSurfaceOptions>(vs);

        Coupler coupler(setup.flow, ropts);
        const double u0 = fluid_internal_energy(*mesh, setup.flow->state());
        const auto diag = coupler.advance(dt);
        const double u1 = fluid_internal_energy(*mesh, setup.flow->state());

        ASSERT_TRUE(diag.vented_surface.has_value());
        ASSERT_TRUE(diag.vessel_thermal.has_value());
        const double h1 = diag.vented_surface->geometry_elevation;
        EXPECT_GT(h1, 1.0); // Heated liquid expanded and lifted free surface!

        const double expected_heat_added = -dt * h1 * flux_out; // Side wall xmax trial area == 1.0 * h1
        EXPECT_NEAR(diag.vessel_thermal->fluid_heat_added_j, expected_heat_added, 1.0e-4);
        EXPECT_NEAR(part->committed_outward_energy(), -expected_heat_added, 1.0e-4);
        EXPECT_NEAR(u1 - u0, expected_heat_added + diag.flow.pressure_work, 1.0e-4);
        EXPECT_NEAR(diag.flow.internal_energy_error, 0.0, 1.0e-6);
    }
}

TEST_F(LowMachVesselThermal, StiffTwoCapacityTransientMatchesBackwardEulerReference)
{
    // Stiff interface: fluid capacity C_f = 4000 J/K, wall capacity C_w = 2000 J/K, h*A = 8e4 W/K, dt = 0.5s
    // alpha = dt * K_eff / C_f = 0.5 * (8e4 * 2000 / (2000 + 4e4)) / 4000 = 0.476...
    // Bump h = 1.0e6, C_w = 20000 => K_eff = 20000/0.5 / (1 + 20000/(0.5*1e6)) ~ 38461 W/K => alpha = 4.81 >> 1!
    const double dt = 0.5;
    const double rho_f = 1000.0, cp_f = 4.0; // C_f = 1000 * 1.0 * 4.0 = 4000 J/K
    const double C_w = 20000.0;              // J/K
    const double h = 1.0e6;                  // W/(m^2 K), area A = 1 m^2 => K = 1e6 W/K
    double T_f_ref = 300.0;
    double T_w_ref = 340.0;

    auto mesh = make_box_mesh({0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}, {static_cast<std::size_t>(world_ranks()), 1, 1});
    auto setup = LiquidSetup::create(mesh, T_f_ref, rho_f, cp_f, 0.0, 0.0);
    auto part = std::make_shared<TwoCapacityParticipant>("xmax", C_w, h, T_w_ref);
    Coupler coupler(setup.flow, setup.reacting_options(part));

    const double E_total_0 = fluid_internal_energy(*mesh, setup.flow->state()) + C_w * T_w_ref;
    const double C_f = rho_f * cp_f;
    const double K_eff = (h * C_w) / (C_w + dt * h);

    for (int step = 0; step < 5; ++step)
    {
        const double T_f_prev = T_f_ref;
        T_f_ref = (C_f * T_f_prev + dt * K_eff * T_w_ref) / (C_f + dt * K_eff);
        T_w_ref = (C_w * T_w_ref + dt * h * T_f_ref) / (C_w + dt * h);

        const auto diag = coupler.advance(dt);
        ASSERT_TRUE(diag.vessel_thermal.has_value());
        if (step == 0)
            EXPECT_GE(diag.vessel_thermal->evaluations, 2); // Stiff interface drove multiple correctors!

        if (!setup.flow->state().cells.empty())
            EXPECT_NEAR(setup.flow->state().cells[0].phases[liquid_phase].temperature, T_f_ref, 1.0e-8);
        EXPECT_NEAR(part->wall_temperature(), T_w_ref, 1.0e-8);

        const double E_total_now = fluid_internal_energy(*mesh, setup.flow->state()) + C_w * part->wall_temperature();
        EXPECT_NEAR(E_total_now, E_total_0, 1.0e-6);
    }
}

TEST_F(LowMachVesselThermal, RealSolidAndCavityParticipantCompositionConservesEnergy)
{
    auto fluid_mesh = make_box_mesh(
        {0.0, 1.0}, {0.0, 1.0}, {0.0, 0.25, 0.5, 0.75, 1.0}, {1, 1, static_cast<std::size_t>(world_ranks())});

    auto setup = LiquidSetup::create(fluid_mesh, 300.0, 1000.0, 4000.0, 0.0, 0.0);
    auto real_part = std::make_shared<RealSolidCavityParticipant>(2000.0, 1000.0, 50.0, 400.0, 20.0, 350.0, "xmax");

    Coupler coupler(setup.flow, setup.reacting_options(real_part));
    const double E_fluid_0 = fluid_internal_energy(*fluid_mesh, setup.flow->state());
    const double E_solid_0 = real_part->solid_internal_energy();
    const double E_cav_0 = real_part->cavity_internal_energy();
    const double E_tot_0 = E_fluid_0 + E_solid_0 + E_cav_0;

    // Also verify multi-preview rollback leaves Solid + Cavity unchanged before commit!
    auto preview_discard = coupler.preview(0.5);
    EXPECT_DOUBLE_EQ(real_part->solid_internal_energy(), E_solid_0);
    EXPECT_DOUBLE_EQ(real_part->cavity_internal_energy(), E_cav_0);
    EXPECT_EQ(real_part->committed_outward_energy(), 0.0);
    (void) preview_discard;

    const auto d1 = coupler.advance(0.5);
    ASSERT_TRUE(d1.vessel_thermal.has_value());
    EXPECT_GT(d1.vessel_thermal->fluid_heat_added_j, 0.0); // Hot 350 K solid heats 300 K fluid!

    const double E_fluid_1 = fluid_internal_energy(*fluid_mesh, setup.flow->state());
    const double E_solid_1 = real_part->solid_internal_energy();
    const double E_cav_1 = real_part->cavity_internal_energy();
    const double dE_fluid = E_fluid_1 - E_fluid_0;
    const double dE_solid = E_solid_1 - E_solid_0;
    const double dE_cav = E_cav_1 - E_cav_0;
    EXPECT_NEAR(dE_fluid, -real_part->committed_outward_energy(), 1.0e-7)
        << "dE_fluid=" << dE_fluid << " dE_solid=" << dE_solid << " dE_cav=" << dE_cav;
    EXPECT_NEAR(dE_fluid + dE_solid + dE_cav, 0.0, 1.0e-5)
        << "dE_fluid=" << dE_fluid << " dE_solid=" << dE_solid << " dE_cav=" << dE_cav
        << " committed_out=" << real_part->committed_outward_energy();
}

TEST_F(LowMachVesselThermal, MultiRankRetainedFirstCommitAndLateFailureRollbackMatchControl)
{
    const int ranks = world_ranks();
    const std::array<std::size_t, 3> part_layout =
        ranks == 4 ? std::array<std::size_t, 3>{1, 2, 2}
                   : (ranks == 2 ? std::array<std::size_t, 3>{1, 1, 2} : std::array<std::size_t, 3>{1, 1, 1});
    // Bottom face "zmin" has 2 faces split across 2 ranks when y has 2 cells, and 0 faces on top z=[1,2] ranks!
    auto make_tank = [&]() { return make_box_mesh({0.0, 1.0}, {0.0, 0.5, 1.0}, {0.0, 1.0, 2.0}, part_layout, true); };

    const double dt1 = 0.5;
    const double dt2 = 0.25;
    const double flux_out = -1.2e4;

    // Uninterrupted control sequence
    auto ctrl_mesh = make_tank();
    auto ctrl_setup = LiquidSetup::create(ctrl_mesh, 300.0, 1000.0, 4000.0, 0.0, 1.0e-9);
    auto ctrl_part = std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"zmin"}, flux_out);
    Coupler ctrl(ctrl_setup.flow, ctrl_setup.reacting_options(ctrl_part));
    const auto ctrl_d1 = ctrl.advance(dt1);
    const auto ctrl_d2 = ctrl.advance(dt2);
    const double ctrl_energy = fluid_internal_energy(*ctrl_mesh, ctrl_setup.flow->state());
    const double ctrl_host = ctrl_part->committed_outward_energy();
    const double ctrl_time = ctrl_setup.flow->state().time;

    // Test run with retained two previews + first commit + late rank-local failures + clean retry
    auto test_mesh = make_tank();
    auto test_setup = LiquidSetup::create(test_mesh, 300.0, 1000.0, 4000.0, 0.0, 1.0e-9);
    const int fail_rank = ranks > 1 ? 1 : 0;
    auto test_part = std::make_shared<PrescribedFluxParticipant>(
        std::vector<std::string>{"zmin"}, flux_out, "prescribed-flux-v1", fail_rank);
    Coupler test_coupler(test_setup.flow, test_setup.reacting_options(test_part));

    // Confirm rank topology covers both zero-wet-face rank and partitioned wet faces (when ranks >= 2)
    {
        auto probe = test_coupler.preview(dt1);
        const std::size_t local_faces = probe.diagnostics().vessel_thermal->local_active_faces;
        const std::size_t global_faces = probe.diagnostics().vessel_thermal->global_active_faces;
        EXPECT_EQ(global_faces, 2U);
        if (ranks >= 2)
            EXPECT_GT(global_sum(*test_mesh, static_cast<int>(local_faces == 0)), 0);
        // Retain two previews with different dt, then commit the FIRST one cleanly!
        auto probe2 = test_coupler.preview(dt1 * 0.5);
        EXPECT_EQ(test_part->committed_outward_energy(), 0.0);
        EXPECT_EQ(test_setup.flow->state().time, 0.0);

        // Inject late failure #1 during preview_trial on Rank 1
        test_part->arm_failure(true, true, false, false);
        EXPECT_THROW((void) test_coupler.preview(dt1), std::runtime_error);
        test_part->arm_failure(false);

        // Inject late failure #2 after projection inside residual() on Rank 1
        test_part->arm_failure(true, false, true, false);
        EXPECT_THROW((void) test_coupler.preview(dt1), std::runtime_error);
        test_part->arm_failure(false);

        // First retained preview `probe` MUST still commit cleanly and match control step 1!
        ASSERT_NO_THROW(test_coupler.commit(probe));
        EXPECT_THROW(test_coupler.commit(probe2), std::invalid_argument);
    }

    EXPECT_DOUBLE_EQ(test_setup.flow->state().time, dt1);
    EXPECT_DOUBLE_EQ(test_part->committed_outward_energy(), ctrl_d1.vessel_thermal->outward_energy_j);

    // Step 2: inject failure inside validate_commit() on rank `fail_rank`, verify rollback, then clean advance!
    {
        auto t2_bad = test_coupler.preview(dt2);
        test_part->arm_failure(true, false, false, true);
        EXPECT_THROW(test_coupler.commit(t2_bad), std::runtime_error);
        test_part->arm_failure(false);
        EXPECT_DOUBLE_EQ(test_setup.flow->state().time, dt1);
        EXPECT_DOUBLE_EQ(test_part->committed_outward_energy(), ctrl_d1.vessel_thermal->outward_energy_j);
    }
    const auto test_d2 = test_coupler.advance(dt2);
    EXPECT_DOUBLE_EQ(test_d2.vessel_thermal->outward_energy_j, ctrl_d2.vessel_thermal->outward_energy_j);
    EXPECT_DOUBLE_EQ(fluid_internal_energy(*test_mesh, test_setup.flow->state()), ctrl_energy);
    EXPECT_DOUBLE_EQ(test_part->committed_outward_energy(), ctrl_host);
    EXPECT_DOUBLE_EQ(test_setup.flow->state().time, ctrl_time);

    // Checkpoint / restore atomic rollback of fluid + participant + diagnostics, plus Phase 6 restart guard
    const auto cp = test_coupler.checkpoint();
    EXPECT_THROW((void) test_coupler.serialize_qbmm_restart(), std::exception);
    EXPECT_THROW(test_coupler.restore_qbmm_restart(std::span<const std::byte>{}), std::exception);
    (void) test_coupler.advance(dt2);
    EXPECT_GT(test_setup.flow->state().time, ctrl_time);
    EXPECT_NE(test_part->committed_outward_energy(), ctrl_host);
    test_coupler.restore(cp);
    EXPECT_DOUBLE_EQ(test_setup.flow->state().time, ctrl_time);
    EXPECT_DOUBLE_EQ(fluid_internal_energy(*test_mesh, test_setup.flow->state()), ctrl_energy);
    EXPECT_DOUBLE_EQ(test_part->committed_outward_energy(), ctrl_host);

    // On 4 ranks also verify an explicit empty-owner mesh ({4, 1, 1} over 3 cells) advances cleanly!
    if (ranks == 4)
    {
        auto empty_mesh = make_box_mesh({0.0, 1.0, 2.0, 3.0}, {0.0, 1.0}, {0.0, 1.0}, {4, 1, 1}, true);
        EXPECT_EQ(global_sum(*empty_mesh, static_cast<int>(empty_mesh->num_owned_cells() == 0)), 1);
        auto es = LiquidSetup::create(empty_mesh, 300.0, 1000.0, 4000.0, 0.0, 0.0);
        auto ep = std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"ymin"}, -5000.0);
        Coupler ec(es.flow, es.reacting_options(ep));
        const auto ed = ec.advance(0.25);
        EXPECT_NEAR(ed.vessel_thermal->fluid_heat_added_j, 0.25 * 3.0 * 5000.0, 1.0e-8);
    }
}

TEST_F(LowMachVesselThermal, MismatchedFixedGridSelectionRejectsBeforeParticipantRestore)
{
    auto mesh = make_box_mesh({0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}, {static_cast<std::size_t>(world_ranks()), 1, 1});
    auto setup = LiquidSetup::create(mesh);
    auto participant = std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"xmin"}, -5000.0);
    Coupler controller(setup.flow, setup.reacting_options(participant));

    const auto initial = controller.checkpoint();
    const auto earlier = controller.preview(0.5);
    const auto later = controller.preview(0.25);
    const int restores_before_commit = participant->restore_calls();
    if (world_ranks() > 1)
        EXPECT_THROW(controller.commit(my_rank() == 0 ? earlier : later), std::invalid_argument);
    EXPECT_EQ(participant->restore_calls(), restores_before_commit);
    EXPECT_EQ(participant->commits(), 0);
    EXPECT_DOUBLE_EQ(setup.flow->state().time, 0.0);

    controller.commit(earlier);
    const auto accepted = controller.checkpoint();
    const int restores_before_checkpoint = participant->restore_calls();
    if (world_ranks() > 1)
        EXPECT_THROW(controller.restore(my_rank() == 0 ? initial : accepted), std::invalid_argument);
    EXPECT_EQ(participant->restore_calls(), restores_before_checkpoint);
    EXPECT_EQ(participant->commits(), 1);
    EXPECT_DOUBLE_EQ(participant->committed_outward_energy(), -2500.0);
    EXPECT_DOUBLE_EQ(setup.flow->state().time, 0.5);

    controller.restore(initial);
    EXPECT_EQ(participant->commits(), 0);
    EXPECT_DOUBLE_EQ(setup.flow->state().time, 0.0);
}

TEST_F(LowMachVesselThermal, CommunicatingParticipantRecoversFromPostMutationRestoreFailures)
{
    auto mesh = make_box_mesh({0.0, 1.0}, {0.0, 1.0}, {0.0, 1.0}, {static_cast<std::size_t>(world_ranks()), 1, 1});
    auto setup = LiquidSetup::create(mesh);
    auto participant = std::make_shared<PrescribedFluxParticipant>(
        std::vector<std::string>{"xmin"}, -5000.0, "communicating-restore", world_ranks() - 1);
    Coupler controller(setup.flow, setup.reacting_options(participant));
    constexpr double dt = 0.25;
    using RestoreFailure = PrescribedFluxParticipant::RestoreFailure;

    // Keep a valid preview across a failed return to the accepted baseline. All ranks must retry restore together.
    const auto retained = controller.preview(dt);
    participant->fail_next_restore(RestoreFailure::InitialBaseline);
    EXPECT_THROW((void) controller.preview(2.0 * dt), std::runtime_error);
    EXPECT_EQ(participant->commits(), 0);
    EXPECT_DOUBLE_EQ(setup.flow->state().time, 0.0);

    // A failed candidate restore must reach rollback before any rank calls the communicating validator.
    const int validations = participant->validate_commit_calls();
    participant->fail_next_restore(RestoreFailure::AnyState);
    EXPECT_THROW(controller.commit(retained), std::runtime_error);
    EXPECT_EQ(participant->validate_commit_calls(), validations);
    EXPECT_EQ(participant->commits(), 0);
    EXPECT_DOUBLE_EQ(setup.flow->state().time, 0.0);

    controller.commit(retained);
    const auto first = controller.checkpoint();
    EXPECT_DOUBLE_EQ(participant->committed_outward_energy(), -1250.0);
    (void) controller.advance(dt);
    const auto second_energy = fluid_internal_energy(*mesh, setup.flow->state());
    const auto second_revision = setup.flow->state().revision;
    participant->fail_next_restore(RestoreFailure::AnyState);
    EXPECT_THROW(controller.restore(first), std::runtime_error);
    EXPECT_EQ(participant->commits(), 2);
    EXPECT_DOUBLE_EQ(participant->committed_outward_energy(), -2500.0);
    EXPECT_DOUBLE_EQ(setup.flow->state().time, 2.0 * dt);
    EXPECT_EQ(setup.flow->state().revision, second_revision);
    EXPECT_DOUBLE_EQ(fluid_internal_energy(*mesh, setup.flow->state()), second_energy);

    controller.restore(first);
    EXPECT_EQ(participant->commits(), 1);
    EXPECT_DOUBLE_EQ(participant->committed_outward_energy(), -1250.0);
    EXPECT_DOUBLE_EQ(setup.flow->state().time, dt);
    (void) controller.advance(dt);
    EXPECT_DOUBLE_EQ(fluid_internal_energy(*mesh, setup.flow->state()), second_energy);
    EXPECT_DOUBLE_EQ(participant->committed_outward_energy(), -2500.0);
}

TEST_F(LowMachVesselThermal, NegativeControlsRejectCollectively)
{
    const auto mesh =
        make_box_mesh({0.0, 1.0, 2.0}, {0.0, 1.0}, {0.0, 1.0}, {static_cast<std::size_t>(world_ranks()), 1, 1}, true);

    // 1. Incompatible thermal mode (SeparatePhaseTemperatures)
    {
        auto sep = LiquidSetup::create(mesh, 300.0, 1000.0, 4000.0, 0.0, 0.0, true);
        auto part = std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"xmax"}, -100.0);
        EXPECT_THROW((void) Coupler(sep.flow, sep.reacting_options(part, liquid_phase)), std::exception);
    }

    // 2. Invalid recipient phase (BulkGas instead of BulkLiquid)
    {
        auto eq = LiquidSetup::create(mesh, 300.0, 1000.0, 4000.0, 0.0, 0.0, false);
        auto part = std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"xmax"}, -100.0);
        EXPECT_THROW((void) Coupler(eq.flow, eq.reacting_options(part, gas_phase)), std::exception);
    }

    // 3. Rank-divergent participant signature / engagement on MPI
    if (world_ranks() >= 2)
    {
        auto eq = LiquidSetup::create(mesh, 300.0, 1000.0, 4000.0, 0.0, 0.0, false);
        const std::string div_sig = my_rank() == 1 ? "sig-rank-1" : "sig-rank-0";
        auto div_part = std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"xmax"}, -100.0, div_sig);
        EXPECT_THROW((void) Coupler(eq.flow, eq.reacting_options(div_part)), std::exception);

        auto asym_part = my_rank() == 0
                             ? std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"xmax"}, -100.0)
                             : nullptr;
        EXPECT_THROW((void) Coupler(eq.flow, eq.reacting_options(asym_part)), std::exception);
    }

    // 4. Nonfinite flux rejected collectively (on a rank that owns at least one active xmax face)
    {
        auto eq = LiquidSetup::create(mesh, 300.0, 1000.0, 4000.0, 0.0, 0.0, false);
        const int bad_rank = world_ranks() >= 2 ? 1 : 0;
        auto nan_part = std::make_shared<PrescribedFluxParticipant>(
            std::vector<std::string>{"xmax"}, -100.0, "nan-sig", bad_rank, false, false, true);
        Coupler c(eq.flow, eq.reacting_options(nan_part));
        EXPECT_THROW((void) c.preview(0.25), std::exception);
    }

    // 5a. Globally dry recipient phase rejected collectively
    {
        auto dry = LiquidSetup::create(mesh, 300.0, 1000.0, 4000.0, 0.0, 0.0, false, true, false);
        auto part = std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"xmax"}, 0.0);
        Coupler c(dry.flow, dry.reacting_options(part));
        EXPECT_THROW((void) c.preview(0.25), std::exception);
    }

    // 5b. Partially dry cell at active wetted face with nonzero flux rejected collectively
    {
        auto pdry = LiquidSetup::create(mesh, 300.0, 1000.0, 4000.0, 0.0, 0.0, false, false, true);
        auto part = std::make_shared<PrescribedFluxParticipant>(std::vector<std::string>{"xmax"}, -500.0);
        Coupler c(pdry.flow, pdry.reacting_options(part));
        EXPECT_THROW((void) c.preview(0.25), std::exception);
    }
}
} // namespace
} // namespace SimpleFluid::Reacting
