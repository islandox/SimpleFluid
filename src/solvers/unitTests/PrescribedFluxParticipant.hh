/** @file PrescribedFluxParticipant.hh
 * @brief Transactional wall heat fixture for coupled low-Mach tests.
 */
#pragma once

#include "solvers/ThermalStepParticipant.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace SimpleFluid::Testing
{
struct PrescribedFluxParticipant final : public ThermalStepParticipant<DefaultTpetraTypes>
{
    using LO = DefaultTpetraTypes::local_ordinal_type;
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
            if (Tpetra::getDefaultComm()->getRank() == d_inject_throw_rank)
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
} // namespace SimpleFluid::Testing
