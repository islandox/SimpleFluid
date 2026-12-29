/** @file LowMachPressureEquation.cc
 * @brief Owner-oriented variable-density pressure closure and physical continuity checks.
 */
#include "equations/LowMachPressureEquation.hh"
#include "FVM/ALEControlVolumeState.hh"
#include "FVM/CellOperators.hh"
#include "equations/CollectiveValidation.hh"
#include "equations/EquationValidation.hh"
#include "equations/details/LowMachPressureFace.hh"
#include "utils/CompensatedSum.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
struct LowMachPressureEquation::Implementation
{
    SP<const Mesh> mesh;
    std::uint64_t epoch;
    FVM::CellGradientCache<Pack, Mesh> gradient_cache;

    explicit Implementation(SP<const Mesh> grid)
        : mesh(EquationValidation::require_non_null_mesh(std::move(grid), "LowMachPressureEquation")),
          epoch(mesh_geometry_epoch(*mesh)), gradient_cache(mesh)
    {
    }
};

LowMachPressureEquation::LowMachPressureEquation(SP<const Mesh> mesh)
    : d(std::make_unique<Implementation>(std::move(mesh)))
{
}

LowMachPressureEquation::~LowMachPressureEquation() = default;

const LowMachPressureEquation::Mesh& LowMachPressureEquation::mesh() const noexcept
{
    return *d->mesh;
}

const FVM::CellGradientCache<LowMachPressureEquation::Pack, LowMachPressureEquation::Mesh>&
LowMachPressureEquation::gradient_cache() const noexcept
{
    return d->gradient_cache;
}

double LowMachPressureEquation::Closure::FaceLaw::material_flux(double phi, bool anchored) const
{
    const auto fused = [](double a, double b, double c)
    {
#if defined(__GNUC__) && defined(__FMA__)
        // GCC can lower std::fma to a library call at -O0, even with -mfma.
        return __builtin_fma(a, b, c);
#else
        return std::fma(a, b, c);
#endif
    };
    if (!anchored)
        return fused(fraction, phi, rate);
    if (fraction == 0 || phi == reference)
        return rate;
    double datum = rate, carrier_reference = reference;
    double change = phi - carrier_reference;
    double scale = 1.;
    if (!std::isfinite(change))
    {
        // The carrier difference can overflow even when the material rate is finite.
        phi *= .5;
        carrier_reference *= .5;
        datum *= .5;
        change = phi - carrier_reference;
        scale = 2.;
    }
    const double flux = fused(fraction, change, datum);
    if (std::abs(flux) >= .5 * std::abs(datum))
        return scale * flux;
    // Keep the carrier subtraction's rounding error when the anchor cancels its leading term.
    SimpleFluid::detail::CompensatedSum<double> displacement;
    displacement += phi;
    displacement += -carrier_reference;
    return scale * fused(fraction, displacement.components()[1], flux);
}

LowMachPressureEquation::Closure LowMachPressureEquation::close(
    const Input& input, const Mode& mode, double tolerance) const
{
    const auto& mesh = *d->mesh;
    collective_detail::require_uniform_value(mesh, input.time_step, "Low-Mach projection time step");
    collective_detail::require_uniform_value(mesh, tolerance, "Low-Mach continuity tolerance");
    collective_detail::require_uniform_value(mesh, 2 * int(mode.index()) + int(input.vented_cap.has_value()),
        "Low-Mach pressure projection mode and vented cap");
    collective_detail::require_uniform_value(mesh, int(input.cell_gradient), "Low-Mach cell pressure-gradient policy");
    return close_impl(input, mode, tolerance, nullptr);
}

LowMachPressureEquation::Closure LowMachPressureEquation::close_impl(
    const Input& input, const Mode& mode, double tolerance, FaceField* material_predictor) const
{
    using LO = Pack::local_ordinal_type;
    using GO = Pack::global_ordinal_type;
    const auto& mesh = *d->mesh;
    const auto map = mesh.owned_cell_map();
    const auto& vented = input.vented_cap;
    const auto& rho = input.density;
    const auto& predictor = input.predictor_carrier_flux;
    const double dt = input.time_step;
    const auto target = input.integrated_volume_target;
    std::span<const double> susceptibility;
    const FaceField* fraction = nullptr;
    const FaceField* slip_or_anchor = nullptr;
    const FaceField* reference = nullptr;
    const FVM::ALEControlVolumeState* ale = nullptr;
    const auto bind = [&](const auto& physical)
    {
        if constexpr (requires { physical.volume_susceptibility; })
            susceptibility = physical.volume_susceptibility;
        if constexpr (requires { physical.carrier_fraction; })
            fraction = &physical.carrier_fraction;
        if constexpr (requires { physical.slip_flux; })
            slip_or_anchor = &physical.slip_flux;
        if constexpr (requires { physical.reference_carrier_flux; })
        {
            slip_or_anchor = &physical.anchored_material_rate;
            reference = &physical.reference_carrier_flux;
        }
    };
    std::visit(
        [&](const auto& physical)
        {
            if constexpr (requires { physical.ale; })
            {
                ale = &physical.ale;
                bind(physical.material);
            }
            else
                bind(physical);
        },
        mode);

    if (ale)
        ale->validate(mesh, dt); // Collective geometry seam, never inside a local callback fence.

    Closure closed{};
    closed.equation = this;
    closed.material = fraction != nullptr;
    closed.anchored = reference != nullptr;
    closed.vented = vented.has_value();
    closed.cell_gradient = input.cell_gradient;
    int local_zero_weight = 0, local_corrected = 0;
    double local_susceptibility = 0;
    GO local_cap_gauge = std::numeric_limits<GO>::max();
    SimpleFluid::detail::CompensatedSum<double> local_cap_area, local_volume;
    collective_detail::collective_local_validation(mesh, "Low-Mach pressure inputs and face laws",
        [&]
        {
            const auto cell_gradient = input.cell_gradient;
            if ((cell_gradient != CellPressureGradient::HomogeneousNeumann &&
                    cell_gradient != CellPressureGradient::Interior) ||
                (cell_gradient == CellPressureGradient::Interior && !closed.material))
                throw std::invalid_argument("Interior pressure reconstruction requires material projection.");
            const auto nc = mesh.num_owned_cells();
            if (d->epoch != mesh_geometry_epoch(mesh) || !std::isfinite(dt) || dt <= 0 || !std::isfinite(tolerance) ||
                tolerance <= 0 || target.size() != nc ||
                (!std::holds_alternative<Closed>(mode) && susceptibility.size() != nc))
                throw std::invalid_argument("Invalid low-Mach projection timestep/target/tolerance.");
            EquationValidation::require_mesh_match(mesh, rho, "LowMachPressureEquation");
            EquationValidation::require_mesh_match(mesh, predictor, "LowMachPressureEquation");
            if (closed.material)
            {
                EquationValidation::require_mesh_match(mesh, *fraction, "LowMachPressureEquation");
                EquationValidation::require_mesh_match(mesh, *slip_or_anchor, "LowMachPressureEquation");
                if (closed.anchored)
                    EquationValidation::require_mesh_match(mesh, *reference, "LowMachPressureEquation");
            }
            if (vented)
            {
                if (!std::holds_alternative<AnchoredMaterialALE>(mode) ||
                    vented->cap_faces.size() != mesh.num_owned_faces())
                    throw std::invalid_argument(
                        "Vented projection requires a relative ALE anchor and owned-face cap mask.");
                closed.cap_weights.resize(nc);
                const auto volumes = ale->new_cell_volumes().first(nc);
                closed.volume_weights.assign(volumes.begin(), volumes.end());
                for (const double volume : volumes)
                    local_volume += volume;
            }

            closed.target.assign(target.begin(), target.end());
            closed.eos_diagonal.resize(nc);
            closed.continuity_rhs.resize(nc);
            closed.velocity_mobility.resize(nc);
            closed.faces.resize(mesh.num_faces());
            const auto densities = rho.local_read_view();
            const auto predictors = predictor.local_read_view();
            using FaceView = decltype(predictor.local_read_view());
            const auto fractions = fraction ? fraction->local_read_view() : FaceView{};
            const auto rates = slip_or_anchor ? slip_or_anchor->local_read_view() : FaceView{};
            const auto references = reference ? reference->local_read_view() : FaceView{};
            for (size_t c = 0; c < mesh.num_local_cells(); ++c)
            {
                const double density = densities(c, 0);
                if (!std::isfinite(density) || density <= 0)
                    throw std::invalid_argument("Projection requires synchronized positive actual mixture density.");
                if (c < nc)
                    closed.velocity_mobility[c] = dt / density;
            }
            for (size_t c = 0; c < susceptibility.size(); ++c)
            {
                const double value = susceptibility[c];
                const double coefficient = value / dt;
                if (!std::isfinite(value) || value < 0 || !std::isfinite(coefficient) ||
                    (value > 0 && coefficient == 0))
                    throw std::invalid_argument(
                        "EOS volume susceptibility must be finite, nonnegative and representable.");
                closed.eos_diagonal[c] = coefficient;
                local_susceptibility += value;
            }
            if (!std::isfinite(local_susceptibility))
                throw std::invalid_argument("EOS susceptibility sum overflow.");
            for (double value : target)
                if (!std::isfinite(value))
                    throw std::invalid_argument("Nonfinite continuity target.");

            const auto owned = [&](LO cell) { return cell >= 0 && static_cast<size_t>(cell) < nc; };
            for (size_t f = 0; f < mesh.num_faces(); ++f)
            {
                const auto face = static_cast<LO>(f);
                auto& law = closed.faces[f];
                const bool wall = mesh.is_geometry_exterior_face(face);
                const double wall_flux = wall && ale ? ale->face_mesh_fluxes()[f] : 0.;
                const bool face_owned = f < mesh.num_owned_faces();
                const bool cap = vented && face_owned && vented->cap_faces[f] != 0;
                if (cap)
                {
                    if (!wall || vented->cap_faces[f] != 1 || !owned(mesh.owner_cell(face)))
                        throw std::invalid_argument("Vented cap mask must mark owned exterior faces.");
                    const LO owner = mesh.owner_cell(face);
                    const double area = mesh.face_area(face);
                    if (!std::isfinite(area) || area <= 0)
                        throw std::invalid_argument("Vented cap face area must be positive and finite.");
                    local_cap_area += area;
                    closed.cap_weights[owner] += area;
                    local_cap_gauge = std::min(local_cap_gauge, map->getGlobalElement(owner));
                }
                if (closed.material)
                {
                    law.fraction = fractions(face, 0);
                    law.rate = rates(face, 0);
                    if (closed.anchored)
                        law.reference = references(face, 0);
                    if (!std::isfinite(law.fraction) || law.fraction < 0 || !std::isfinite(law.rate) ||
                        !std::isfinite(law.reference) || (!closed.anchored && law.fraction == 0 && law.rate != 0))
                        throw std::invalid_argument("Material face fraction or flux data is invalid.");
                    if (cap && (law.rate < 0 || law.reference != wall_flux))
                        throw std::invalid_argument(
                            "Vented cap requires a nonnegative escape rate and sweep-matched reference carrier flux.");
                    if (wall && !cap && (!vented || face_owned) &&
                        (law.rate != 0 || (closed.anchored && law.reference != wall_flux)))
                        throw std::invalid_argument(
                            "Closed material projection requires zero boundary slip/anchor and wall-matched "
                            "absolute reference flux.");
                }

                if (face_owned)
                {
                    law.predictor = predictors(face, 0);
                    if (!std::isfinite(law.predictor))
                        throw std::invalid_argument("Nonfinite predictor volume flux.");
                    if (wall && law.predictor != wall_flux)
                        throw std::invalid_argument(
                            "Projection boundary absolute carrier flux must equal its prescribed wall swept rate.");
                    if (vented && wall && !cap && wall_flux != 0.)
                        throw std::invalid_argument("Vented projection requires stationary side and bottom walls.");
                }
                if (wall)
                    continue;
                const LO owner = mesh.owner_cell(face), neighbor = mesh.neighbor_cell(face);
                // Halo fringe faces need not carry a second local cell. Only incidences contributing
                // to an owned row belong in this pressure operator.
                if (!owned(owner) && !owned(neighbor))
                    continue;
                if (owner < 0 || neighbor < 0)
                    throw std::invalid_argument("Owned projection incidence lacks its adjacent halo cell.");
                const double mean_density = 0.5 * densities(owner, 0) + 0.5 * densities(neighbor, 0);
                const auto response = low_mach_pressure_detail::pressure_response(mesh, face, owner, dt / mean_density);
                law.carrier_mobility = response.normal;
                law.gradient_mobility = response.tangent;
                if (!std::isfinite(law.gradient_mobility.norm()))
                    throw std::invalid_argument("Nonfinite tangential pressure mobility.");
                local_corrected |= law.gradient_mobility != Mesh::Vec3{};
                if (!std::isfinite(law.carrier_mobility) || law.carrier_mobility <= 0)
                    throw std::invalid_argument("Projection mobility is not finitely representable and positive.");
                if (law.fraction == 0)
                    local_zero_weight = 1;
                const double mobility = law.material_mobility();
                if (!std::isfinite(mobility) || (law.fraction > 0 && mobility <= 0))
                    throw std::invalid_argument("Material pressure mobility is not finitely representable.");
                law.owner = owner;
                law.neighbor = neighbor;
            }
        });

    const auto& comm = *map->getComm();
    double global_susceptibility = 0;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &local_susceptibility, &global_susceptibility);
    if (!std::isfinite(global_susceptibility))
        throw std::invalid_argument("Global EOS susceptibility sum overflow.");
    closed.reactive = global_susceptibility > 0;
    closed.gauge = map->getMinAllGlobalIndex();
    if (vented)
    {
        const double local[] = {local_cap_area.value(), local_volume.value()};
        double totals[2]{};
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 2, local, totals);
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &local_cap_gauge, &closed.gauge);
        if (!std::isfinite(totals[0]) || totals[0] <= 0 || !std::isfinite(totals[1]) || totals[1] <= 0)
            throw std::invalid_argument(
                "Vented projection requires finite positive global cap area and domain volume.");
        for (auto& area : closed.cap_weights)
            area /= totals[0];
        for (auto& volume : closed.volume_weights)
            volume /= totals[1];
    }
    const int local_flags[] = {local_zero_weight, local_corrected};
    int flags[2]{};
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, 2, local_flags, flags);
    closed.corrected = flags[1] != 0;
    if (flags[0])
    {
        const int local_anchored = std::ranges::all_of(susceptibility, [](double value) { return value > 0; });
        int globally_anchored = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, 1, &local_anchored, &globally_anchored);
        if (!globally_anchored)
            throw std::invalid_argument("Zero material mobility with a zero-susceptibility cell needs unsupported "
                                        "pressure-component constraints.");
    }

    std::optional<FaceField> temporary;
    if (closed.material)
    {
        if (!material_predictor)
            material_predictor = &temporary.emplace(d->mesh, "predicted_phase_material_flux", false);
        collective_detail::collective_local_validation(mesh, "Predicted material flux packets",
            [&]
            {
                auto values = material_predictor->owned_write_view();
                for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
                {
                    const auto& law = closed.faces[f];
                    const double flux = law.material_flux(law.predictor, closed.anchored);
                    if (!std::isfinite(flux))
                        throw std::invalid_argument("Predicted material flux overflow.");
                    values(material_predictor->owned_row(static_cast<LO>(f)), 0) = flux;
                }
            });
        material_predictor->sync_ghosts();
    }
    const auto& continuity_predictor = closed.material ? *material_predictor : predictor;
    double local_compatibility = 0, local_scale = 0;
    collective_detail::collective_local_validation(mesh, "Low-Mach pressure compatibility operands",
        [&]
        {
            const auto values = continuity_predictor.local_read_view();
            for (size_t c = 0; c < target.size(); ++c)
            {
                const double balance = FVM::cell_flux_balance(mesh, continuity_predictor, values, static_cast<LO>(c));
                const double residual = target[c] - balance;
                if (!std::isfinite(residual))
                    throw std::invalid_argument("Pressure row is not finitely representable and positive.");
                closed.continuity_rhs[c] = residual;
                local_compatibility += residual;
                local_scale += std::abs(target[c]) + std::abs(balance);
            }
            if (!std::isfinite(local_compatibility) || !std::isfinite(local_scale))
                throw std::invalid_argument("Pressure compatibility operands overflow.");
        });

    auto& residuals = closed.residuals;
    Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &local_compatibility, &residuals.global_compatibility_residual);
    Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &local_scale, &residuals.continuity_scale);
    if (!std::isfinite(residuals.continuity_scale) || !std::isfinite(residuals.global_compatibility_residual))
        throw std::invalid_argument("Global pressure compatibility operands overflow.");
    closed.continuity_limit = tolerance * std::max(1.0, residuals.continuity_scale);
    if (!std::isfinite(closed.continuity_limit))
        throw std::invalid_argument("Low-Mach physical continuity limit is not finitely representable.");
    if (!vented && std::abs(residuals.global_compatibility_residual) > closed.continuity_limit)
    {
        std::ostringstream message;
        message.precision(17);
        message << "Closed low-Mach source target fails global pressure compatibility: residual="
                << residuals.global_compatibility_residual << " m3/s, original limit=" << closed.continuity_limit
                << " m3/s, dt=" << dt << " s. EOS-minus-advected-volume cancellation must resolve this physical gate.";
        throw std::runtime_error(message.str());
    }
    return closed;
}

LowMachPressureEquation::Candidate LowMachPressureEquation::recover_candidate(
    const Closure& closed, const ScalarField& correction, const State& state, const RecoveryScratch& scratch) const
{
    return recover_impl(closed, correction, state, scratch, nullptr);
}

LowMachPressureEquation::Candidate LowMachPressureEquation::recover_impl(const Closure& closed,
    const ScalarField& correction, const State& state, const RecoveryScratch& scratch,
    FaceField* material_candidate) const
{
    using LO = Pack::local_ordinal_type;
    const auto& mesh = *d->mesh;
    auto& candidate_flux = scratch.carrier_flux;
    auto& gradient = scratch.gradient;
    collective_detail::collective_local_validation(mesh, "Low-Mach projected face flux",
        [&]
        {
            if (closed.equation != this || d->epoch != mesh_geometry_epoch(mesh))
                throw std::invalid_argument("Stale or incompatible low-Mach pressure closure.");
            EquationValidation::require_mesh_match(mesh, correction, "LowMachPressureEquation");
            EquationValidation::require_mesh_match(mesh, state.mechanical_pressure, "LowMachPressureEquation");
            EquationValidation::require_mesh_match(mesh, state.velocity, "LowMachPressureEquation");
            EquationValidation::require_mesh_match(mesh, candidate_flux, "LowMachPressureEquation");
            EquationValidation::require_mesh_match(mesh, gradient, "LowMachPressureEquation");
            if (&candidate_flux == &state.corrected_carrier_flux || &gradient == &state.velocity)
                throw std::invalid_argument("Low-Mach pressure recovery requires separate candidate scratch fields.");
        });
    if (closed.cell_gradient == CellPressureGradient::Interior)
        FVM::cell_gradient(correction, gradient, d->gradient_cache);
    else
        FVM::cell_gradient(
            correction, BoundaryConditionMap{}, gradient, d->gradient_cache, FVM::CellGradientScheme::LeastSquares);
    // A two-point face correction never reads a neighbor gradient.
    // Standalone recovery still returns synchronized caller scratch.
    const bool standalone = !material_candidate;
    if (standalone || closed.corrected)
        gradient.sync_ghosts();
    collective_detail::collective_local_validation(mesh, "Low-Mach corrected face flux",
        [&]
        {
            const auto increments = correction.local_read_view();
            const auto gradients = closed.corrected ? gradient.local_read_view() : gradient.owned_read_view();
            const auto read_gradient = [&](LO cell)
            { return Mesh::Vec3{gradients(cell, 0), gradients(cell, 1), gradients(cell, 2)}; };
            auto values = candidate_flux.owned_write_view();
            for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
            {
                const auto& law = closed.faces[f];
                double flux = law.predictor;
                if (law.carrier_mobility > 0)
                {
                    flux += law.carrier_mobility * (increments(law.owner, 0) - increments(law.neighbor, 0));
                    if (closed.corrected)
                        flux -=
                            law.gradient_mobility.dot((read_gradient(law.owner) + read_gradient(law.neighbor)) * .5);
                }
                if (!std::isfinite(flux))
                    throw std::invalid_argument("Projected physical face flux is nonfinite.");
                values(candidate_flux.owned_row(static_cast<LO>(f)), 0) = flux;
            }
        });
    candidate_flux.sync_ghosts();
    std::optional<FaceField> temporary;
    if (closed.material)
    {
        if (!material_candidate)
            material_candidate = &temporary.emplace(d->mesh, "corrected_phase_material_flux", false);
        collective_detail::collective_local_validation(mesh, "Corrected material flux packets",
            [&]
            {
                const auto carrier = candidate_flux.local_read_view();
                auto values = material_candidate->owned_write_view();
                for (size_t f = 0; f < mesh.num_owned_faces(); ++f)
                {
                    const auto face = static_cast<LO>(f);
                    const double flux = closed.faces[f].material_flux(carrier(face, 0), closed.anchored);
                    if (!std::isfinite(flux))
                        throw std::invalid_argument("Corrected material flux overflow.");
                    values(material_candidate->owned_row(face), 0) = flux;
                }
            });
        material_candidate->sync_ghosts();
    }

    const auto& continuity_candidate = closed.material ? *material_candidate : candidate_flux;
    const auto map = mesh.owned_cell_map();
    const auto& comm = *map->getComm();
    Candidate result;
    result.residuals = closed.residuals;
    auto& residuals = result.residuals;
    double local_maximum = 0, local_compatible_maximum = 0, local_linearized_maximum = 0;
    double local_correction_scale = 0;
    SimpleFluid::detail::CompensatedSum<double> local_cap_correction;
    collective_detail::collective_local_validation(mesh, "Low-Mach pressure residuals",
        [&]
        {
            const auto increments = correction.local_read_view();
            const auto values = continuity_candidate.local_read_view();
            for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
            {
                const auto cell = static_cast<LO>(c);
                const double increment = increments(cell, 0);
                const double physical =
                    FVM::cell_flux_balance(mesh, continuity_candidate, values, cell) - closed.target[c];
                const double compatible =
                    closed.vented ? std::fma(residuals.vented_volume_rate_defect, closed.volume_weights[c], physical)
                                  : physical;
                const double linearized = compatible + (closed.reactive ? closed.eos_diagonal[c] * increment : 0);
                if (!std::isfinite(physical) || !std::isfinite(compatible) || !std::isfinite(linearized))
                    throw std::invalid_argument("Projected continuity residual is nonfinite.");
                local_maximum = std::max(local_maximum, std::abs(physical));
                local_compatible_maximum = std::max(local_compatible_maximum, std::abs(compatible));
                local_linearized_maximum = std::max(local_linearized_maximum, std::abs(linearized));
                if (closed.vented)
                {
                    if (!std::isfinite(increment))
                        throw std::invalid_argument("Vented pressure correction is nonfinite.");
                    local_cap_correction += closed.cap_weights[c] * increment;
                    local_correction_scale = std::max(local_correction_scale, std::abs(increment));
                }
            }
        });
    const std::array local{local_maximum, local_compatible_maximum, local_linearized_maximum, local_correction_scale};
    std::array<double, 4> maxima{};
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, static_cast<int>(local.size()), local.data(), maxima.data());
    residuals.maximum_continuity_residual = maxima[0];
    residuals.maximum_compatible_continuity_residual = maxima[1];
    residuals.maximum_linearized_continuity_residual = maxima[2];
    if (closed.vented)
    {
        const double cap_correction = local_cap_correction.value();
        double global_cap_correction = 0;
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &cap_correction, &global_cap_correction);
        const double global_correction_scale = maxima[3];
        if (!std::isfinite(global_cap_correction) ||
            std::abs(global_cap_correction) >
                256 * std::numeric_limits<double>::epsilon() * std::max(1., global_correction_scale))
            throw std::runtime_error("Vented pressure correction fails the top pressure datum gate.");
    }
    if (residuals.maximum_linearized_continuity_residual > closed.continuity_limit)
        throw std::runtime_error("Low-Mach pressure correction fails its linearized continuity residual gate.");
    if (!closed.reactive && residuals.maximum_compatible_continuity_residual > closed.continuity_limit)
        throw std::runtime_error("Low-Mach pressure correction fails physical continuity residual gate.");

    collective_detail::collective_local_validation(mesh, "Low-Mach projected cell state",
        [&]
        {
            const auto increments = correction.local_read_view();
            const auto pressures = state.mechanical_pressure.local_read_view();
            const auto velocities = state.velocity.local_read_view();
            const auto gradients = gradient.owned_read_view();
            result.mechanical_pressure.resize(mesh.num_owned_cells());
            result.velocity.resize(mesh.num_owned_cells());
            for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
            {
                result.mechanical_pressure[c] = pressures(c, 0) + increments(c, 0);
                const Mesh::Vec3 velocity{velocities(c, 0), velocities(c, 1), velocities(c, 2)};
                const Mesh::Vec3 grad{gradients(c, 0), gradients(c, 1), gradients(c, 2)};
                result.velocity[c] = velocity - grad * closed.velocity_mobility[c];
                if (!std::isfinite(result.mechanical_pressure[c]))
                    throw std::invalid_argument("Projected pressure is nonfinite.");
                for (size_t axis = 0; axis < 3; ++axis)
                    if (!std::isfinite(result.velocity[c].component(axis)))
                        throw std::invalid_argument("Projected velocity is nonfinite.");
            }
        });
    if (closed.reactive && !closed.vented)
    {
        double local_gauge = 0;
        for (size_t c = 0; c < mesh.num_owned_cells(); ++c)
            if (map->getGlobalElement(static_cast<LO>(c)) == closed.gauge)
                local_gauge = result.mechanical_pressure[c];
        Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, 1, &local_gauge, &residuals.thermodynamic_pressure_increment);
        collective_detail::collective_local_validation(mesh, "Low-Mach mechanical gauge separation",
            [&]
            {
                if (!std::isfinite(residuals.thermodynamic_pressure_increment))
                    throw std::invalid_argument("Nonfinite uniform pressure gauge increment.");
                for (auto& value : result.mechanical_pressure)
                {
                    value -= residuals.thermodynamic_pressure_increment;
                    if (!std::isfinite(value))
                        throw std::invalid_argument("Mechanical gauge separation overflow.");
                }
            });
    }
    return result;
}
} // namespace SimpleFluid::Reacting
