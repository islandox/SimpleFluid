/** @file LowMachHeightPredictor.cc
 * @brief Transfer converged kinematics to the current vented ALE trial.
 */
#include "solvers/details/LowMachVentedSurface.hh"

#include "FVM/ALEControlVolumeState.hh"
#include "equations/CollectiveValidation.hh"
#include "solvers/details/LowMachMixtureSolverInternal.hh"
#include <Teuchos_CommHelpers.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <utility>

namespace SimpleFluid::Reacting::vented_detail
{
namespace
{
using collective_detail::collective_local_validation;
using Point = HeightHistory::Point;
using Sum = detail::CompensatedSum<double>;

bool all_ready(const Mesh& mesh, bool local)
{
    const int ready = local;
    int global = 0;
    Teuchos::reduceAll(*mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_MIN, 1, &ready, &global);
    return global != 0;
}

Point interpolate(const Point& a, const Point& b, double weight)
{
    Point result;
    for (size_t i = 0; i < 3; ++i)
        result.velocity.component(i) = std::lerp(a.velocity.component(i), b.velocity.component(i), weight);
    result.mechanical_pressure = std::lerp(a.mechanical_pressure, b.mechanical_pressure, weight);
    return result;
}

} // namespace

void CoupledStep::update_screening(
    const Mesh& mesh, const Flow::State& accepted, std::span<const double> susceptibility, double dt)
{
    std::array<double, 4> local{}, global{};
    collective_local_validation(mesh, "Coupled height pressure scales",
        [&]
        {
            Sum mass, compliance;
            for (size_t c = 0; c < accepted.cells.size(); ++c)
            {
                for (const auto& phase : accepted.cells[c].phases)
                    mass += low_mach_detail::phase_mass(phase);
                compliance += active_compliance.empty() ? susceptibility[c] : active_compliance[c];
            }
            const bool forming = std::ranges::any_of(response, &GasResponse::forming);
            local = {mass.value(), compliance.value(), double(support_changed), double(forming)};
        });
    Teuchos::reduceAll(
        *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, int(local.size()), local.data(), global.data());
    const double x = std::sqrt(global[0] * global[1]) / (area * dt);
    if (!std::isfinite(x))
        throw std::domain_error("Unrepresentable coupled column pressure response.");
    // k squared is proportional to compliance. Only compare height
    // responses on unchanged support and within a factor of two in compliance.
    const double prior = screening.value_or(0.);
    stable_response = global[2] == 0. && global[3] > 0. && prior > 0. && x > 0. &&
                      std::min(prior, x) >= std::max(prior, x) / std::numbers::sqrt2;
    support_changed = global[2] != 0.;
    screening = x;
}

bool HeightHistory::prepare(const Mesh& mesh, const Flow::Options& options, const Flow::State& accepted,
    const Boundary& boundary, const FVM::ALEControlVolumeState& ale, double dt, Flow::Vector acceleration)
{
    auto& seed = *latest;
    Sample current;
    bool valid = false;
    collective_local_validation(mesh, "Vented height initial guess",
        [&]
        {
            if (full_height)
            {
                current.elevation = previous;
                current.cells.reserve(seed.cells.size());
                for (const auto& cell : seed.cells)
                    current.cells.push_back({cell.velocity, cell.mechanical_pressure});
                current.faces = seed.faces; // Keep original areas and sweeps before mapping to the target.
            }
            valid = seed.prepare(mesh, options, accepted, ale.face_mesh_fluxes());
        });
    if (!all_ready(mesh, valid))
    {
        earlier.reset();
        return false;
    }
    if (!full_height)
        return true;

    // The motion controller has agreed every target and the affine interval on all ranks.
    // Interpolate only between actual samples. Otherwise predict the incremental normal
    // acceleration of a uniformly stretching column from the change of cap speed.
    const double k = boundary.coupled ? boundary.coupled->screening.value_or(0.) : 0.;
    const auto profile = [k](double x)
    {
        if (k < std::sqrt(std::numeric_limits<double>::epsilon()))
            return .5 * x * x;
        // (cosh(k*x)-1)/(k*sinh(k)), stable for small or large k.
        const double tail = std::expm1(-k * x);
        return std::exp(k * (x - 1.)) * tail * tail / (-k * std::expm1(-2. * k));
    };
    const bool between =
        k == 0. && earlier &&
        ((earlier->elevation < target && target < previous) || (previous < target && target < earlier->elevation));
    const double weight = between ? (target - earlier->elevation) / (previous - earlier->elevation) : 0.;
    const double depth = target - bottom;
    const double speed = (target - previous) / dt;
    const auto fraction = [&](LO c) { return (mesh.cell_centroid(c).component(axis) - bottom) / depth; };

    std::vector<Point> guess;
    std::vector<double> flux;
    std::array<double, 4> local{}, global{};
    collective_local_validation(mesh, "Vented height pressure predictor",
        [&]
        {
            guess = current.cells;
            Sum mass, area, head, cap_profile;
            for (size_t c = 0; c < guess.size(); ++c)
            {
                if (between)
                    guess[c] = interpolate(earlier->cells[c], current.cells[c], weight);
                else
                {
                    guess[c].velocity.component(axis) += fraction(static_cast<LO>(c)) * speed;
                    for (const auto& phase : accepted.cells[c].phases)
                        mass += low_mach_detail::phase_mass(phase);
                }
            }
            if (between)
                flux.resize(current.faces.size());
            for (size_t f = 0; f < current.faces.size(); ++f)
            {
                const LO face = static_cast<LO>(f);
                if (boundary.cap(face))
                {
                    const LO cell = mesh.owner_cell(face);
                    const auto a = mesh.face_area(face);
                    const auto x = fraction(cell);
                    double cell_mass = 0.;
                    for (const auto& phase : seed.cells[cell].phases)
                        cell_mass += low_mach_detail::phase_mass(phase);
                    const auto rho = cell_mass / ale.new_cell_volumes()[cell];
                    const auto g = acceleration.dot(mesh.face_centroid(face) - mesh.cell_centroid(cell));
                    area += a;
                    head += a * std::fma(rho, g, guess[cell].mechanical_pressure);
                    cap_profile += a * profile(x);
                }
                if (between && !mesh.is_geometry_exterior_face(face))
                {
                    const auto mapped =
                        earlier->faces[f].projected_flux(mesh.face_area_vector(face), ale.face_mesh_fluxes()[f]);
                    flux[f] = std::lerp(mapped, seed.faces[f].flux, weight);
                    valid &= std::isfinite(flux[f]);
                }
            }
            local = {mass.value(), area.value(), head.value(), cap_profile.value()};
        });
    Teuchos::reduceAll(
        *mesh.owned_cell_map()->getComm(), Teuchos::REDUCE_SUM, int(local.size()), local.data(), global.data());
    // Keep the affine mesh velocity guess. The pressure response tends to
    // the quadratic profile at zero compliance. Anchor it to the cap datum.
    const double datum = global[2] / global[1];
    const double mean_profile = global[3] / global[1];
    const double scale = between ? 0. : (global[0] / global[1]) * (speed / dt);
    valid &= depth > 0. && global[1] > 0. && (between || global[0] > 0.) && std::isfinite(datum) &&
             std::isfinite(mean_profile) && std::isfinite(scale);
    collective_local_validation(mesh, "Vented height predictor domain",
        [&]
        {
            for (size_t c = 0; c < guess.size(); ++c)
            {
                const auto x = fraction(static_cast<LO>(c));
                const auto* step = boundary.coupled;
                const double change = step && step->cap.fraction > 0.
                                          ? speed * global[1] * step->cap.pressure_per_rate[c]
                                          : scale * (mean_profile - profile(x));
                guess[c].mechanical_pressure += change - datum;
                valid &= seed.admissible(options, c, guess[c].velocity, guess[c].mechanical_pressure);
            }
        });
    earlier = std::move(current);
    if (!all_ready(mesh, valid))
        return true; // Retain the already checked last solution, before any source callback.

    for (size_t c = 0; c < guess.size(); ++c)
    {
        auto& cell = seed.cells[c];
        const auto change = guess[c].mechanical_pressure - cell.mechanical_pressure;
        cell.velocity = guess[c].velocity;
        cell.mechanical_pressure = guess[c].mechanical_pressure;
        for (auto& phase : cell.phases)
            phase.absolute_pressure =
                phase.temperature == 0. ? seed.pressure + cell.mechanical_pressure : phase.absolute_pressure + change;
    }
    for (size_t f = 0; f < flux.size(); ++f)
        seed.faces[f].flux = flux[f];
    return true;
}
} // namespace SimpleFluid::Reacting::vented_detail
