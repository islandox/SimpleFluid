#include "solvers/details/LowMachEqmomReport.hh"

#include "equations/CollectiveValidation.hh"
#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"
#include "solvers/details/LowMachEqmomFacade.hh"
#include "utils/CompensatedSum.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace SimpleFluid::Reacting::eqmom_solver_detail
{
namespace
{
using namespace eqmom_transport_detail;
using Sum = SimpleFluid::detail::CompensatedSum<double>;
constexpr double infinity = std::numeric_limits<double>::infinity();
constexpr auto status_count = std::tuple_size_v<decltype(EqmomSegmentGlobalReport::status_counts)>;

SIMPLEFLUID_SOLVERS_LOCAL void require(bool condition, const char* diagnostic)
{
    if (!condition)
        throw std::invalid_argument(diagnostic);
}

SIMPLEFLUID_SOLVERS_LOCAL void add_product(Sum& total, double a, double b)
{
    const double p = a * b;
    total += p;
    total += std::fma(a, b, -p);
}

struct SIMPLEFLUID_SOLVERS_LOCAL Geometry
{
    EqmomCapillaryGeometry observed;
    double volume = 0, area = 0, stability = 0;
};

SIMPLEFLUID_SOLVERS_LOCAL Geometry ordinary_geometry(const EqmomPopulationSchema& schema, std::size_t r,
    std::span<const double> moments, std::span<const EqmomTransportSample> samples, bool continuous, double volume)
{
    Geometry result;
    if (samples.empty())
        return result;

    const auto& segment = schema.segments()[r];
    auto& observed = result.observed;
    observed.absent = false;
    observed.number_density = moments[0] / volume;
    observed.mass_kg = eqmom_coordinate_detail::EqmomSegmentCoordinate{schema, r}.segment_mass_kg(moments);
    observed.min_quadrature_diameter_m = infinity;
    observed.support_min_mass_kg = continuous ? segment.lower_mass_kg : infinity;
    observed.support_max_mass_kg = continuous ? segment.upper_mass_kg : 0.;
    Sum material_volume, area;
    for (const auto& sample : samples)
    {
        const double diameter = 2 * sample.radius_m;
        observed.min_quadrature_diameter_m = std::min(observed.min_quadrature_diameter_m, diameter);
        observed.max_quadrature_diameter_m = std::max(observed.max_quadrature_diameter_m, diameter);
        if (!continuous)
        {
            observed.support_min_mass_kg = std::min(observed.support_min_mass_kg, sample.point.physical_mass_kg);
            observed.support_max_mass_kg = std::max(observed.support_max_mass_kg, sample.point.physical_mass_kg);
        }
        add_product(material_volume, sample.point.weight, sample.volume_m3);
        add_product(area, sample.point.weight, (std::numbers::pi * diameter) * diameter);
    }
    result.volume = material_volume.value();
    result.area = area.value();
    observed.area_density = result.area / volume;
    observed.d32 = 6 * (result.volume / result.area);
    result.stability = 1.; ///< Common-pressure spherical limit.
    require(std::isfinite(observed.number_density) && observed.number_density > 0 && std::isfinite(observed.mass_kg) &&
                observed.mass_kg > 0 && std::isfinite(observed.d32) && observed.d32 > 0 &&
                std::isfinite(observed.area_density) && observed.area_density > 0,
        "EQMOM common-pressure report geometry is unrepresentable.");
    return result;
}

struct SIMPLEFLUID_SOLVERS_LOCAL ReportLayout
{
    std::size_t species, segments, number, moments, physical, end;

    explicit ReportLayout(const EqmomPopulationSchema& schema)
        : species(schema.catalog().species().size()), segments(schema.segments().size()), number(species),
          moments(number + 5), physical(moments + schema.total_moment_width()), end(physical + 3 * segments)
    {
        (void) checked_eqmom_count(end);
        (void) checked_eqmom_count(status_count * segments);
    }
};

struct SIMPLEFLUID_SOLVERS_LOCAL LocalTotals
{
    std::vector<Sum> budget;
    std::vector<unsigned long long> classifications;
    std::vector<double> residual, stability;
};

SIMPLEFLUID_SOLVERS_LOCAL EqmomOwnedCellReport evaluate(const Mesh& mesh, std::size_t c,
    const EqmomTransportFieldState& fields, const ReportLayout& layout, LocalTotals& totals)
{
    const auto& cell = fields.cells[c];
    const auto& schema = *fields.schema;
    const double volume = mesh.cell_volume(static_cast<LO>(c));
    require(std::isfinite(volume) && volume > 0, "EQMOM report needs positive native cell volumes.");
    const auto recovered = recover_eqmom_cell(fields, cell);
    const auto moments = eqmom_unpack_moments(schema, cell.number, cell.species_moles, cell.shape);
    const double closure_mass_error =
        certify_eqmom_mass(schema, cell.species_moles, moments.moments, recovered.mass_kg).relative_error;
    const auto inversion = invert_eqmom_moments(schema, moments);
    const auto rule = build_eqmom_quadrature(schema, moments, inversion);

    std::optional<EqmomCapillaryFamilyState> curved;
    std::optional<EqmomCapillaryGeometryView> shapes;
    if (fields.surface_tension)
    {
        curved = solve_eqmom_capillary_family(schema, cell.number, cell.species_moles, moments, rule, *fields.gas,
            *fields.surface_tension, recovered.temperature_K, cell.carrier_pressure_pa, fields.branch, fields.domain);
        shapes = eqmom_capillary_geometry(schema, *curved, volume);
    }
    EqmomOwnedCellReport result;
    result.temperature_K = recovered.temperature_K;
    result.eos_volume_m3 = recovered.volume_m3;
    result.advected_material_volume_m3 = cell.advected_material_volume_m3;
    result.volume_defect_m3 = std::fma(-1., cell.advected_material_volume_m3, recovered.volume_m3);
    const std::array family{
        cell.number, recovered.mass_kg, cell.internal_energy_J, recovered.volume_m3, cell.advected_material_volume_m3};
    for (std::size_t s = 0; s < layout.species; ++s)
        totals.budget[s] += cell.species_moles[s];
    for (std::size_t i = 0; i < family.size(); ++i)
        totals.budget[layout.number + i] += family[i];
    for (std::size_t i = 0; i < moments.moments.size(); ++i)
        totals.budget[layout.moments + i] += moments.moments[i];

    result.segments.reserve(layout.segments);
    for (std::size_t r = 0; r < layout.segments; ++r)
    {
        const auto& inverted = inversion.segments[r];
        const auto block = moments.segment(schema, r);
        const auto classification = inverted.status == EqmomInversionStatus::ThreeKernels
                                        ? status_count - 1
                                        : static_cast<std::size_t>(inverted.status);
        require(inverted.valid(), "EQMOM report contains an inadmissible segment.");
        ++totals.classifications[status_count * r + classification];

        Geometry geometry;
        if (curved)
        {
            const auto& s = curved->segments[r];
            geometry = {shapes->segments[r], s.total_volume_m3, s.total_area_m2, s.minimum_stability_margin};
        }
        else
        {
            const auto samples =
                std::span(recovered.samples)
                    .subspan(rule.segment_offsets[r], rule.segment_offsets[r + 1] - rule.segment_offsets[r]);
            const bool continuous = !samples.empty() && !samples.front().point.is_dirac;
            geometry = ordinary_geometry(schema, r, block, samples, continuous, volume);
        }
        const auto offset = layout.physical + 3 * r;
        totals.budget[offset] += geometry.observed.mass_kg;
        totals.budget[offset + 1] += geometry.volume;
        totals.budget[offset + 2] += geometry.area;
        if (!geometry.observed.absent)
            totals.stability[r] = std::min(totals.stability[r], geometry.stability);
        const double residual = std::max({*std::ranges::max_element(inverted.relative_moment_errors),
            *std::ranges::max_element(rule.relative_moment_errors[r]), inverted.relative_mass_error,
            rule.relative_mass_errors[r], closure_mass_error});
        totals.residual[r] = std::max(totals.residual[r], residual);
        result.segments.push_back({inverted.status, {block.begin(), block.end()}, std::move(geometry.observed),
            residual, geometry.stability, geometry.volume, geometry.area});
    }
    return result;
}
} // namespace

EqmomStateReport report(const EqmomMesh& mesh, const EqmomSolverState& state)
{
    require_bindings(mesh, state);
    EqmomStateReport result;
    std::optional<ReportLayout> layout;
    LocalTotals local;
    std::vector<double> operands, global_budget, global_residual, global_stability;
    std::vector<unsigned long long> global_counts;
    collective_detail::collective_local_validation(mesh, "EQMOM report state and physical observables",
        [&]
        {
            require(state.cells.size() == mesh.num_owned_cells(), "EQMOM report requires native owned-cell layout.");
            layout.emplace(*state.binding.schema);
            const auto fields = private_state(state);
            const auto segments = layout->segments;
            local = {std::vector<Sum>(layout->end), std::vector<unsigned long long>(status_count * segments),
                std::vector<double>(segments), std::vector<double>(segments, infinity)};
            global_counts.resize(local.classifications.size());
            global_budget.resize(layout->end);
            global_stability.resize(segments);
            global_residual.resize(segments);
            result.owned_cells.reserve(fields.cells.size());
            for (std::size_t c = 0; c < fields.cells.size(); ++c)
                result.owned_cells.push_back(evaluate(mesh, c, fields, *layout, local));
            operands.reserve(layout->end);
            for (const auto& total : local.budget)
            {
                require(std::isfinite(total.value()), "EQMOM rank-local report budget is unrepresentable.");
                operands.push_back(total.value());
            }
        });

    const auto& comm = *mesh.owned_cell_map()->getComm();
    sum_eqmom_budget(comm, operands, global_budget);
    Teuchos::reduceAll(comm, Teuchos::REDUCE_SUM, checked_eqmom_count(global_counts.size()),
        local.classifications.data(), global_counts.data());
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MAX, checked_eqmom_count(global_residual.size()), local.residual.data(),
        global_residual.data());
    Teuchos::reduceAll(comm, Teuchos::REDUCE_MIN, checked_eqmom_count(global_stability.size()), local.stability.data(),
        global_stability.data());
    collective_detail::collective_local_validation(mesh, "EQMOM global report publication",
        [&]
        {
            require(std::ranges::all_of(global_budget, [](double x) { return std::isfinite(x); }),
                "EQMOM global report budget is unrepresentable.");
            const auto& schema = *state.binding.schema;
            const auto& l = *layout;
            result.species_moles.assign(global_budget.begin(), global_budget.begin() + l.species);
            result.number = global_budget[l.number];
            result.mass_kg = global_budget[l.number + 1];
            result.internal_energy_J = global_budget[l.number + 2];
            result.eos_volume_m3 = global_budget[l.number + 3];
            result.advected_material_volume_m3 = global_budget[l.number + 4];
            result.maximum_relative_residual = *std::ranges::max_element(global_residual);
            const double minimum = *std::ranges::min_element(global_stability);
            result.minimum_stability_margin = std::isfinite(minimum) ? minimum : 0.;
            result.segments.resize(l.segments);
            Sum moment_mass;
            for (std::size_t r = 0; r < l.segments; ++r)
            {
                auto& segment = result.segments[r];
                std::copy_n(global_counts.begin() + status_count * r, status_count, segment.status_counts.begin());
                const auto start = global_budget.begin() + l.moments + schema.moment_offset(r);
                segment.moments.assign(start, start + schema.moment_width(r));
                segment.number = segment.moments.front();
                const auto offset = l.physical + 3 * r;
                segment.mass_kg = global_budget[offset];
                moment_mass += segment.mass_kg;
                segment.eos_volume_m3 = global_budget[offset + 1];
                segment.area_m2 = global_budget[offset + 2];
                segment.maximum_relative_residual = global_residual[r];
                segment.minimum_stability_margin = std::isfinite(global_stability[r]) ? global_stability[r] : 0.;
            }
            result.moment_mass_kg = moment_mass.value();
            require(SimpleFluid::detail::binary64::close(
                        result.mass_kg, result.moment_mass_kg, 4096 * SimpleFluid::detail::binary64::epsilon),
                "EQMOM global native species and contracted segment kg differ.");
        });
    return result;
}
} // namespace SimpleFluid::Reacting::eqmom_solver_detail
