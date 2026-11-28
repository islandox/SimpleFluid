#include "equations/QbmmMoments.hh"
#include "equations/QbmmCapillaryThermodynamics.hh"
#include "equations/QbmmPopulationSchema.hh"
#include "equations/details/QbmmReportNumber.hh"
#include "utils/CompensatedSum.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
namespace
{
using Sum = detail::CompensatedSum<long double>;

bool positive(long double value)
{
    return std::isfinite(value) && value > 0;
}

double positive_double(long double value)
{
    if (!positive(value) || value > std::numeric_limits<double>::max())
        throw std::invalid_argument("QBMM positive quantity is outside the representable range.");
    const auto result = static_cast<double>(value);
    if (std::abs(value - result) / value > qbmm_reconstruction_tolerance)
        throw std::invalid_argument("QBMM positive quantity is outside the representable range.");
    return result;
}

double positive_double(double value)
{
    if (!std::isfinite(value) || value <= 0)
        throw std::invalid_argument("QBMM positive quantity is outside the representable range.");
    return value;
}

template<class Real> struct DiameterMoments
{
    void add(Real count, Real diameter)
    {
        for (auto& moment : moments)
        {
            count *= diameter;
            moment += count;
        }
    }

    [[nodiscard]] Real area() const { return std::numbers::pi_v<Real> * moments[1].value(); }

    void populate(QbmmGeometryView& view, double cell_volume, Real total_area, Real six_times_volume) const
    {
        view.diameter_moment_density[0] = view.number_density;
        for (std::size_t i = 0; i < moments.size(); ++i)
            view.diameter_moment_density[i + 1] = positive_double(moments[i].value() / cell_volume);
        view.area_density = positive_double(total_area / cell_volume);
        view.d32 = positive_double(six_times_volume / total_area);
        const auto [minimum, maximum] =
            std::minmax_element(view.diameter_m.begin(), view.diameter_m.begin() + view.active_atoms);
        view.min_diameter = *minimum;
        view.max_diameter = *maximum;
    }

    std::array<detail::CompensatedSum<Real>, 3> moments{};
};

std::array<Sum, 4> sum_moments(std::span<const QbmmAtom> atoms)
{
    std::array<Sum, 4> sums{};
    for (const auto& atom : atoms)
    {
        long double term = atom.count;
        sums[0] += term;
        for (std::size_t k = 1; k < sums.size(); ++k)
        {
            term *= atom.mass_over_scale;
            sums[k] += term;
        }
    }
    return sums;
}

double fused(double a, double b, double c)
{
#if defined(__GNUC__) && defined(__FMA__)
    return __builtin_fma(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

// Kahan's difference of products retains the sign at a cancellation boundary.
double determinant(double a, double b, double d)
{
    const double bb = b * b;
    return fused(a, d, -bb) + fused(-b, b, bb);
}

void verify(QbmmQuadrature& result, const QbmmMomentBlock& h, std::span<const QbmmAtom> atoms)
{
    for (const auto& atom : atoms)
        if (!positive(atom.count) || !positive(atom.mass_over_scale))
        {
            result.status = InversionStatus::IllConditioned;
            return;
        }
    const auto sums = sum_moments(atoms);
    bool consistent = true;
    for (std::size_t k = 0; k < sums.size(); ++k)
    {
        const long double error = std::abs(sums[k].value() - h[k]);
        const long double relative_error = error / h[k];
        result.reconstruction.absolute[k] = qbmm_detail::diagnostic_double(error);
        result.reconstruction.relative[k] = qbmm_detail::diagnostic_double(relative_error);
        consistent &= relative_error <= qbmm_reconstruction_tolerance;
    }
    if (!consistent)
    {
        result.status = InversionStatus::ReconstructionFailure;
        return;
    }
    result.active_atoms = static_cast<unsigned>(atoms.size());
    std::ranges::copy(atoms, result.atoms.begin());
    result.status = atoms.size() == 1 ? InversionStatus::RankOne : InversionStatus::TwoNodes;
}
} // namespace

QbmmMomentBlock qbmm_atom_moments(std::span<const QbmmAtom> atoms)
{
    if (atoms.empty())
        return {};
    for (const auto& atom : atoms)
        if (!positive(atom.count) || !positive(atom.mass_over_scale))
            throw std::invalid_argument("QBMM active atom needs positive finite count and mass.");
    const auto sums = sum_moments(atoms);
    QbmmMomentBlock result;
    for (std::size_t k = 0; k < result.size(); ++k)
        result[k] = positive_double(sums[k].value());
    return result;
}

QbmmMomentBlock qbmm_cell_moments(const QbmmPopulationSchema& schema, QbmmCellView cell)
{
    if (cell.population != schema.population() || cell.catalog_fingerprint != schema.catalog().fingerprint() ||
        cell.schema_fingerprint != schema.fingerprint())
        throw std::invalid_argument("QBMM cell family or catalog differs from the schema.");
    const QbmmMomentBlock h{cell.number, schema.scaled_mass(cell.species_moles), cell.shape.H2, cell.shape.H3};
    if (!std::ranges::all_of(h, positive) && !std::ranges::all_of(h, [](double x) { return x == 0; }))
        throw std::invalid_argument("QBMM occupied family needs finite positive material, count and shape.");
    return h;
}

QbmmQuadrature invert_qbmm_moments(QbmmMomentBlock h) noexcept
{
    QbmmQuadrature result;
    if (std::ranges::all_of(h, [](double x) { return x == 0; }))
    {
        result.status = InversionStatus::Absent;
        return result;
    }
    if (!std::ranges::all_of(h, positive))
        return result;

    // Scale count and coordinate by exact powers of two, centering the mean at O(1).
    // H0 and H1 individually can differ by hundreds of orders of magnitude.
    const int count_exponent = std::ilogb(h[0]);
    const int coord = std::ilogb(h[1]) - count_exponent;
    auto& report = result.conditioning;
    report.coordinate_exponent = coord;
    std::array<double, 4> m;
    for (int k = 0; k < 4; ++k)
        m[k] = std::scalbn(h[k], -count_exponent - k * coord);
    const long double d0 = determinant(m[0], m[1], m[2]), d1 = determinant(m[1], m[2], m[3]);
    const long double m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3];
    const long double hankel_margin = d0 / (m0 * m2 + m1 * m1);
    const long double shifted_hankel_margin = d1 / (m1 * m3 + m2 * m2);
    report.hankel_margin = qbmm_detail::diagnostic_double(hankel_margin);
    report.shifted_hankel_margin = qbmm_detail::diagnostic_double(shifted_hankel_margin);
    result.status = InversionStatus::IllConditioned;
    if (!std::ranges::all_of(m, positive) || !std::isfinite(hankel_margin) || !std::isfinite(shifted_hankel_margin))
        return result;

    const long double a0 = m1 / m0;
    report.a0 = qbmm_detail::diagnostic_double(a0, coord);
    if (std::abs(hankel_margin) <= qbmm_rank_tolerance)
    {
        const long double mono2 = m1 * a0, mono3 = mono2 * a0;
        if (std::abs(mono2 - m2) > qbmm_rank_tolerance * m2 || std::abs(mono3 - m3) > qbmm_rank_tolerance * m3)
        {
            result.status = d0 > 0 && d1 > 0 ? InversionStatus::IllConditioned : InversionStatus::InconsistentRank;
            return result;
        }
        const QbmmAtom atom{h[0], static_cast<double>(std::scalbn(a0, coord))};
        const std::span singleton(&atom, 1);
        if (d0 > 0 && d1 == 0)
        {
            // Binary64 rounding can produce an exactly singular shifted matrix
            // even from a single positive atom (e.g. count 0.4 at size 5).
            // At this ambiguous boundary require that one positive atom, with
            // the entire original count, rounds back to every input exactly.
            const auto sums = sum_moments(singleton);
            for (std::size_t k = 0; k < h.size(); ++k)
                if (static_cast<double>(sums[k].value()) != h[k])
                {
                    result.status = InversionStatus::NonpositiveSupport;
                    return result;
                }
        }
        verify(result, h, singleton);
        return result;
    }
    if (d0 <= 0 || d1 <= 0)
    {
        result.status = d0 <= 0 ? InversionStatus::InconsistentRank : InversionStatus::NonpositiveSupport;
        return result;
    }
    if (shifted_hankel_margin <= qbmm_rank_tolerance)
        return result; // A positive lower endpoint cannot be resolved at the input precision.

    const long double b1 = d0 / (m0 * m0), det_j = d1 / d0;
    // det(J) = a0*a1 - b1. Recover a1 using positive terms only.
    const long double a1 = (det_j + b1) / a0;
    report.a1 = qbmm_detail::diagnostic_double(a1, coord);
    report.b1 = qbmm_detail::diagnostic_double(b1, 2 * coord);
    const long double offdiag = std::sqrt(b1), half_gap = (a1 - a0) / 2;
    const long double radius = std::hypot(half_gap, offdiag);
    const long double upper = (a0 + a1) / 2 + radius, lower = det_j / upper;
    // Squared first components of the Jacobi rotation. Neither weight is
    // obtained by subtracting a nearly total weight from the original count.
    const long double tangent = offdiag / (std::abs(half_gap) + radius);
    const long double major = static_cast<long double>(h[0]) / (1 + tangent * tangent);
    const long double minor = (major * tangent) * tangent;
    const std::array<QbmmAtom, 2> atoms{
        {{static_cast<double>(half_gap >= 0 ? major : minor), static_cast<double>(std::scalbn(lower, coord))},
            {static_cast<double>(half_gap >= 0 ? minor : major), static_cast<double>(std::scalbn(upper, coord))}}};
    if (!(atoms[0].mass_over_scale < atoms[1].mass_over_scale))
        return result;
    verify(result, h, atoms);
    return result;
}

QbmmGeometryView qbmm_geometry(const QbmmPopulationSchema& schema, QbmmCellView cell, double cell_volume_m3,
    std::optional<double> phase_specific_volume_m3_per_kg)
{
    if (!positive(cell_volume_m3))
        throw std::invalid_argument("QBMM geometry needs finite positive bulk volume.");
    const auto h = qbmm_cell_moments(schema, cell);
    const auto quadrature = invert_qbmm_moments(h);
    if (!quadrature.valid())
        throw std::invalid_argument("QBMM geometry needs a realizable population.");
    QbmmGeometryView view;
    if (quadrature.status == InversionStatus::Absent)
        return view;
    if (!phase_specific_volume_m3_per_kg || !positive(*phase_specific_volume_m3_per_kg))
        throw std::invalid_argument("Occupied QBMM geometry needs a positive common-pressure EOS specific volume.");

    view.active_atoms = quadrature.active_atoms;
    Sum material_mass;
    for (std::size_t s = 0; s < cell.species_moles.size(); ++s)
        material_mass += static_cast<long double>(cell.species_moles[s]) * schema.catalog().species()[s].molarMass;
    view.mass_kg = positive_double(material_mass.value());
    view.number_density = positive_double(static_cast<long double>(cell.number) / cell_volume_m3);
    DiameterMoments<long double> diameter_moments;
    for (unsigned i = 0; i < view.active_atoms; ++i)
    {
        const auto atom = quadrature.atoms[i];
        const long double mass = static_cast<long double>(schema.mass_scale_kg()) * atom.mass_over_scale;
        const long double diameter =
            std::cbrt(6 / std::numbers::pi_v<long double> * mass * *phase_specific_volume_m3_per_kg);
        view.mass_kg_per_bubble[i] = positive_double(mass);
        view.diameter_m[i] = positive_double(diameter);
        view.radius_m[i] = positive_double(diameter / 2);
        diameter_moments.add(atom.count, diameter);
    }
    diameter_moments.populate(view, cell_volume_m3, diameter_moments.area(),
        6 * material_mass.value() * *phase_specific_volume_m3_per_kg);
    return view;
}

QbmmCapillaryGeometryView qbmm_geometry(const QbmmCapillaryFamilyState& state, double cell_volume_m3)
{
    positive_double(cell_volume_m3);
    validate_qbmm_capillary_energy_basis(state.energy_basis);
    if (state.active_atoms > state.nodes.size())
        throw std::invalid_argument("QBMM capillary geometry has too many active nodes.");
    QbmmCapillaryGeometryView view;
    if (state.active_atoms == 0)
        return view;
    if (!std::isfinite(state.surface_tension_N_per_m) || state.surface_tension_N_per_m < 0)
        throw std::invalid_argument("QBMM capillary geometry needs finite nonnegative surface tension.");

    view.active_atoms = state.active_atoms;
    view.surface_tension_N_per_m = state.surface_tension_N_per_m;
    view.mass_kg = positive_double(state.total_mass_kg);
    view.number_density = positive_double(state.total_count / cell_volume_m3);
    DiameterMoments<double> diameter_moments;
    for (unsigned a = 0; a < state.active_atoms; ++a)
    {
        const auto& node = state.nodes[a];
        if (!std::isfinite(node.laplace_pressure_pa) || node.laplace_pressure_pa < 0)
            throw std::invalid_argument("QBMM capillary geometry needs a finite nonnegative pressure jump.");
        view.mass_kg_per_bubble[a] = positive_double(node.mass_kg);
        view.radius_m[a] = positive_double(node.radius_m);
        view.diameter_m[a] = positive_double(node.diameter_m);
        view.absolute_pressure_pa[a] = positive_double(node.absolute_pressure_pa);
        view.laplace_pressure_pa[a] = node.laplace_pressure_pa;
        view.density_kg_per_m3[a] = positive_double(node.point.density);
        diameter_moments.add(positive_double(node.count), node.diameter_m);
    }
    diameter_moments.populate(view, cell_volume_m3, state.total_area_m2, 6 * state.total_volume_m3);
    return view;
}
} // namespace SimpleFluid::Reacting
