#include "MoM/QbmmCapillaryThermodynamics.hh"
#include "MoM/quadratures/QbmmMoments.hh"
#include "MoM/QbmmPopulationSchema.hh"
#include "MoM/quadratures/details/QbmmArithmetic.hh"
#include "MoM/quadratures/details/QbmmReportNumber.hh"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
namespace
{
using qbmm_detail::product;
using qbmm_detail::product_terms;
using qbmm_detail::Sum;

bool positive(double value)
{
    return std::isfinite(value) && value > 0;
}

double positive_double(double value)
{
    if (!positive(value))
        throw std::invalid_argument("QBMM positive quantity is outside the representable range.");
    return value;
}

struct DiameterMoments
{
    void add(double count, double diameter, double volume)
    {
        moments[0].append(product_terms({count, diameter}, volume));
        moments[1].append(product_terms({count, diameter, diameter}, volume));
        moments[2].append(product_terms({count, diameter, diameter, diameter}, volume));
    }

    void populate(QbmmGeometryView& view, double area_density, double d32) const
    {
        view.diameter_moment_density[0] = view.number_density;
        for (std::size_t i = 0; i < moments.size(); ++i)
            view.diameter_moment_density[i + 1] = positive_double(moments[i].value());
        view.area_density = positive_double(area_density);
        view.d32 = positive_double(d32);
        const auto [minimum, maximum] =
            std::minmax_element(view.diameter_m.begin(), view.diameter_m.begin() + view.active_atoms);
        view.min_diameter = *minimum;
        view.max_diameter = *maximum;
    }

    std::array<Sum, 3> moments{};
};

std::array<Sum, 4> sum_moments(std::span<const QbmmAtom> atoms)
{
    std::array<Sum, 4> sums{};
    for (const auto& atom : atoms)
    {
        const auto terms = qbmm_detail::atom_terms(atom.count, atom.mass_over_scale);
        for (std::size_t k = 0; k < sums.size(); ++k)
            sums[k].append(terms[k]);
    }
    return sums;
}

bool rounds_to(std::span<const QbmmAtom> atoms, const QbmmMomentBlock& h)
{
    try
    {
        const auto sums = sum_moments(atoms);
        return std::ranges::equal(sums, h, {}, &Sum::value);
    }
    catch (const std::invalid_argument&)
    {
        return false;
    }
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
double difference_of_products(double a, double b, double c, double d)
{
    const double cd = c * d;
    return fused(a, b, -cd) + fused(-c, d, cd);
}

Sum scalar_sum(double value)
{
    Sum result;
    result += value;
    return result;
}

Sum quotient(const Sum& numerator, const Sum& denominator)
{
    const double q = numerator.value() / denominator.value();
    const auto [nh, nl] = numerator.components();
    const auto [dh, dl] = denominator.components();
    auto residual = scalar_sum(fused(-q, dh, nh));
    residual += nl;
    residual += -q * dl;
    auto result = scalar_sum(q);
    result += residual.value() / denominator.value();
    return result;
}

Sum square(const Sum& value)
{
    const auto [high, low] = value.components();
    const double squared = high * high;
    auto result = scalar_sum(squared);
    result += fused(high, high, -squared);
    result += 2 * high * low;
    return result;
}

Sum square_root(const Sum& value)
{
    const double root = std::sqrt(value.value());
    const auto [high, low] = value.components();
    auto residual = scalar_sum(fused(-root, root, high));
    residual += low;
    auto result = scalar_sum(root);
    result += residual.value() / (2 * root);
    return result;
}

// Keep the roundoff in the scaled Jacobi solve until each atom is represented.
// This avoids perturbing pressure/volume closure through several separately
// rounded recurrence coefficients. Normalized operands are bounded here.
std::array<QbmmAtom, 2> compensated_jacobi(double m0, double m1, double d0, double d1, int count_exponent, int coord)
{
    const auto count = scalar_sum(m0);
    const auto mean = quotient(scalar_sum(m1), count);
    const auto variance = quotient(scalar_sum(d0), square(count));
    const auto determinant = quotient(scalar_sum(d1), scalar_sum(d0));
    auto second_numerator = determinant;
    second_numerator.append(variance);
    const auto second = quotient(second_numerator, mean);

    auto center = second;
    center.append(mean);
    auto half_gap = second;
    for (const double part : mean.components())
        half_gap += -part;
    const auto halve = [](const Sum& value)
    {
        const auto [high, low] = value.components();
        auto half = scalar_sum(high * .5);
        half += low * .5;
        return half;
    };
    center = halve(center);
    half_gap = halve(half_gap);

    auto radius_squared = square(half_gap);
    radius_squared.append(variance);
    const auto radius = square_root(radius_squared);
    auto upper = center;
    upper.append(radius);
    const auto lower = quotient(determinant, upper);

    auto divisor = radius;
    const bool major_at_lower = half_gap.value() >= 0;
    for (const double part : half_gap.components())
        divisor += major_at_lower ? part : -part;
    const auto tangent = quotient(square_root(variance), divisor);
    const auto weight_ratio = square(tangent);
    auto weight_divisor = scalar_sum(1);
    weight_divisor.append(weight_ratio);
    const auto major = quotient(count, weight_divisor);
    const auto [ratio_high, ratio_low] = weight_ratio.components();
    auto minor = major;
    (void) qbmm_detail::multiply(minor, ratio_high);
    minor += major.value() * ratio_low;

    using qbmm_detail::checked_scale;
    return {
        {{checked_scale((major_at_lower ? major : minor).value(), count_exponent), checked_scale(lower.value(), coord)},
            {checked_scale((major_at_lower ? minor : major).value(), count_exponent),
                checked_scale(upper.value(), coord)}}};
}

void verify(QbmmQuadrature& result, const QbmmMomentBlock& h, std::span<const QbmmAtom> atoms)
{
    for (const auto& atom : atoms)
        if (!positive(atom.count) || !positive(atom.mass_over_scale))
        {
            result.status = InversionStatus::IllConditioned;
            return;
        }
    std::array<Sum, 4> sums;
    try
    {
        sums = sum_moments(atoms);
    }
    catch (const std::invalid_argument&)
    {
        result.status = InversionStatus::ReconstructionFailure;
        return;
    }
    bool consistent = true;
    for (std::size_t k = 0; k < sums.size(); ++k)
    {
        auto difference = sums[k];
        difference += -h[k];
        const double error = std::abs(difference.value());
        const double relative_error = error / h[k];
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
    const double d0 = difference_of_products(m[0], m[2], m[1], m[1]),
                 d1 = difference_of_products(m[1], m[3], m[2], m[2]);
    const double m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3];
    const double hankel_margin = d0 / (m0 * m2 + m1 * m1);
    const double shifted_hankel_margin = d1 / (m1 * m3 + m2 * m2);
    report.hankel_margin = qbmm_detail::diagnostic_double(hankel_margin);
    report.shifted_hankel_margin = qbmm_detail::diagnostic_double(shifted_hankel_margin);
    result.status = InversionStatus::IllConditioned;
    if (!std::ranges::all_of(m, positive) || !std::isfinite(hankel_margin) || !std::isfinite(shifted_hankel_margin))
        return result;

    const double a0 = m1 / m0;
    report.a0 = qbmm_detail::diagnostic_double(a0, coord);
    if (std::abs(hankel_margin) <= qbmm_rank_tolerance)
    {
        const double mono2 = m1 * a0, mono3 = mono2 * a0;
        if (std::abs(mono2 - m2) > qbmm_rank_tolerance * m2 || std::abs(mono3 - m3) > qbmm_rank_tolerance * m3)
        {
            result.status = d0 > 0 && d1 > 0 ? InversionStatus::IllConditioned : InversionStatus::InconsistentRank;
            return result;
        }
        const QbmmAtom atom{h[0], std::scalbn(a0, coord)};
        const std::span singleton(&atom, 1);
        if (d0 > 0 && d1 == 0)
        {
            // Binary64 rounding can produce an exactly singular shifted matrix
            // even from a single positive atom (e.g. count 0.4 at size 5).
            // At this ambiguous boundary require that one positive atom, with
            // the entire original count, rounds back to every input exactly.
            if (!rounds_to(singleton, h))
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

    const double b1 = d0 / (m0 * m0), det_j = d1 / d0;
    // det(J) = a0*a1 - b1. Recover a1 using positive terms only.
    const double a1 = (det_j + b1) / a0;
    report.a1 = qbmm_detail::diagnostic_double(a1, coord);
    report.b1 = qbmm_detail::diagnostic_double(b1, 2 * coord);
    std::array<QbmmAtom, 2> atoms;
    try
    {
        // Leave room for both the squared gap and squared rotation tangent
        // in the compensated evaluation. The wide normalized case uses hypot.
        if (a1 < 0x1p250 && b1 < 0x1p250)
            atoms = compensated_jacobi(m0, m1, d0, d1, count_exponent, coord);
        else
        {
            const double offdiag = std::sqrt(b1), half_gap = (a1 - a0) / 2;
            const double radius = std::hypot(half_gap, offdiag);
            const double upper = std::midpoint(a0, a1) + radius, lower = det_j / upper;
            // Both weights come from the Jacobi rotation, preserving a small
            // but resolved weight without subtracting two nearly equal counts.
            const double tangent = offdiag / (std::abs(half_gap) + radius);
            const double major = h[0] / (1 + tangent * tangent);
            const double minor = product({major, tangent, tangent});
            atoms = {{{half_gap >= 0 ? major : minor, qbmm_detail::checked_scale(lower, coord)},
                {half_gap >= 0 ? minor : major, qbmm_detail::checked_scale(upper, coord)}}};
        }
    }
    catch (const std::invalid_argument&)
    {
        return result; // A node is outside the representable range.
    }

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
        material_mass.append(product_terms({cell.species_moles[s], schema.catalog().species()[s].molarMass}));
    view.mass_kg = positive_double(material_mass.value());
    view.number_density = positive_double(product({cell.number}, cell_volume_m3));
    DiameterMoments diameter_moments;
    for (unsigned i = 0; i < view.active_atoms; ++i)
    {
        const auto atom = quadrature.atoms[i];
        const double mass = product({schema.mass_scale_kg(), atom.mass_over_scale});
        constexpr double sphere_factor = 6 / std::numbers::pi;
        const double diameter_cube = sphere_factor * mass * *phase_specific_volume_m3_per_kg;
        const double diameter =
            std::isnormal(diameter_cube)
                ? std::cbrt(diameter_cube)
                : product({std::cbrt(sphere_factor), std::cbrt(mass), std::cbrt(*phase_specific_volume_m3_per_kg)});
        view.mass_kg_per_bubble[i] = positive_double(mass);
        view.diameter_m[i] = positive_double(diameter);
        view.radius_m[i] = positive_double(product({diameter}, 2));
        diameter_moments.add(atom.count, diameter, cell_volume_m3);
    }
    const double area_density = product({std::numbers::pi, diameter_moments.moments[1].value()});
    diameter_moments.populate(view, area_density,
        product({6, material_mass.value(), *phase_specific_volume_m3_per_kg}, cell_volume_m3,
            qbmm_reconstruction_tolerance, area_density));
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
    view.number_density = positive_double(product({state.total_count}, cell_volume_m3));
    DiameterMoments diameter_moments;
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
        diameter_moments.add(positive_double(node.count), node.diameter_m, cell_volume_m3);
    }
    diameter_moments.populate(
        view, product({state.total_area_m2}, cell_volume_m3), product({6, state.total_volume_m3}, state.total_area_m2));
    return view;
}
} // namespace SimpleFluid::Reacting
