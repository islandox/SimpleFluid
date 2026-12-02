#include "equations/EqmomPopulationSchema.hh"

#include "equations/EqmomMoments.hh"
#include "equations/QbmmMoments.hh"
#include "equations/details/EqmomKernel.hh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <sstream>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
namespace
{
using eqmom_coordinate_detail::append_native_mass_product;
using eqmom_coordinate_detail::append_species_mass;
using eqmom_coordinate_detail::EqmomSegmentCoordinate;
using eqmom_coordinate_detail::mass_product_ratio;
using eqmom_coordinate_detail::mass_unit_exponent;
using eqmom_coordinate_detail::native_mass_above_reference;
using eqmom_coordinate_detail::Sum;
using eqmom_kernel_detail::KernelSchema;
constexpr double composition_tolerance = 64 * std::numeric_limits<double>::epsilon();
constexpr double packing_tolerance = 256 * std::numeric_limits<double>::epsilon();

void require(bool condition, const char* message)
{
    if (!condition)
        throw std::invalid_argument(message);
}

bool agrees(double lhs, double rhs, double tolerance)
{
    if (!std::isfinite(lhs) || !std::isfinite(rhs))
        return false;
    // A relative test with no absolute floor preserves positive subnormal stocks.
    const double scale = std::max(std::abs(lhs), std::abs(rhs));
    return !(scale > 0) || std::abs(lhs - rhs) / scale <= tolerance;
}

void validate_block(const EqmomPopulationSchema& schema, std::size_t r, std::span<const double> block)
{
    require(std::ranges::all_of(block, [](double x) { return std::isfinite(x) && x >= 0; }),
        "EQMOM moments must be finite and nonnegative.");
    const bool occupied = block[0] > 0;
    const bool shifted = block[1] > 0;
    require(!shifted || occupied, "Positive EQMOM first moment requires positive count.");
    require(!occupied || shifted || schema.segment_owns_lower(r), "EQMOM lower endpoint is excluded.");
    if (shifted && schema.segments()[r].kernel == EqmomKernelKind::Beta)
        require(std::adjacent_find(block.begin(), block.end(), std::less_equal{}) == block.end(),
            "EQMOM moments do not resolve the excluded upper endpoint.");
    for (const double higher : block.subspan(2))
        require((higher > 0) == shifted, "Inconsistent or unrepresentable EQMOM moment occupancy.");
}

int reconciliation_units(const KernelSchema& kernel, double scaled_mass)
{
    const int units = mass_unit_exponent(kernel.population());
    return kernel.legacy_encoding() || !(scaled_mass > 0) ? units : units + std::ilogb(scaled_mass);
}

void reconcile_native(const KernelSchema& kernel, double number, double mass, const EqmomExpandedMoments& expanded)
{
    const auto& schema = kernel.population();
    const int units = reconciliation_units(kernel, mass);
    Sum count_sum, mass_sum;
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const auto block = expanded.segment(schema, r);
        validate_block(schema, r, block);
        count_sum += block[0];
        const auto coordinate = kernel.coordinate(r);
        if (kernel.legacy_encoding())
            coordinate.append_mass_to(mass_sum, block, units);
        else
            for (std::size_t k = 0; k <= coordinate.mass_order(); ++k)
                coordinate.mass_term(k, block[k]).append_to(mass_sum, units);
    }
    require(
        agrees(number, count_sum.value(), packing_tolerance) &&
            agrees(mass, mass_product_ratio(mass_sum.value(), 1, 1, schema.mass_scale_kg(), units), packing_tolerance),
        "EQMOM moments do not reconcile with native count and species mass.");
}

void accumulate_atom(std::array<Sum, 5>& moments, std::size_t width, double count, double y)
{
    double contribution = count;
    for (std::size_t k = 0; k < width; ++k)
    {
        require(std::isfinite(contribution) && (!(y > 0) || contribution > 0), "Unrepresentable EQMOM atomic moment.");
        moments[k] += contribution;
        contribution *= y;
    }
}

struct AtomicStock
{
    double source = 0;
    double local = 0;
    double mass_kg = 0;
    Sum count;
};

struct AtomicSegment
{
    std::array<AtomicStock, 2> atoms;
    std::size_t size = 0;
};

EqmomCompactShapeState pack_atoms(const KernelSchema& kernel, double number, std::span<const double> moles,
    const EqmomExpandedMoments& moments, std::span<AtomicSegment> expected)
{
    const auto& schema = kernel.population();
    auto result = pack_moments(kernel, number, moles, moments);
    const auto recovered = unpack_moments(kernel, number, moles, result);
    const auto inversion = invert_moments(kernel, recovered);
    require(inversion.valid(), "Unrepresentable EQMOM atomic initialization or migration.");
    for (std::size_t r = 0; r < expected.size(); ++r)
    {
        const auto& segment = inversion.segments[r];
        const auto atoms = std::span{expected[r].atoms}.first(expected[r].size);
        require(segment.active_components == atoms.size(), "EQMOM migration cannot preserve atomic rank.");
        std::ranges::sort(atoms, {}, &AtomicStock::local);
        for (std::size_t i = 0; i < atoms.size(); ++i)
        {
            const auto& component = segment.components[i];
            require(!(component.width > 0) && agrees(component.local_mean, atoms[i].local, packing_tolerance) &&
                        agrees(component.weight, atoms[i].count.value(), packing_tolerance),
                "EQMOM migration cannot preserve a zero-width atom's support or count.");
            if (!kernel.legacy_encoding())
                require(schema.owning_segment(component.physical_mean_kg) == r &&
                            agrees(component.physical_mean_kg, atoms[i].mass_kg, packing_tolerance),
                    "EQMOM migration cannot preserve a zero-width atom's physical mass.");
        }
    }
    return result;
}
} // namespace

#ifndef SIMPLEFLUID_EQMOM_TEST_PROVIDER
EqmomPopulationSchema::EqmomPopulationSchema(std::shared_ptr<const SpeciesCatalog> catalog,
    std::uint64_t catalog_fingerprint, std::string population, std::string_view phase_identity, bool dispersed_phase,
    double mass_scale_kg, std::vector<EqmomMassFraction> fractions, std::vector<EqmomSegmentSpec> segments,
    EqmomLowerBoundaryPolicy lower, EqmomUpperBoundaryPolicy upper, EqmomClosureVersions versions)
    : d_catalog(std::move(catalog)), d_population(std::move(population)), d_mass_scale(mass_scale_kg),
      d_segments(std::move(segments)), d_lower(lower), d_upper(upper), d_versions(versions)
{
    require(d_catalog && d_catalog->fingerprint() == catalog_fingerprint,
        "EQMOM catalog fingerprint must match the host catalog.");
    require(dispersed_phase && !d_population.empty() && d_population == phase_identity,
        "An EQMOM family requires a matching named dispersed gas phase.");
    require(std::isfinite(d_mass_scale) && d_mass_scale > 0, "Invalid EQMOM mass scale.");
    require(versions.inversion == 1 && versions.quadrature == 1 && versions.packing == 1,
        "Unknown EQMOM closure policy version.");

    const auto& species = d_catalog->species();
    require(fractions.size() == species.size(), "EQMOM fractions must have the catalog size.");
    Sum total_fraction, moles_per_kg;
    d_fractions.reserve(fractions.size());
    for (std::size_t s = 0; s < fractions.size(); ++s)
    {
        const auto [id, fraction] = fractions[s];
        require(id == species[s].id && std::isfinite(fraction) && fraction >= 0 && fraction <= 1,
            "EQMOM fractions must be nonnegative and in catalog order.");
        require(!(fraction > 0) || d_catalog->allows(id, SpeciesPhase::Dispersed),
            "Positive EQMOM fractions require species admitted to dispersed gas.");
        d_fractions.push_back(fraction > 0 ? fraction : 0.0);
        total_fraction += fraction;
        moles_per_kg += fraction / species[s].molarMass;
    }
    require(agrees(total_fraction.value(), 1, composition_tolerance), "EQMOM fractions must sum to one.");
    d_mixture_molar_mass = 1 / moles_per_kg.value();
    require(std::isfinite(d_mixture_molar_mass) && d_mixture_molar_mass > 0, "Unrepresentable EQMOM molar mass.");

    require(!d_segments.empty() && d_segments.size() <= std::numeric_limits<std::uint32_t>::max(),
        "Invalid EQMOM segment count.");
    const double lower_end = d_segments.front().lower_mass_kg;
    require((lower == EqmomLowerBoundaryPolicy::OpenZero && lower_end == 0) ||
                (lower == EqmomLowerBoundaryPolicy::ClosedPhysicalMinimum && lower_end > 0),
        "The EQMOM lower boundary must be open zero or a positive physical minimum.");
    const double infinity = std::numeric_limits<double>::infinity();
    require(
        (upper == EqmomUpperBoundaryPolicy::Unbounded && d_segments.back().upper_mass_kg == infinity) ||
            (upper == EqmomUpperBoundaryPolicy::FiniteOutletRequired && std::isfinite(d_segments.back().upper_mass_kg)),
        "The EQMOM upper policy must match the tail support.");
    d_layout.reserve(d_segments.size());
    for (std::size_t r = 0; r < d_segments.size(); ++r)
    {
        auto& segment = d_segments[r];
        const bool bounded = std::isfinite(segment.upper_mass_kg);
        require(std::isfinite(segment.lower_mass_kg) && segment.lower_mass_kg >= 0 &&
                    segment.upper_mass_kg > segment.lower_mass_kg &&
                    (r == 0 || segment.lower_mass_kg == d_segments[r - 1].upper_mass_kg),
            "EQMOM segments must be contiguous and strictly ordered.");
        require((bounded && segment.kernel == EqmomKernelKind::Beta) ||
                    (!bounded && segment.upper_mass_kg == infinity && r == d_segments.size() - 1 &&
                        segment.kernel == EqmomKernelKind::ShiftedGamma),
            "EQMOM kernels must match their segment support.");
        require(segment.primary_nodes == 1 || segment.primary_nodes == 2, "EQMOM supports one or two primary nodes.");
        require(segment.quadrature_order > segment.primary_nodes && segment.quadrature_order <= max_quadrature_order,
            "Invalid EQMOM secondary quadrature order.");
        const double width = EqmomSegmentCoordinate::physical_mass_width_kg(segment, d_mass_scale);
        const double scale = width / d_mass_scale;
        const double offset = segment.lower_mass_kg / d_mass_scale;
        require(std::isfinite(width) && std::isfinite(scale) && scale > 0 && std::isfinite(offset) &&
                    (!(segment.lower_mass_kg > 0) || offset > 0),
            "Unrepresentable EQMOM segment coordinate.");
        if (!(segment.lower_mass_kg > 0))
            segment.lower_mass_kg = 0.0; // Canonical wire representation of the open lower boundary.
        const std::size_t moment_width = 2 * segment.primary_nodes + 1;
        const std::size_t samples = segment.primary_nodes * segment.quadrature_order;
        require(d_moment_width <= std::vector<double>().max_size() - moment_width &&
                    d_sample_capacity <= std::numeric_limits<std::size_t>::max() - samples,
            "EQMOM segment layout overflows storage bounds.");
        d_layout.push_back({d_moment_width, d_sample_capacity, width, scale, offset});
        d_moment_width += moment_width;
        d_sample_capacity += samples;
    }

    const auto encode = [this](std::uint64_t value, unsigned bytes = 8)
    {
        for (unsigned i = 0; i < bytes; ++i)
            d_bytes.push_back(static_cast<std::byte>((value >> (8 * i)) & 0xff));
    };
    const auto encode_double = [&encode](double value) { encode(std::bit_cast<std::uint64_t>(value)); };
    for (const char c : std::string_view{"EQMOM"})
        d_bytes.push_back(static_cast<std::byte>(c));
    encode(1, 4); // Schema encoding revision.
    encode(catalog_fingerprint);
    encode(d_population.size());
    for (const char c : d_population)
        d_bytes.push_back(static_cast<std::byte>(static_cast<unsigned char>(c)));
    encode_double(d_mass_scale);
    encode(d_fractions.size());
    for (std::size_t s = 0; s < d_fractions.size(); ++s)
    {
        encode(species[s].id, 4);
        encode_double(d_fractions[s]);
    }
    encode(static_cast<std::uint32_t>(lower), 4);
    encode(static_cast<std::uint32_t>(upper), 4);
    encode(versions.inversion, 4);
    encode(versions.quadrature, 4);
    encode(versions.packing, 4);
    encode(d_segments.size());
    for (const auto& segment : d_segments)
    {
        encode_double(segment.lower_mass_kg);
        encode_double(segment.upper_mass_kg);
        encode(static_cast<std::uint32_t>(segment.kernel), 4);
        encode(segment.primary_nodes, 4);
        encode(segment.quadrature_order, 4);
        encode(segment.law_regime_tag, 4);
    }
    d_fingerprint = 14695981039346656037ULL;
    for (const auto byte : d_bytes)
    {
        d_fingerprint ^= std::to_integer<std::uint64_t>(byte);
        d_fingerprint *= 1099511628211ULL;
    }
}

std::optional<std::size_t> EqmomPopulationSchema::owning_segment(double mass_kg) const noexcept
{
    if (!(mass_kg > 0) || !(mass_kg < d_segments.back().upper_mass_kg))
        return std::nullopt;
    const auto first_above = std::ranges::upper_bound(d_segments, mass_kg, {}, &EqmomSegmentSpec::lower_mass_kg);
    if (first_above == d_segments.begin())
        return std::nullopt;
    return static_cast<std::size_t>(first_above - d_segments.begin() - 1);
}

double EqmomPopulationSchema::scaled_mass(std::span<const double> moles) const
{
    require(std::ranges::all_of(moles, [](double n) { return n >= 0; }), "Negative EQMOM native species stock.");
    return scaled_mass_change(moles);
}

double EqmomPopulationSchema::scaled_mass_change(std::span<const double> moles) const
{
    require(moles.size() == d_fractions.size(), "EQMOM species packet must have the catalog size.");
    for (std::size_t s = 0; s < moles.size(); ++s)
        require(std::isfinite(moles[s]) && (d_fractions[s] > 0 || moles[s] == 0),
            "EQMOM species must be finite and zero for inactive fractions.");
    const int units = mass_unit_exponent(*this);
    Sum total;
    append_species_mass(total, *this, moles, units);
    const double mass = total.value();
    const double scaled = mass_product_ratio(mass, 1, 1, d_mass_scale, units);
    require(
        std::isfinite(scaled) && (std::abs(scaled) > 0 || !(std::abs(mass) > 0)), "Unrepresentable EQMOM scaled mass.");
    for (std::size_t s = 0; s < moles.size(); ++s)
        require(agrees(moles[s], mass_product_ratio(mass, d_fractions[s], 1, d_catalog->species()[s].molarMass, units),
                    composition_tolerance),
            "EQMOM species packet violates fixed composition.");
    return scaled;
}

std::vector<double> EqmomPopulationSchema::species_moles(double scaled_mass) const
{
    require(std::isfinite(scaled_mass), "EQMOM species packet requires a finite mass.");
    std::vector<double> moles(d_fractions.size());
    for (std::size_t s = 0; s < moles.size(); ++s)
    {
        if (d_fractions[s] > 0 && std::abs(scaled_mass) > 0)
        {
            moles[s] = mass_product_ratio(scaled_mass, d_mass_scale, d_fractions[s], d_catalog->species()[s].molarMass);
            require(std::isfinite(moles[s]) && std::abs(moles[s]) > 0, "Unrepresentable EQMOM mole stock.");
        }
    }
    require(agrees(scaled_mass_change(moles), scaled_mass, composition_tolerance),
        "EQMOM moles do not reproduce the requested mass.");
    return moles;
}

#endif

namespace eqmom_kernel_detail
{
namespace
{
// Bound the uncertainty of independently rounded native stocks and retained
// moments in the same binary unit as the residual. The factors account for
// normalization, difference of boundaries, and the cubic coefficient products.
// Accumulate in units of epsilon so the bound itself does not underflow.
double absolute_stock_uncertainty(double value)
{
    // Express half a subnormal quantum in units of binary64 epsilon.
    const double magnitude = std::abs(value);
    return magnitude > 0 ? std::max(magnitude, 0x1p-1023) : 0;
}

struct MassResidual
{
    Sum value, uncertainty;
    int units;

    static double coefficient_uncertainty(const EqmomSegmentCoordinate& coordinate)
    {
        // Cubic coefficients contain up to three root/width factors. The
        // allowance covers their brackets, the width denominator and the
        // compensated product. Affine coefficients have one subtraction.
        return coordinate.cubic() ? 32. : 4.;
    }

    void subtract(const EqmomSegmentCoordinate& coordinate, std::size_t order, double moment)
    {
        coordinate.mass_term(order, -moment).append_to(value, units);
        coordinate.mass_term(order, absolute_stock_uncertainty(moment))
            .times(coefficient_uncertainty(coordinate))
            .append_to(uncertainty, units);
    }
};

[[noreturn]] void unresolved_mass(
    std::size_t segment, std::size_t order, const char* reason, double residual, const MassResidual& mass)
{
    std::ostringstream message;
    message << "EQMOM mass residual for segment " << segment << " order " << order << ' ' << reason << " (residual "
            << residual << ", bound " << mass.uncertainty.value() * std::numeric_limits<double>::epsilon()
            << ", both in 2^" << mass.units << " kg units).";
    throw std::invalid_argument(message.str());
}

constexpr double max_residual_uncertainty = packing_tolerance / std::numeric_limits<double>::epsilon();

EqmomExpandedMoments unpack_and_certify(const KernelSchema& kernel, double number, std::span<const double> moles,
    const EqmomCompactShapeState& shape, double& relative_uncertainty)
{
    using eqmom_coordinate_detail::ScaledMass;
    const auto& schema = kernel.population();
    const auto segments = schema.segments().size();
    const auto i = shape.omitted_count_segment;
    // The public v1 field name is retained. The private layout interprets
    // this ordinal as the segment omitting its own mass order.
    const auto j = shape.omitted_first_moment_segment;
    require(std::isfinite(number) && number >= 0 && i < segments && j < segments &&
                shape.extra_scalars.size() == schema.extra_scalar_count() &&
                std::ranges::all_of(
                    shape.extra_scalars, [](double x) { return std::isfinite(x) && x >= 0; }),
        "Invalid EQMOM compact state.");
    const double mass = schema.scaled_mass(moles);
    require((number > 0) == (mass > 0), "EQMOM count and native species mass must agree on occupancy.");
    EqmomExpandedMoments expanded{std::vector<double>(schema.total_moment_width())};
    std::size_t cursor = 0;
    for (std::size_t r = 0; r < segments; ++r)
    {
        auto block = expanded.segment(schema, r);
        const auto p = kernel.coordinate(r).mass_order();
        for (std::size_t k = 1; k < block.size(); ++k)
            if (k != p)
                block[k] = shape.extra_scalars[cursor++];
    }

    const bool legacy = kernel.legacy_encoding();
    const double reference = schema.segments()[i].lower_mass_kg;
    const int units = reconciliation_units(kernel, mass);
    MassResidual residual{native_mass_above_reference(schema, moles, number, reference, units, legacy), {}, units};
    if (!legacy)
    {
        for (std::size_t s = 0; s < moles.size(); ++s)
        {
            const double molar_mass = schema.catalog().species()[s].molarMass;
            ScaledMass::product({4., absolute_stock_uncertainty(moles[s]), molar_mass})
                .append_to(residual.uncertainty, units);
        }
        ScaledMass::product({4., reference, absolute_stock_uncertainty(number)}).append_to(residual.uncertainty, units);
    }

    Sum omitted_count, retained_count;
    omitted_count += number;
    for (std::size_t r = 0; r < segments; ++r)
    {
        if (r == i)
            continue;
        const double count = shape.extra_scalars[cursor++];
        expanded.segment(schema, r)[0] = count;
        omitted_count += -count;
        const auto coordinate = kernel.coordinate(r);
        coordinate.subtract_lower_offset(residual.value, reference, count, units, legacy);
        if (!legacy)
        {
            retained_count += absolute_stock_uncertainty(count);
            ScaledMass::product(
                {4., std::abs(coordinate.lower_mass_kg() - reference), absolute_stock_uncertainty(count)})
                .append_to(residual.uncertainty, units);
        }
    }
    const double recovered_count = omitted_count.value();
    double count_condition = 0;
    if (!legacy && (number != 0 || recovered_count != 0))
    {
        require(std::isfinite(recovered_count) && recovered_count > 0,
            "EQMOM omitted count is negative, zero, or nonfinite in an occupied stock.");
        count_condition =
            4 * (absolute_stock_uncertainty(number) / recovered_count + retained_count.value() / recovered_count);
        require(
            count_condition <= max_residual_uncertainty, "Unresolved EQMOM omitted count at native-stock precision.");
    }
    expanded.segment(schema, i)[0] = recovered_count;
    for (std::size_t r = 0; r < segments; ++r)
    {
        const auto coordinate = kernel.coordinate(r);
        auto block = expanded.segment(schema, r);
        const auto p = coordinate.mass_order();
        for (std::size_t k = 1; k < p; ++k)
            residual.subtract(coordinate, k, block[k]);
        if (r == j)
            continue;
        const double stored = shape.extra_scalars[cursor++];
        block[p] = legacy ? stored / schema.segment_scale(r) : stored;
        require(!(stored > 0) || block[p] > 0, "Unrepresentable EQMOM retained first moment.");
        if (legacy)
            append_native_mass_product(residual.value, -stored, schema.mass_scale_kg(), units);
        else
            residual.subtract(coordinate, p, stored);
    }

    const auto coordinate = kernel.coordinate(j);
    const auto p = coordinate.mass_order();
    const double physical_residual = residual.value.value();
    auto pivot_block = expanded.segment(schema, j);
    const auto reject = [&](const char* why)
    {
        if (legacy)
            throw std::invalid_argument("Unrepresentable EQMOM omitted first moment.");
        unresolved_mass(j, p, why, physical_residual, residual);
    };
    if (!std::isfinite(physical_residual) || physical_residual < 0)
        reject("is negative or nonfinite");
    double mass_condition = 0;
    const bool structural_zero =
        !legacy && std::ranges::all_of(pivot_block.subspan(1), [](double m) { return m == 0; });
    if (structural_zero)
    {
        // Other stored orders prove either vacancy or an owned-lower atom.
        // Reconciliation still checks the independent number and kg stocks.
        if (!(physical_residual <= residual.uncertainty.value() * std::numeric_limits<double>::epsilon()))
            reject("disagrees with an exactly zero mass moment");
    }
    else
    {
        if (!legacy)
        {
            mass_condition =
                residual.uncertainty.value() / physical_residual + MassResidual::coefficient_uncertainty(coordinate);
            if (!(physical_residual > 0 && mass_condition <= max_residual_uncertainty))
                reject("is unresolved at native-stock precision");
        }
        const double local = coordinate.recover_mass_moment(physical_residual, units);
        if (!std::isfinite(local) || (physical_residual > 0 && !(local > 0)))
            reject("cannot be represented in local coordinates");
        if (!legacy && !agrees(coordinate.mass_term(p, local).in_units(units), physical_residual, packing_tolerance))
            reject("does not survive the leading-coefficient division");
        pivot_block[p] = local;
    }
    reconcile_native(kernel, number, mass, expanded);
    relative_uncertainty = std::max(count_condition, mass_condition);
    return expanded;
}
} // namespace

EqmomExpandedMoments unpack_moments(
    const KernelSchema& kernel, double number, std::span<const double> moles, const EqmomCompactShapeState& shape)
{
    double uncertainty;
    return unpack_and_certify(kernel, number, moles, shape, uncertainty);
}

EqmomCompactShapeState pack_moments(
    const KernelSchema& kernel, double number, std::span<const double> moles, const EqmomExpandedMoments& expanded)
{
    const auto& schema = kernel.population();
    require(std::isfinite(number) && number >= 0 && expanded.moments.size() == schema.total_moment_width(),
        "Invalid EQMOM expanded state.");
    const double mass = schema.scaled_mass(moles);
    reconcile_native(kernel, number, mass, expanded);
    const auto segments = schema.segments().size();
    const bool legacy = kernel.legacy_encoding();
    const int units = reconciliation_units(kernel, mass);

    EqmomCompactShapeState shape;
    shape.extra_scalars.reserve(schema.extra_scalar_count());
    std::vector<double> counts(segments), mass_contributions(segments), retained_mass(segments);
    for (std::size_t r = 0; r < segments; ++r)
    {
        const auto coordinate = kernel.coordinate(r);
        const auto block = expanded.segment(schema, r);
        const auto p = coordinate.mass_order();
        for (std::size_t k = 1; k < block.size(); ++k)
            if (k != p)
                shape.extra_scalars.push_back(block[k]);
        counts[r] = block[0];
        retained_mass[r] = legacy ? schema.segment_scale(r) * block[p] : block[p];
        require(std::isfinite(retained_mass[r]) && (!(block[p] > 0) || retained_mass[r] > 0),
            legacy ? "Unrepresentable EQMOM shifted first moment." : "Unrepresentable EQMOM retained mass moment.");
        mass_contributions[r] = legacy ? retained_mass[r] : coordinate.mass_term(p, block[p]).in_units(units);
    }

    const auto raw_size = shape.extra_scalars.size();
    const auto try_pivots = [&](std::size_t count_pivot, std::size_t mass_pivot)
    {
        shape.extra_scalars.resize(raw_size);
        shape.omitted_count_segment = static_cast<std::uint32_t>(count_pivot);
        shape.omitted_first_moment_segment = static_cast<std::uint32_t>(mass_pivot);
        for (std::size_t r = 0; r < segments; ++r)
            if (r != count_pivot)
                shape.extra_scalars.push_back(counts[r]);
        for (std::size_t r = 0; r < segments; ++r)
            if (r != mass_pivot)
                shape.extra_scalars.push_back(retained_mass[r]);
        double uncertainty;
        const auto recovered = unpack_and_certify(kernel, number, moles, shape, uncertainty);
        for (std::size_t k = 0; k < expanded.moments.size(); ++k)
            require(agrees(expanded.moments[k], recovered.moments[k], packing_tolerance),
                "EQMOM packing loses a segment-local moment.");
        return uncertainty;
    };

    const auto largest = [](std::span<const double> values)
    { return static_cast<std::size_t>(std::ranges::max_element(values) - values.begin()); };
    const auto first_count = largest(counts);
    const auto first_mass = largest(mass_contributions);
    try
    {
        try_pivots(first_count, first_mass);
        return shape;
    }
    catch (const std::invalid_argument&)
    {
        if (legacy || segments == 1)
            throw;
        // Alternative encodings must pass the same gates. Prefer the
        // smallest propagated relative uncertainty, with ordinal ties.
        std::optional<EqmomCompactShapeState> best;
        double best_uncertainty = std::numeric_limits<double>::infinity();
        for (std::size_t i = 0; i < segments; ++i)
            for (std::size_t j = 0; j < segments; ++j)
            {
                if ((i == first_count && j == first_mass) || !(counts[i] > 0))
                    continue;
                try
                {
                    const double uncertainty = try_pivots(i, j);
                    if (uncertainty < best_uncertainty)
                    {
                        best = shape;
                        best_uncertainty = uncertainty;
                    }
                }
                catch (const std::invalid_argument&)
                {
                    // The preferred pair's diagnostic is retained on exhaustion.
                }
            }
        if (best)
            return std::move(*best);
        throw;
    }
}

EqmomCompactShapeState initialize_monodisperse(const KernelSchema& kernel, double number, std::span<const double> moles)
{
    const auto& schema = kernel.population();
    const double scaled_mass = schema.scaled_mass(moles);
    require(std::isfinite(number) && number >= 0 && (number > 0) == (scaled_mass > 0),
        "Invalid EQMOM monodisperse native stock.");
    EqmomExpandedMoments expanded{std::vector<double>(schema.total_moment_width())};
    std::vector<AtomicSegment> expected(schema.segments().size());
    if (number > 0)
    {
        const int units = mass_unit_exponent(schema);
        Sum mass;
        append_species_mass(mass, schema, moles, units);
        const double mass_kg = mass_product_ratio(mass.value(), 1, 1, number, units);
        const auto r = schema.owning_segment(mass_kg);
        require(r.has_value(), "EQMOM monodisperse mass is outside the family support.");
        const double lower = schema.segments()[*r].lower_mass_kg;
        const double residual = native_mass_above_reference(schema, moles, number, lower, units).value();
        const auto mapping = kernel.coordinate(*r);
        const double local_first = mapping.cubic() ? 0 : mapping.mass_increment_to_local(residual, units);
        const double y = mapping.cubic() ? mapping.physical_mass_kg_to_local(mass_kg) : local_first / number;
        require(std::isfinite(y) && y >= 0 && (!(local_first > 0) || y > 0),
            "Unrepresentable EQMOM monodisperse coordinate.");
        require(kernel.legacy_encoding() || mass_kg != lower || residual == 0,
            "EQMOM monodisperse native mass rounds onto a physical cut.");
        auto block = expanded.segment(schema, *r);
        std::array<Sum, 5> moments;
        accumulate_atom(moments, block.size(), number, y);
        for (std::size_t k = 0; k < block.size(); ++k)
            block[k] = moments[k].value();
        auto& entry = expected[*r];
        entry.size = 1;
        entry.atoms[0].local = y;
        entry.atoms[0].mass_kg = mass_kg;
        entry.atoms[0].count += number;
    }
    return pack_atoms(kernel, number, moles, expanded, expected);
}

EqmomCompactShapeState migrate_mass_pivots(
    const KernelSchema& kernel, double number, std::span<const double> moles, std::span<const QbmmAtom> pivots)
{
    const auto& schema = kernel.population();
    std::vector<std::array<Sum, 5>> moments(schema.segments().size());
    std::vector<AtomicSegment> expected(schema.segments().size());
    for (const auto& pivot : pivots)
    {
        require(std::isfinite(pivot.count) && pivot.count > 0 && std::isfinite(pivot.mass_over_scale) &&
                    pivot.mass_over_scale > 0,
            "EQMOM migration requires active positive pivots.");
        const double mass = pivot.mass_over_scale * schema.mass_scale_kg();
        const auto r = schema.owning_segment(mass);
        require(r.has_value(), "EQMOM pivot is outside the family support.");
        const auto& segment = schema.segments()[*r];
        const double local =
            kernel.coordinate(*r).scaled_pivot_to_local(pivot.mass_over_scale, schema.mass_scale_kg(), mass);
        auto& entry = expected[*r];
        const auto known = std::span{entry.atoms}.first(entry.size);
        const auto existing = std::ranges::find(known, pivot.mass_over_scale, &AtomicStock::source);
        if (existing != known.end())
            existing->count += pivot.count;
        else
        {
            require(entry.size < segment.primary_nodes, "EQMOM segment has insufficient primary nodes for migration.");
            auto& atom = entry.atoms[entry.size++];
            atom.source = pivot.mass_over_scale;
            atom.local = local;
            atom.mass_kg = mass;
            atom.count += pivot.count;
        }
        accumulate_atom(moments[*r], schema.moment_width(*r), pivot.count, local);
    }
    EqmomExpandedMoments expanded{std::vector<double>(schema.total_moment_width())};
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        auto block = expanded.segment(schema, r);
        for (std::size_t k = 0; k < block.size(); ++k)
            block[k] = moments[r][k].value();
    }
    return pack_atoms(kernel, number, moles, expanded, expected);
}
} // namespace eqmom_kernel_detail

#ifndef SIMPLEFLUID_EQMOM_TEST_PROVIDER
EqmomCompactShapeState eqmom_pack_moments(const EqmomPopulationSchema& schema, double number,
    std::span<const double> moles, const EqmomExpandedMoments& expanded)
{
    return pack_moments(KernelSchema{schema}, number, moles, expanded);
}

EqmomExpandedMoments eqmom_unpack_moments(const EqmomPopulationSchema& schema, double number,
    std::span<const double> moles, const EqmomCompactShapeState& shape)
{
    return unpack_moments(KernelSchema{schema}, number, moles, shape);
}

EqmomCompactShapeState eqmom_initialize_monodisperse(
    const EqmomPopulationSchema& schema, double number, std::span<const double> moles)
{
    return initialize_monodisperse(KernelSchema{schema}, number, moles);
}

EqmomCompactShapeState eqmom_migrate_mass_pivots(
    const EqmomPopulationSchema& schema, double number, std::span<const double> moles, std::span<const QbmmAtom> pivots)
{
    return migrate_mass_pivots(KernelSchema{schema}, number, moles, pivots);
}
#endif
} // namespace SimpleFluid::Reacting
