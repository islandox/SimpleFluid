#include "equations/EqmomPopulationSchema.hh"

#include "equations/EqmomMoments.hh"
#include "equations/QbmmMoments.hh"
#include "utils/CompensatedSum.hh"

#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <stdexcept>

namespace SimpleFluid::Reacting
{
namespace
{
using Sum = detail::CompensatedSum<double>;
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

// Accumulate physical mass in units of a power of two near x*. This
// preserves the cancellation of physical boundaries and admits scaled stocks
// whose intermediate kg/cell products would overflow or underflow.
int mass_unit_exponent(const EqmomPopulationSchema& schema)
{
    int exponent;
    const double mantissa = std::frexp(schema.mass_scale_kg(), &exponent);
    return mantissa == 0.5 ? exponent - 1 : exponent;
}

void add_product(Sum& sum, double a, double b, int unit_exponent)
{
    int a_exp, b_exp;
    const double a_mantissa = std::frexp(a, &a_exp), b_mantissa = std::frexp(b, &b_exp);
    const int exponent = a_exp + b_exp - unit_exponent;
    const double product = a_mantissa * b_mantissa;
    const double leading = std::scalbn(product, exponent);
    require(std::isfinite(leading) && (std::abs(leading) > 0 || !(std::abs(a) > 0 && std::abs(b) > 0)),
        "Unrepresentable EQMOM mass product.");
    sum += leading;
    sum += std::scalbn(std::fma(a_mantissa, b_mantissa, -product), exponent);
}

double product_ratio(double a, double b, double c, double divisor, int exponent = 0)
{
    int a_exp, b_exp, c_exp, divisor_exp;
    const double mantissa =
        std::frexp(a, &a_exp) * std::frexp(b, &b_exp) * std::frexp(c, &c_exp) / std::frexp(divisor, &divisor_exp);
    return std::scalbn(mantissa, exponent + a_exp + b_exp + c_exp - divisor_exp);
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

void add_species_mass(Sum& sum, const EqmomPopulationSchema& schema, std::span<const double> moles, int unit_exponent)
{
    const auto& species = schema.catalog().species();
    for (std::size_t s = 0; s < moles.size(); ++s)
        add_product(sum, moles[s], species[s].molarMass, unit_exponent);
}

// Compute the physical residual before division by x*. Keep both the product
// residuals and the roundoff in differences of widely separated boundaries.
Sum mass_above_reference(const EqmomPopulationSchema& schema, std::span<const double> moles, double number,
    double reference, int unit_exponent)
{
    Sum residual;
    add_species_mass(residual, schema, moles, unit_exponent);
    add_product(residual, -reference, number, unit_exponent);
    return residual;
}

void subtract_offset(Sum& residual, double lower, double reference, double count, int unit_exponent)
{
    const double difference = lower - reference;
    const double negative_reference = difference - lower;
    const double correction = (lower - (difference - negative_reference)) - (reference + negative_reference);
    add_product(residual, -difference, count, unit_exponent);
    // The correction is already a roundoff term. Underflow here cannot remove the leading product.
    residual += product_ratio(-correction, count, 1, 1, -unit_exponent);
}

void reconcile_native(
    const EqmomPopulationSchema& schema, double number, double mass, const EqmomExpandedMoments& expanded)
{
    const int units = mass_unit_exponent(schema);
    Sum count_sum, mass_sum;
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const auto block = expanded.segment(schema, r);
        validate_block(schema, r, block);
        count_sum += block[0];
        add_product(mass_sum, schema.segments()[r].lower_mass_kg, block[0], units);
        add_product(mass_sum, schema.segment_width_kg(r), block[1], units);
    }
    require(agrees(number, count_sum.value(), packing_tolerance) &&
                agrees(mass, product_ratio(mass_sum.value(), 1, 1, schema.mass_scale_kg(), units), packing_tolerance),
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
    Sum count;
};

struct AtomicSegment
{
    std::array<AtomicStock, 2> atoms;
    std::size_t size = 0;
};

EqmomCompactShapeState pack_atoms(const EqmomPopulationSchema& schema, double number, std::span<const double> moles,
    const EqmomExpandedMoments& moments, std::span<AtomicSegment> expected)
{
    auto result = eqmom_pack_moments(schema, number, moles, moments);
    const auto recovered = eqmom_unpack_moments(schema, number, moles, result);
    const auto inversion = invert_eqmom_moments(schema, recovered);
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
        }
    }
    return result;
}
} // namespace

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
        const double width = bounded ? segment.upper_mass_kg - segment.lower_mass_kg : d_mass_scale;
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
    add_species_mass(total, *this, moles, units);
    const double mass = total.value();
    const double scaled = product_ratio(mass, 1, 1, d_mass_scale, units);
    require(
        std::isfinite(scaled) && (std::abs(scaled) > 0 || !(std::abs(mass) > 0)), "Unrepresentable EQMOM scaled mass.");
    for (std::size_t s = 0; s < moles.size(); ++s)
        require(agrees(moles[s], product_ratio(mass, d_fractions[s], 1, d_catalog->species()[s].molarMass, units),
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
            moles[s] = product_ratio(scaled_mass, d_mass_scale, d_fractions[s], d_catalog->species()[s].molarMass);
            require(std::isfinite(moles[s]) && std::abs(moles[s]) > 0, "Unrepresentable EQMOM mole stock.");
        }
    }
    require(agrees(scaled_mass_change(moles), scaled_mass, composition_tolerance),
        "EQMOM moles do not reproduce the requested mass.");
    return moles;
}

EqmomExpandedMoments eqmom_unpack_moments(const EqmomPopulationSchema& schema, double number,
    std::span<const double> moles, const EqmomCompactShapeState& shape)
{
    const std::size_t segments = schema.segments().size();
    const auto i = shape.omitted_count_segment;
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
        for (double& higher : expanded.segment(schema, r).subspan(2))
            higher = shape.extra_scalars[cursor++];

    const double reference = schema.segments()[i].lower_mass_kg;
    const int units = mass_unit_exponent(schema);
    auto residual = mass_above_reference(schema, moles, number, reference, units);
    Sum omitted_count;
    omitted_count += number;
    for (std::size_t r = 0; r < segments; ++r)
    {
        if (r == i)
            continue;
        const double count = shape.extra_scalars[cursor++];
        expanded.segment(schema, r)[0] = count;
        omitted_count += -count;
        subtract_offset(residual, schema.segments()[r].lower_mass_kg, reference, count, units);
    }
    expanded.segment(schema, i)[0] = omitted_count.value();
    for (std::size_t r = 0; r < segments; ++r)
    {
        if (r == j)
            continue;
        const double t = shape.extra_scalars[cursor++];
        const double local_first = t / schema.segment_scale(r);
        require(!(t > 0) || local_first > 0, "Unrepresentable EQMOM retained first moment.");
        expanded.segment(schema, r)[1] = local_first;
        add_product(residual, -t, schema.mass_scale_kg(), units);
    }
    const double physical_first = residual.value();
    const double local_first = product_ratio(physical_first, 1, 1, schema.segment_width_kg(j), units);
    require(std::isfinite(physical_first) && physical_first >= 0 && (!(physical_first > 0) || local_first > 0),
        "Unrepresentable EQMOM omitted first moment.");
    expanded.segment(schema, j)[1] = local_first;
    reconcile_native(schema, number, mass, expanded);
    return expanded;
}

EqmomCompactShapeState eqmom_pack_moments(const EqmomPopulationSchema& schema, double number,
    std::span<const double> moles, const EqmomExpandedMoments& expanded)
{
    require(std::isfinite(number) && number >= 0 && expanded.moments.size() == schema.total_moment_width(),
        "Invalid EQMOM expanded state.");
    const double mass = schema.scaled_mass(moles);
    reconcile_native(schema, number, mass, expanded);
    const std::size_t segments = schema.segments().size();
    EqmomCompactShapeState shape;
    shape.extra_scalars.reserve(schema.extra_scalar_count());
    std::vector<double> shifted(segments);
    for (std::size_t r = 0; r < segments; ++r)
    {
        const auto block = expanded.segment(schema, r);
        shape.extra_scalars.insert(shape.extra_scalars.end(), block.begin() + 2, block.end());
        shifted[r] = schema.segment_scale(r) * block[1];
        require(std::isfinite(shifted[r]) && (!(block[1] > 0) || shifted[r] > 0),
            "Unrepresentable EQMOM shifted first moment.");
        if (block[0] > expanded.segment(schema, shape.omitted_count_segment)[0])
            shape.omitted_count_segment = static_cast<std::uint32_t>(r);
        if (shifted[r] > shifted[shape.omitted_first_moment_segment])
            shape.omitted_first_moment_segment = static_cast<std::uint32_t>(r);
    }
    for (std::size_t r = 0; r < segments; ++r)
        if (r != shape.omitted_count_segment)
            shape.extra_scalars.push_back(expanded.segment(schema, r)[0]);
    for (std::size_t r = 0; r < segments; ++r)
        if (r != shape.omitted_first_moment_segment)
            shape.extra_scalars.push_back(shifted[r]);

    const auto recovered = eqmom_unpack_moments(schema, number, moles, shape);
    for (std::size_t k = 0; k < expanded.moments.size(); ++k)
        require(agrees(expanded.moments[k], recovered.moments[k], packing_tolerance),
            "EQMOM packing loses a segment-local moment.");
    return shape;
}

EqmomCompactShapeState eqmom_initialize_monodisperse(
    const EqmomPopulationSchema& schema, double number, std::span<const double> moles)
{
    const double scaled_mass = schema.scaled_mass(moles);
    require(std::isfinite(number) && number >= 0 && (number > 0) == (scaled_mass > 0),
        "Invalid EQMOM monodisperse native stock.");
    EqmomExpandedMoments expanded{std::vector<double>(schema.total_moment_width())};
    std::vector<AtomicSegment> expected(schema.segments().size());
    if (number > 0)
    {
        const int units = mass_unit_exponent(schema);
        Sum mass;
        add_species_mass(mass, schema, moles, units);
        const auto r = schema.owning_segment(product_ratio(mass.value(), 1, 1, number, units));
        require(r.has_value(), "EQMOM monodisperse mass is outside the family support.");
        const double lower = schema.segments()[*r].lower_mass_kg;
        const double residual = mass_above_reference(schema, moles, number, lower, units).value();
        const double local_first = product_ratio(residual, 1, 1, schema.segment_width_kg(*r), units);
        const double y = local_first / number;
        require(std::isfinite(y) && y >= 0 && (!(local_first > 0) || y > 0),
            "Unrepresentable EQMOM monodisperse coordinate.");
        auto block = expanded.segment(schema, *r);
        std::array<Sum, 5> moments;
        accumulate_atom(moments, block.size(), number, y);
        for (std::size_t k = 0; k < block.size(); ++k)
            block[k] = moments[k].value();
        auto& entry = expected[*r];
        entry.size = 1;
        entry.atoms[0].local = y;
        entry.atoms[0].count += number;
    }
    return pack_atoms(schema, number, moles, expanded, expected);
}

EqmomCompactShapeState eqmom_migrate_mass_pivots(
    const EqmomPopulationSchema& schema, double number, std::span<const double> moles, std::span<const QbmmAtom> pivots)
{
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
        const double shifted = std::fma(pivot.mass_over_scale, schema.mass_scale_kg(), -segment.lower_mass_kg);
        const double local = shifted / schema.segment_width_kg(*r);
        require(std::isfinite(local) && local >= 0 && (!(shifted > 0) || local > 0) &&
                    (mass != segment.lower_mass_kg || !(std::abs(shifted) > 0)) &&
                    (segment.kernel != EqmomKernelKind::Beta || local < 1),
            "EQMOM pivot has an ambiguous boundary or unrepresentable local coordinate.");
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
    return pack_atoms(schema, number, moles, expanded, expected);
}
} // namespace SimpleFluid::Reacting
