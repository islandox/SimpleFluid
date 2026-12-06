#include "solvers/details/LowMachEqmomState.hh"

#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"

namespace SimpleFluid::Reacting::eqmom_transport_detail
{
namespace
{
using Sum = SimpleFluid::detail::CompensatedSum<double>;

void require(bool valid, const char* diagnostic)
{
    if (!valid)
        throw std::invalid_argument(diagnostic);
}
} // namespace

EqmomMassCertificate certify_eqmom_mass(const EqmomPopulationSchema& schema, std::span<const double> species,
    std::span<const double> moments, std::optional<double> physical_kg, double tolerance)
{
    using eqmom_coordinate_detail::EqmomSegmentCoordinate;
    using eqmom_coordinate_detail::ScaledMass;
    const auto nonnegative = [](double x) { return std::isfinite(x) && x >= 0; };
    const auto& catalog = schema.catalog().species();
    require(species.size() == catalog.size() && moments.size() == schema.total_moment_width() &&
                std::ranges::all_of(species, nonnegative) && std::ranges::all_of(moments, nonnegative) &&
                (!physical_kg || nonnegative(*physical_kg)),
        "EQMOM physical mass certificate has invalid species, moments or reference kg.");

    int units = std::numeric_limits<int>::min();
    if (physical_kg && *physical_kg > 0)
        units = std::ilogb(*physical_kg);
    for (std::size_t s = 0; s < species.size(); ++s)
        if (species[s] > 0)
            units = std::max(units, std::ilogb(species[s]) + std::ilogb(catalog[s].molarMass) + 2);
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
    {
        const auto block = moments.subspan(schema.moment_offset(r), schema.moment_width(r));
        const EqmomSegmentCoordinate coordinate{schema, r};
        for (std::size_t k = 0; k <= coordinate.mass_order(); ++k)
        {
            const auto term = coordinate.mass_term(k, block[k]);
            if (term.mantissa.value() > 0)
                units = std::max(units, term.exponent);
        }
    }
    if (units == std::numeric_limits<int>::min())
        return {};

    Sum native, contracted;
    for (std::size_t s = 0; s < species.size(); ++s)
        ScaledMass::product({species[s], catalog[s].molarMass}).append_to(native, units);
    for (std::size_t r = 0; r < schema.segments().size(); ++r)
        EqmomSegmentCoordinate{schema, r}.append_mass_to(
            contracted, moments.subspan(schema.moment_offset(r), schema.moment_width(r)), units);

    const double n = native.value(), m = contracted.value();
    const double expected = physical_kg ? std::scalbn(*physical_kg, -units) : n;
    const auto error = [](double a, double b)
    {
        const double scale = std::max(a, b);
        return scale > 0 ? std::abs(a - b) / scale : 0.;
    };
    const double residual = std::max({error(m, n), error(expected, n), error(m, expected)});
    require(std::isfinite(n) && std::isfinite(m) && std::isfinite(expected) && residual <= tolerance,
        "EQMOM moment contraction, native species and physical kg do not reconcile.");
    const double native_kg = std::scalbn(n, units), moment_kg = std::scalbn(m, units);
    require(nonnegative(native_kg) && nonnegative(moment_kg) && (n == 0 || native_kg > 0) && (m == 0 || moment_kg > 0),
        "EQMOM absolute mass is outside binary64 kg range.");
    return {native_kg, moment_kg, residual};
}
} // namespace SimpleFluid::Reacting::eqmom_transport_detail
