#include "MoM/quadratures/details/EqmomSegmentCoordinate.hh"

namespace SimpleFluid::Reacting::eqmom_coordinate_detail
{
EqmomPopulationSchema::SegmentLayout EqmomSegmentCoordinate::make_layout(
    const EqmomSegmentSpec& spec, double mass_scale_kg, std::size_t moment_offset, std::size_t sample_offset)
{
    const double physical_scale =
        spec.kernel == EqmomKernelKind::Beta ? spec.upper_mass_kg - spec.lower_mass_kg : mass_scale_kg;
    EqmomPopulationSchema::SegmentLayout layout{
        moment_offset, sample_offset, physical_scale, spec.lower_mass_kg, physical_scale};
    if (spec.coordinate == EqmomCoordinateKind::PhysicalMass)
        return layout;
    if (spec.coordinate != EqmomCoordinateKind::CubeRootPhysicalMass)
        throw std::invalid_argument("Unknown EQMOM segment coordinate.");
    if ((!spec.cubic_beta1() && spec.primary_nodes != 2) || spec.quadrature_order < 3)
        throw std::invalid_argument("EQMOM cube-root mass requires Beta1, Beta2 or Gamma2 and order >= 3.");
    const double origin = bracketed_cubic_root(spec.lower_mass_kg);
    double width;
    if (spec.kernel == EqmomKernelKind::Beta)
    {
        layout.upper_root = bracketed_cubic_root(spec.upper_mass_kg);
        if (std::nextafter(spec.lower_mass_kg, spec.upper_mass_kg) == spec.upper_mass_kg)
            throw std::invalid_argument("EQMOM cube-root segment has no representable interior kg mass.");
        width = difference_of_cubes_ratio(physical_scale, layout.upper_root, origin);
    }
    else
        width = bracketed_cubic_root(mass_scale_kg);
    if (!std::isfinite(width) || width <= 0 || !(origin + width > origin))
        throw std::invalid_argument("Unresolvable EQMOM cube-root coordinate width.");
    layout.coordinate_origin = origin;
    layout.coordinate_width = width;
    const std::array terms{ScaledMass::product({3., origin, origin, width}),
        ScaledMass::product({3., origin, width, width}), ScaledMass::product({width, width, width})};
    for (std::size_t i = 0; i < terms.size(); ++i)
        layout.cubic_coefficients[i] = {terms[i].mantissa.components(), terms[i].exponent};
    return layout;
}
} // namespace SimpleFluid::Reacting::eqmom_coordinate_detail
