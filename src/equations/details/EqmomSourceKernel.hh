#pragma once

#include "equations/EqmomThermalReplay.hh"
#include "equations/details/EqmomKernel.hh"
#include "equations/details/EqmomPopulationStepper.hh"

namespace SimpleFluid::Reacting::eqmom_kernel_detail
{
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomPopulationAdvance advance_population(const KernelSchema& kernel,
    const CellSpeciesState& species, const EqmomPopulationState& population, const EqmomEventBatch& batch,
    const EqmomSourceControls& controls = {});

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomCapillaryGeometryView capillary_geometry(
    const KernelSchema& kernel, const EqmomCapillaryFamilyState& family, double cell_volume_m3);

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomCapillaryFamilyState solve_capillary_family(const KernelSchema& kernel,
    double number, std::span<const double> species_moles, const EqmomExpandedMoments& moments,
    const EqmomQuadratureRule& rule, const MixtureThermodynamics& gas, const SurfaceTensionLaw& surface_tension,
    double temperature_K, double carrier_pressure_pa, QbmmCapillaryBranchOptions branch = {},
    EqmomCapillaryDomainPolicy domain = {},
    QbmmCapillaryEnergyBasis basis = QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy);

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomCapillaryEquilibriumState solve_capillary_equilibrium(
    const KernelSchema& kernel, const EqmomCapillaryEquilibriumInput& input, double carrier_pressure_pa);

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL EqmomThermalReplayEvaluation evaluate_thermal_replay(
    const KernelSchema& kernel, const EqmomThermalReplayConfig& config, const EqmomCellThermalInput& input,
    double carrier_pressure_pa);

[[nodiscard]] inline double scaled_material(const KernelSchema& kernel, double count, double kg)
{
    const double reference = kernel.population().mass_scale_kg();
    if (kernel.legacy_encoding())
        return count * (kg / reference);
    if (!std::isfinite(count) || !std::isfinite(kg))
        throw std::invalid_argument("Nonfinite EQMOM material packet.");
    const double amount = eqmom_coordinate_detail::mass_product_ratio(count, kg, 1., reference);
    if (!std::isfinite(amount) || (amount == 0 && count != 0 && kg != 0))
        throw std::invalid_argument("Unrepresentable EQMOM scaled material packet.");
    return amount;
}

[[nodiscard]] inline bool crossing_mass_balances(const KernelSchema& kernel, const EqmomInterfaceReceipt& receipt)
{
    if (kernel.legacy_encoding())
        return true;
    const auto left = kernel.coordinate(receipt.right_segment - 1);
    const auto right = kernel.coordinate(receipt.right_segment);
    const double mass = receipt.boundary_mass_kg;
    if (left.local_to_physical_mass_kg(1.) != mass || right.local_to_physical_mass_kg(0.) != mass)
        return false;
    const auto& l = receipt.left_incidence;
    const auto& r = receipt.right_incidence;
    if (!std::ranges::all_of(l, [&](double value) { return value == -receipt.net_count; }) ||
        r.front() != receipt.net_count ||
        !std::ranges::all_of(std::span{r}.subspan(1), [](double value) { return value == 0.; }))
        return false;
    const int units = std::max(left.contraction_exponent(l), right.contraction_exponent(r));
    eqmom_coordinate_detail::Sum lhs, rhs;
    for (std::size_t k = 0; k <= left.mass_order(); ++k)
        left.mass_term(k, l[k]).append_to(lhs, units);
    for (std::size_t k = 0; k <= right.mass_order(); ++k)
        right.mass_term(k, r[k]).append_to(rhs, units);
    return detail::binary64::close(-lhs.value(), rhs.value(), 4096 * detail::binary64::epsilon);
}
} // namespace SimpleFluid::Reacting::eqmom_kernel_detail
