/** @file EqmomCapillaryThermodynamics.hh
 * @brief Local mechanical capillary geometry and common-temperature pressure trials.
 */
#pragma once

#include "MoM/quadratures/EqmomQuadrature.hh"
#include "MoM/QbmmCapillaryThermodynamics.hh"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting
{
/** Caller certificates cover the continuous measure and associated integrals. Individual quadrature points always
 * require a stable capillary root inside the actual EOS and branch pressure bounds.
 */
struct EqmomCapillaryDomainPolicy
{
    bool small_size_continuation_certified = false;
    bool unbounded_tail_certified = false;
};

struct EqmomCapillaryPointState
{
    EqmomSecondaryPoint sample;
    QbmmCapillaryNodeState node;
};

/** Physical support and finite quadrature extrema describe distinct properties of an occupied segment. */
struct EqmomCapillarySegmentState
{
    bool occupied = false, continuous = false;
    std::size_t sample_offset = 0, sample_count = 0;
    double support_lower_mass_kg = 0, support_upper_mass_kg = 0;
    double minimum_sample_mass_kg = 0, maximum_sample_mass_kg = 0;
    double total_count = 0, total_mass_kg = 0;
    double total_volume_m3 = 0, total_area_m2 = 0, total_internal_energy_J = 0, carrier_enthalpy_J = 0;
    double dtotal_volume_dp_l = 0, dtotal_volume_dT = 0, dtotal_area_dp_l = 0, dtotal_area_dT = 0;
    double dtotal_internal_energy_dp_l = 0, dtotal_internal_energy_dT = 0;
    double dcarrier_enthalpy_dp_l = 0, dcarrier_enthalpy_dT = 0;
    double minimum_stability_margin = 0;
};

struct EqmomCapillaryFamilyState : EqmomCapillarySegmentState
{
    QbmmCapillaryEnergyBasis energy_basis = QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy;
    double surface_tension_N_per_m = 0, d_surface_tension_dT_N_per_m_K = 0;
    std::uint64_t schema_fingerprint = 0;
    std::vector<EqmomCapillaryPointState> points; ///< Same indexing as the frozen rule.
    std::vector<EqmomCapillarySegmentState> segments;

    [[nodiscard]] std::span<const EqmomCapillaryPointState> segment_points(std::size_t i) const
    {
        const auto& segment = segments.at(i);
        return std::span(points).subspan(segment.sample_offset, segment.sample_count);
    }
};

/** Equivalent-sphere observables. Densities are per supplied cell volume; extrema use occupied samples. */
struct EqmomCapillaryGeometry
{
    bool absent = true;
    double number_density = 0, mass_kg = 0, area_density = 0, d32 = 0;
    double min_quadrature_diameter_m = 0, max_quadrature_diameter_m = 0;
    double support_min_mass_kg = 0, support_max_mass_kg = 0;
    double laplace_pressure_min_pa = 0, laplace_pressure_max_pa = 0;
};

struct EqmomCapillaryGeometryView : EqmomCapillaryGeometry
{
    std::vector<EqmomCapillaryGeometry> segments;
};

[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT EqmomCapillaryGeometryView eqmom_capillary_geometry(
    const EqmomPopulationSchema& schema, const EqmomCapillaryFamilyState& family, double cell_volume_m3);

/** Validate the native inventory and frozen rule, then recover geometry and caloric response on its samples. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT EqmomCapillaryFamilyState solve_eqmom_capillary_family(
    const EqmomPopulationSchema& schema, double number, std::span<const double> species_moles,
    const EqmomExpandedMoments& moments, const EqmomQuadratureRule& rule, const MixtureThermodynamics& gas,
    const SurfaceTensionLaw& surface_tension, double temperature_K, double carrier_pressure_pa,
    QbmmCapillaryBranchOptions branch = {}, EqmomCapillaryDomainPolicy domain = {},
    QbmmCapillaryEnergyBasis basis = QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy);

struct EqmomEnergySource
{
    double energy_J = 0, denergy_dp_l = 0, denergy_dT = 0;
};

struct EqmomCapillaryEquilibriumInput
{
    const EqmomPopulationSchema& schema;
    double number;
    std::span<const double> species_moles;
    const EqmomExpandedMoments& moments;
    const EqmomQuadratureRule& rule;
    const MixtureThermodynamics& gas;
    const SurfaceTensionLaw& surface_tension;
    std::span<const PhaseThermalState> other_phases;
    double advected_energy_J, work_volume_m3;
    std::function<EqmomEnergySource(double temperature_K, double carrier_pressure_pa)> source = {};
    QbmmCapillaryBranchOptions branch = {};
    EqmomCapillaryDomainPolicy domain = {};
    QbmmCapillaryEnergyBasis basis = QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy;
    std::optional<std::pair<double, double>> temperature_bracket_K = {};
    std::optional<double> temperature_seed_K = {};
};

struct EqmomCapillaryEquilibriumState
{
    double temperature_K = 0, dtemperature_dp_l = 0, compressibility_m3_per_Pa = 0;
    EqmomCapillaryFamilyState family;
    std::vector<PhaseThermalState> phases; ///< Other phases in input order.
    std::vector<double> phase_volumes_m3;
    double total_internal_energy_J = 0, total_volume_m3 = 0;
    double dtotal_internal_energy_dp_l = 0, dtotal_internal_energy_dT = 0;
    double dtotal_volume_dp_l = 0, dtotal_volume_dT = 0;
    double energy_residual_J = 0, dresidual_dp_l = 0, dresidual_dT = 0;
};

/** Solve the bounded common-temperature energy/work equation and its pressure tangent at frozen stocks and samples. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT EqmomCapillaryEquilibriumState solve_eqmom_capillary_equilibrium(
    const EqmomCapillaryEquilibriumInput& input, double carrier_pressure_pa);

} // namespace SimpleFluid::Reacting
