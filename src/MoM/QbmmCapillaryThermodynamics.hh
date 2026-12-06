/** @file QbmmCapillaryThermodynamics.hh
 * @brief Local static EOS/Laplace trials for mass-coordinate QBMM populations.
 */
#pragma once

#include "MoM/quadratures/QbmmMoments.hh"
#include "equations/ReactingThermodynamics.hh"

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <string>

namespace SimpleFluid::Reacting
{
enum class QbmmCapillaryEnergyBasis
{
    MechanicalGasInternalEnergy,
    FullInterfacialEnergy
};

/** The mechanical basis uses gas internal energy and carrier-pressure work. */
SIMPLEFLUID_EQUATIONS_EXPORT void validate_qbmm_capillary_energy_basis(QbmmCapillaryEnergyBasis basis);

struct SurfaceTensionPoint
{
    double sigma_N_per_m = 0;
    double d_sigma_dT_N_per_m_K = 0;
};

/** A supplied temperature law at fixed composition. The evaluator must own immutable data and be deterministic.
 * The caller's identity, revision and opaque parameter signature describe custom evaluator semantics.
 */
class SurfaceTensionLaw
{
public:
    using Evaluator = std::function<SurfaceTensionPoint(double)>;

    SIMPLEFLUID_EQUATIONS_EXPORT SurfaceTensionLaw(std::string identity, std::uint64_t revision,
        double minimum_temperature_K, double maximum_temperature_K, bool identically_zero, Evaluator evaluator,
        std::string parameter_signature = {});

    [[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT SurfaceTensionPoint evaluate(double temperature_K) const;

    const std::string identity;
    const std::uint64_t revision;
    const double minimum_temperature_K, maximum_temperature_K;
    const bool identically_zero;
    const std::string parameter_signature;

private:
    friend std::string surface_tension_law_signature(const SurfaceTensionLaw& law);
    const Evaluator d_evaluator;
};

/** Canonical binary encoding of the metadata, including exact floating-point bits for built-in constants. */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT std::string surface_tension_law_signature(const SurfaceTensionLaw& law);

[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT SurfaceTensionLaw make_constant_surface_tension_law(double sigma_N_per_m,
    std::string identity = "constant-surface-tension", std::uint64_t revision = 1, double minimum_temperature_K = 1.0,
    double maximum_temperature_K = 1.e4);

struct QbmmCapillaryBranchOptions
{
    /** Closed internal absolute pressure interval intersected with the EOS bounds and q >= p_l.
     * Without an interval, the clipped EOS range is the search bracket. Supply a connected
     * stable interval for an EOS with a fold in that range. The kernel checks the sampled
     * pressures; branch stability between samples is a property of the supplied closure.
     */
    std::optional<CaloricPressureInterval> internal_pressure_interval;
    std::optional<double> pressure_seed_pa; ///< First trial in the closed interval on the caller's stable branch.
};

/** Geometry, energies and derivatives per bubble at fixed composition and mass. Count is per atom. */
struct QbmmCapillaryNodeState
{
    double count = 0, mass_kg = 0;
    double radius_m = 0, diameter_m = 0, volume_m3 = 0, area_m2 = 0;
    double absolute_pressure_pa = 0, laplace_pressure_pa = 0, stability_margin = 0;
    MixtureThermodynamicPoint point;
    double internal_energy_J = 0, carrier_enthalpy_J = 0;
    double dr_dp_l = 0, dr_dT = 0, dp_a_dp_l = 0, dp_a_dT = 0;
    double dvolume_dp_l = 0, dvolume_dT = 0, darea_dp_l = 0, darea_dT = 0;
    double dinternal_energy_dp_l = 0, dinternal_energy_dT = 0;
    double dcarrier_enthalpy_dp_l = 0, dcarrier_enthalpy_dT = 0;
};

/** All extensive quantities and their derivatives are per cell. Inactive entries are zero. */
struct QbmmCapillaryFamilyState
{
    unsigned active_atoms = 0;
    QbmmCapillaryEnergyBasis energy_basis = QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy;
    double surface_tension_N_per_m = 0, d_surface_tension_dT_N_per_m_K = 0;
    std::array<QbmmCapillaryNodeState, 2> nodes{};
    double total_count = 0, total_mass_kg = 0; ///< Authoritative stocks, recovered by atom sums to inversion tolerance.
    double total_volume_m3 = 0, total_area_m2 = 0, total_internal_energy_J = 0, carrier_enthalpy_J = 0;
    double dtotal_volume_dp_l = 0, dtotal_volume_dT = 0, dtotal_area_dp_l = 0, dtotal_area_dT = 0;
    double dtotal_internal_energy_dp_l = 0, dtotal_internal_energy_dT = 0;
    double dcarrier_enthalpy_dp_l = 0, dcarrier_enthalpy_dT = 0;
    double minimum_stability_margin = 0;
};

/** Solve q = p_l + 2*sigma/r for actual internal EOS pressure q on a stable branch.
 * Returns gas U = m*e(T,q,x) and carrier H = U + p_l*V, with total analytic derivatives.
 * The supplied mole fractions are in EOS catalog order. No state or material inventory is modified.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT QbmmCapillaryNodeState solve_qbmm_capillary_node(
    const MixtureThermodynamics& gas, std::span<const double> mole_fractions, const SurfaceTensionLaw& surface_tension,
    double mass_kg, double count, double temperature_K, double carrier_pressure_pa,
    QbmmCapillaryBranchOptions branch = {},
    QbmmCapillaryEnergyBasis basis = QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy);

/** Derive active atoms from the existing cell inventories and solve each at the supplied carrier pressure.
 * Exact absence returns zero stocks and geometry without evaluating either provider.
 */
[[nodiscard]] SIMPLEFLUID_EQUATIONS_EXPORT QbmmCapillaryFamilyState solve_qbmm_capillary_family(
    const QbmmPopulationSchema& schema, QbmmCellView cell, const MixtureThermodynamics& gas,
    const SurfaceTensionLaw& surface_tension, double temperature_K, double carrier_pressure_pa,
    std::array<QbmmCapillaryBranchOptions, 2> branches = {},
    QbmmCapillaryEnergyBasis basis = QbmmCapillaryEnergyBasis::MechanicalGasInternalEnergy);
} // namespace SimpleFluid::Reacting
