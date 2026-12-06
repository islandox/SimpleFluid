/** @file PhaseThermodynamics.hh
 * @brief Local caloric domains and phase temperature, pressure and radius recovery.
 */
#pragma once

#include "materials/MixtureThermodynamics.hh"
#include "utils/export_helper.hh"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace SimpleFluid::Reacting
{

enum class PhaseThermalMode
{
    Equilibrium,
    SeparatePhaseTemperatures
};

/** All quantities are extensive per cell/parcel. Each population bin gets an independent entry.
 * An empty phase has exactly zero energy and zero temperature; it never receives an invented caloric floor.
 */
struct PhaseThermalState
{
    std::shared_ptr<const MixtureThermodynamics> thermodynamics;
    std::vector<double> moles;
    double absolute_pressure = 0, internal_energy = 0, temperature = 0;
};

struct CaloricPressureInterval
{
    double lower = 0, upper = 0;
};
enum class CaloricDomainKnowledge
{
    CertifiedConnected,
    CertifiedEmpty,
    Unresolved
};
struct CaloricPressureDomain
{
    CaloricDomainKnowledge knowledge = CaloricDomainKnowledge::Unresolved;
    /** CertifiedConnected describes the entire connected feasible set in the query bounds.
     * For Unresolved, an optional interval is only a supplied bounded search bracket;
     * failure inside it does not prove that another physical branch is absent.
     */
    std::optional<CaloricPressureInterval> interval;
};
struct CaloricPressureQuery
{
    std::span<const PhaseThermalState> phases; ///< Actual transported+source inventories, before solver p*dV.
    std::span<const double> advected_volumes;
    std::span<const double> pressure_offsets; ///< p_phase = p0 + offset; no temperature/radius-dependent offsets.
    CaloricPressureInterval pressure;
    PhaseThermalMode mode = PhaseThermalMode::Equilibrium;
};
struct CaloricPressureMargins
{
    std::vector<long double> lower, upper; ///< U_packet+p_phase*Vadv-H(Tmin), H(Tmax)-U_packet-p_phase*Vadv.
};
/** Pure local query. EOS/derivative/provider errors propagate; no exception is a search signal here. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT CaloricPressureMargins evaluate_caloric_pressure_margins(
    const CaloricPressureQuery& query, double reference_pressure);
/** Exact affine feasibility only for explicitly pressure-independent enthalpy EOS.
 * Common-T mode sums physical phases once at the common T bounds. Other EOS return Unresolved.
 */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT CaloricPressureDomain exact_caloric_pressure_domain(
    const CaloricPressureQuery& query);
struct CaloricPressureDomainProvider
{
    const std::string identity;
    const std::uint64_t revision;
    /** MPI-free, immutable and deterministic; receives the whole local physical phase group. */
    const std::function<CaloricPressureDomain(const CaloricPressureQuery&)> evaluate;
};
class SIMPLEFLUID_SOLVERS_EXPORT CaloricDomainUnresolved : public std::domain_error
{
public:
    using std::domain_error::domain_error;
};

struct PhaseThermalRecovery
{
    std::vector<PhaseThermalState> phases;
    std::vector<double> volumes;
    double total_internal_energy = 0, total_volume = 0;
    double volume_pressure_susceptibility = 0; ///< d(sum V)/dp at fixed moles and total/individual U.
};

/** Bounded inversion; throws without changing input on invalid states or unreachable energy.
 * Equilibrium consumes total_internal_energy; SeparatePhaseTemperatures requires it to equal sum phase U.
 * Chemical heat must not be added when already included in species caloric references.
 */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT PhaseThermalRecovery recover_phase_temperatures(
    std::span<const PhaseThermalState> phases, double total_internal_energy,
    PhaseThermalMode mode = PhaseThermalMode::Equilibrium);

struct PhasePressureRecovery
{
    double reference_pressure = 0; ///< Absolute pressure of entry zero; other phase pressure offsets retained.
    PhaseThermalRecovery thermal;
};
/** Bounded stable-branch p(V,U,n) inversion with a common pressure increment across phases.
 * Phase pressure offsets (e.g. supplied capillary jumps) stay fixed for this local inversion.
 * Geometry-dependent bubble pressure/radius coupling requires an outer coupled solve.
 */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT PhasePressureRecovery solve_phase_pressure(
    std::span<const PhaseThermalState> phases, double total_internal_energy, double target_volume,
    double minimum_reference_pressure, double maximum_reference_pressure,
    PhaseThermalMode mode = PhaseThermalMode::Equilibrium);

struct BubbleThermodynamicState
{
    double radius = 0, volume = 0, absolute_pressure = 0;
    MixtureThermodynamicPoint properties;
};
/** Inverts N*4*pi*r^3/3 = mass/rho(T,p_l+2*sigma/r,x); no ideal-gas shortcut. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_EXPORT BubbleThermodynamicState solve_bubble_radius(const MixtureThermodynamics& gas,
    std::span<const double> moles, double temperature, double liquid_pressure, double surface_tension,
    double bubble_number, double minimum_radius, double maximum_radius);

} // namespace SimpleFluid::Reacting
