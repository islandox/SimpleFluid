/**
 * @file PlanarFreeSurfaceClosure.hh
 * @brief Physical inputs, vessel geometry and headspace laws for a planar free surface.
 */
#pragma once

#include "dataclass/Database.hh"
#include "dataclass/typedefs.hh"
#include "geometry/MeshQuality.hh"
#include "utils/CompensatedSum.hh"
#include "utils/export_helper.hh"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace SimpleFluid
{
namespace Reacting::reacting_surface_detail
{
class SIMPLEFLUID_SOLVERS_LOCAL ReactingVentedSurface;
}

/** Action taken when a requested height or volume is outside the vessel map. */
enum class FreeSurfaceRangePolicy
{
    Error,
    ClampAndReport
};

/** Runtime free-surface selection. */
enum class FreeSurfaceMode
{
    Fixed,
    PlanarVolumeBudget,
    PlanarALE
};

/** Vessel-profile representation. */
enum class VesselVolumeMapMode
{
    ConstantArea,
    Tabulated
};

/** Liquid-material volume representation. */
enum class LiquidVolumeMode
{
    GlobalConstantMass,
    CellMassInventory
};

/** Headspace boundary condition. */
enum class HeadspaceMode
{
    Vented,
    Closed
};

/** Policy used to obtain the lumped headspace temperature. */
enum class HeadspaceTemperatureMode
{
    Fixed,
    Prescribed,
    BulkLiquid,
    External ///< Supplied by the typed thermal participant in solver-integrated ALE.
};

/**
 * Result of a vessel-map range check.
 *
 * `underflow` and `overflow` use the units of `requested`; the evaluated
 * `value` uses the units of the requested map result.
 */
struct VesselRangeEvaluation
{
    real_t requested = 0.0;
    real_t accepted = 0.0;
    real_t value = 0.0;
    real_t underflow = 0.0;
    real_t overflow = 0.0;

    [[nodiscard]] bool clamped() const noexcept { return underflow > 0.0 || overflow > 0.0; }
};

/** Monotone vessel volume/height relation used by the planar closure. */
class SIMPLEFLUID_EQUATIONS_EXPORT VesselVolumeMap
{
public:
    explicit VesselVolumeMap(FreeSurfaceRangePolicy range_policy = FreeSurfaceRangePolicy::Error) noexcept;
    virtual ~VesselVolumeMap() = default;

    [[nodiscard]] virtual real_t bottomElevation() const noexcept = 0;
    [[nodiscard]] virtual real_t topElevation() const noexcept = 0;
    [[nodiscard]] virtual real_t totalUsableVolume() const noexcept = 0;

    /** Evaluate volume below a height and retain an explicit clamp report. */
    [[nodiscard]] VesselRangeEvaluation evaluateVolumeBelow(real_t height) const;

    /** Evaluate level for a volume and retain an explicit clamp report. */
    [[nodiscard]] VesselRangeEvaluation evaluateLevelForVolume(real_t volume) const;

    [[nodiscard]] real_t volumeBelow(real_t height) const;
    [[nodiscard]] real_t areaAt(real_t height) const;
    [[nodiscard]] real_t levelForVolume(real_t volume) const;
    [[nodiscard]] FreeSurfaceRangePolicy rangePolicy() const noexcept;

    /** Last scalar/evaluation range event; inspect this for clampAndReport. */
    [[nodiscard]] const VesselRangeEvaluation& lastRangeEvaluation() const noexcept;

protected:
    [[nodiscard]] virtual real_t volumeBelowInRange(real_t height) const = 0;
    [[nodiscard]] virtual real_t areaAtInRange(real_t height) const = 0;
    [[nodiscard]] virtual real_t levelForVolumeInRange(real_t volume) const = 0;

private:
    [[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL VesselRangeEvaluation boundAndEvaluate(
        real_t requested, real_t lower, real_t upper,
        std::string_view quantity, const std::function<real_t(real_t)>& evaluator) const;

    FreeSurfaceRangePolicy d_range_policy;
    mutable VesselRangeEvaluation d_last_range_evaluation;
};

/** Analytic cylindrical/prismatic volume map. */
class SIMPLEFLUID_EQUATIONS_EXPORT ConstantAreaVesselVolumeMap final : public VesselVolumeMap
{
public:
    ConstantAreaVesselVolumeMap(real_t bottom_elevation, real_t top_elevation, real_t cross_section_area,
        FreeSurfaceRangePolicy range_policy = FreeSurfaceRangePolicy::Error);

    [[nodiscard]] real_t bottomElevation() const noexcept override;
    [[nodiscard]] real_t topElevation() const noexcept override;
    [[nodiscard]] real_t totalUsableVolume() const noexcept override;

protected:
    [[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL real_t volumeBelowInRange(real_t height) const override;
    [[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL real_t areaAtInRange(real_t height) const override;
    [[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL real_t levelForVolumeInRange(real_t volume) const override;

private:
    real_t d_bottom_elevation;
    real_t d_top_elevation;
    real_t d_cross_section_area;
};

/** Piecewise-linear monotone vessel map for general profiles. */
class SIMPLEFLUID_EQUATIONS_EXPORT TabulatedVesselVolumeMap final : public VesselVolumeMap
{
public:
    TabulatedVesselVolumeMap(
        ArrReal heights, ArrReal volumes, FreeSurfaceRangePolicy range_policy = FreeSurfaceRangePolicy::Error);

    [[nodiscard]] real_t bottomElevation() const noexcept override;
    [[nodiscard]] real_t topElevation() const noexcept override;
    [[nodiscard]] real_t totalUsableVolume() const noexcept override;

protected:
    [[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL real_t volumeBelowInRange(real_t height) const override;
    [[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL real_t areaAtInRange(real_t height) const override;
    [[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL real_t levelForVolumeInRange(real_t volume) const override;

private:
    [[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL size_t heightSegment(real_t height) const;
    [[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL size_t volumeSegment(real_t volume) const;

    ArrReal d_heights;
    ArrReal d_volumes;
};

/** Vessel configuration; all dimensional values use SI units. */
struct FreeSurfaceVesselOptions
{
    VesselVolumeMapMode mode = VesselVolumeMapMode::ConstantArea;
    real_t bottom_elevation = 0.0;                                           ///< [m]
    real_t top_elevation = 0.0;                                              ///< [m]
    real_t cross_section_area = 0.0;                                         ///< [m^2]
    real_t total_internal_volume = std::numeric_limits<real_t>::quiet_NaN(); ///< [m^3]
    ArrReal height_table;                                                    ///< [m]
    ArrReal volume_table;                                                    ///< [m^3]
};

/** Runtime liquid-mass inventory configuration. */
struct LiquidMassInventoryOptions
{
    LiquidVolumeMode mode = LiquidVolumeMode::GlobalConstantMass;
    std::optional<real_t> initial_liquid_mass; ///< [kg]
    FreeSurfaceRangePolicy depletion_policy = FreeSurfaceRangePolicy::Error;
};

/** Lumped headspace configuration in SI units.
 * gas_constant/compressibility_factor apply only to the explicitly retained ideal reference closure;
 * a supplied mixture closure owns its EOS and actual catalog species.
 */
struct HeadspaceOptions
{
    HeadspaceMode mode = HeadspaceMode::Vented;
    HeadspaceTemperatureMode temperature_mode = HeadspaceTemperatureMode::Fixed;
    real_t ambient_pressure = 101325.0;     ///< [Pa absolute]
    real_t initial_pressure = 101325.0;     ///< [Pa absolute]
    real_t initial_temperature = 293.15;    ///< [K]
    real_t gas_constant = 8.31446261815324; ///< [J/(mol K)]
    real_t compressibility_factor = 1.0;
    real_t total_internal_volume = std::numeric_limits<real_t>::quiet_NaN(); ///< [m^3]
    std::map<std::string, real_t> initial_moles;                             ///< [mol/species]
    bool infer_initial_moles = true;
    ArrReal prescribed_temperature_times;  ///< [s]
    ArrReal prescribed_temperature_values; ///< [K]
};

/** Safeguards for the closed pressure/level solve. */
struct FreeSurfaceCouplingOptions
{
    int maximum_correctors = 100;
    real_t absolute_tolerance = 1.0e-8; ///< Pressure residual [Pa].
    real_t relative_tolerance = 1.0e-10;
    real_t relaxation = 1.0;
    real_t minimum_absolute_pressure = 1.0;     ///< [Pa absolute]
    real_t maximum_absolute_pressure = 1.0e9;   ///< [Pa absolute]
    real_t volume_absolute_tolerance = 1.0e-12; ///< [m^3]
    real_t volume_relative_tolerance = 1.0e-10;
    real_t gas_absolute_tolerance = 1.0e-12; ///< [mol/species]
    real_t gas_relative_tolerance = 1.0e-10;
};

/** Solver-integrated planar-ALE controls; all dimensional values use SI units. */
struct FreeSurfaceALEOptions
{
    /** Name of the planar moving liquid/headspace boundary batch. */
    std::string top_boundary;
    /** Elevation below which mesh points remain fixed [m]. */
    std::optional<real_t> deformation_start_elevation;
    /** Maximum accepted-to-trial surface displacement [m]. */
    std::optional<real_t> maximum_level_change;
    real_t gcl_absolute_tolerance = 1.0e-12; ///< [m^3/s]
    real_t gcl_relative_tolerance = 1.0e-10;
    int maximum_correctors = 12;
    /** Derive the level tolerance from the pool/mesh volume tolerance divided by top area. */
    bool level_tolerance_from_volume = false;
    real_t level_absolute_tolerance = 1.0e-10; ///< [m]
    real_t level_relative_tolerance = 1.0e-10;
    real_t relaxation = 0.5; ///< Fixed relaxation, also used for safeguarded Aitken fallback.
    bool aitken = false; ///< Accelerate only the continuity-target iteration.
    real_t initial_relaxation = 1.0;
    real_t minimum_relaxation = 0.1;
    real_t maximum_relaxation = 1.0;
    MeshQualityLimits quality_limits;
};

/** Complete fixed-grid or solver-integrated planar free-surface configuration. */
struct FreeSurfaceOptions
{
    bool enabled = false;
    FreeSurfaceMode mode = FreeSurfaceMode::Fixed;
    Dimension gravity_axis = Dimension::Z;
    real_t validity_warning_relative_level_change = 0.05;
    FreeSurfaceRangePolicy range_policy = FreeSurfaceRangePolicy::Error;
    std::optional<real_t> initial_liquid_volume; ///< [m^3]
    std::optional<real_t> initial_clear_level;   ///< [m]
    FreeSurfaceVesselOptions vessel;
    LiquidMassInventoryOptions liquid_mass;
    HeadspaceOptions headspace;
    FreeSurfaceCouplingOptions coupling;
    FreeSurfaceALEOptions ale;
};

/** Parse and validate flat `free_surface_*` Database keys. */
SIMPLEFLUID_EQUATIONS_EXPORT FreeSurfaceOptions free_surface_options_from_database(const Database& database);

/** Validate programmatically assembled free-surface options. */
SIMPLEFLUID_EQUATIONS_EXPORT void validate_free_surface_options(const FreeSurfaceOptions& options);

/** Construct the configured volume map. */
SIMPLEFLUID_EQUATIONS_EXPORT std::shared_ptr<const VesselVolumeMap> make_vessel_volume_map(
    const FreeSurfaceOptions& options);

/** Return configured initial liquid volume, converting clear level if set. */
SIMPLEFLUID_EQUATIONS_EXPORT std::optional<real_t> configured_initial_liquid_volume(const FreeSurfaceOptions& options);

/** Linearly interpolate a validated prescribed headspace history [K]. */
SIMPLEFLUID_EQUATIONS_EXPORT real_t prescribed_headspace_temperature(const HeadspaceOptions& options, real_t time);

using GasMolesBySpecies = std::map<std::string, real_t>;
using GasMolesByPopulation = std::map<std::string, GasMolesBySpecies>;
using GasMoleSums = std::map<std::string, detail::CompensatedSum<long double>>;

/** Immutable supplied closure identity. Zero fingerprint identifies the retained
 * uncatalogued reference closure; a typed closed coupling requires nonzero catalog
 * fingerprint, explicit law identity/revision, and finite increasing EOS bounds.
 */
struct HeadspaceMetadata
{
    std::uint64_t catalog_fingerprint = 0;
    std::string provider_identity;
    std::uint64_t provider_revision = 0;
    std::array<real_t, 4> validity_bounds{}; ///< Tmin,Tmax,pmin,pmax.
    bool prescribed_temperature_only = true;
    bool operator==(const HeadspaceMetadata&) const = default;
};

/** Prospective or accepted lumped headspace state. */
struct HeadspaceState
{
    real_t pressure = 0.0;    ///< [Pa absolute]
    real_t volume = 0.0;      ///< [m^3]
    real_t temperature = 0.0; ///< [K]
    real_t total_moles = 0.0; ///< [mol]
};

/** Runtime-selectable owner of escaped gas and headspace thermodynamics. */
class SIMPLEFLUID_EQUATIONS_EXPORT HeadspaceModel
{
public:
    explicit HeadspaceModel(HeadspaceOptions options);
    explicit HeadspaceModel(HeadspaceOptions options, HeadspaceMetadata metadata);
    virtual ~HeadspaceModel() = default;

    [[nodiscard]] virtual std::unique_ptr<HeadspaceModel> clone() const = 0;
    [[nodiscard]] virtual HeadspaceMode mode() const noexcept = 0;
    virtual void initialize(real_t pool_volume, real_t supplied_temperature) = 0;
    [[nodiscard]] virtual HeadspaceState trialState(
        real_t pool_volume, real_t supplied_temperature, const GasMolesBySpecies& escaped_moles) const = 0;
    virtual void commit(const HeadspaceState& state, const GasMolesBySpecies& escaped_moles) = 0;

    [[nodiscard]] const HeadspaceOptions& options() const noexcept;
    [[nodiscard]] const HeadspaceMetadata& metadata() const noexcept;
    [[nodiscard]] const HeadspaceState& state() const noexcept;
    [[nodiscard]] virtual const GasMolesBySpecies& headspaceMoles() const noexcept = 0;
    [[nodiscard]] virtual const GasMolesBySpecies& ventedMoles() const noexcept = 0;

protected:
    [[nodiscard]] real_t temperature(real_t supplied_temperature) const;
    [[nodiscard]] real_t availableVolume(real_t pool_volume) const;
    void setState(HeadspaceState state) noexcept;

    HeadspaceOptions d_options;
    const HeadspaceMetadata d_metadata;
    HeadspaceState d_state;
};

/** Constant-pressure vent whose escaped species inventory remains auditable. */
class SIMPLEFLUID_EQUATIONS_EXPORT VentedHeadspaceModel final : public HeadspaceModel
{
public:
    explicit VentedHeadspaceModel(HeadspaceOptions options);
    [[nodiscard]] std::unique_ptr<HeadspaceModel> clone() const override;
    [[nodiscard]] HeadspaceMode mode() const noexcept override;
    void initialize(real_t pool_volume, real_t supplied_temperature) override;
    [[nodiscard]] HeadspaceState trialState(
        real_t pool_volume, real_t supplied_temperature, const GasMolesBySpecies& escaped_moles) const override;
    void commit(const HeadspaceState& state, const GasMolesBySpecies& escaped_moles) override;
    [[nodiscard]] const GasMolesBySpecies& headspaceMoles() const noexcept override;
    [[nodiscard]] const GasMolesBySpecies& ventedMoles() const noexcept override;

private:
    friend class Reacting::reacting_surface_detail::ReactingVentedSurface;
    GasMolesBySpecies d_empty_headspace;
    GasMolesBySpecies d_vented_moles;
    GasMoleSums d_vented_sums;
};

/** Closed lumped ideal-gas headspace. */
class SIMPLEFLUID_EQUATIONS_EXPORT ClosedIdealGasHeadspaceModel final : public HeadspaceModel
{
public:
    explicit ClosedIdealGasHeadspaceModel(HeadspaceOptions options);
    [[nodiscard]] std::unique_ptr<HeadspaceModel> clone() const override;
    [[nodiscard]] HeadspaceMode mode() const noexcept override;
    void initialize(real_t pool_volume, real_t supplied_temperature) override;
    [[nodiscard]] HeadspaceState trialState(
        real_t pool_volume, real_t supplied_temperature, const GasMolesBySpecies& escaped_moles) const override;
    void commit(const HeadspaceState& state, const GasMolesBySpecies& escaped_moles) override;
    [[nodiscard]] const GasMolesBySpecies& headspaceMoles() const noexcept override;
    [[nodiscard]] const GasMolesBySpecies& ventedMoles() const noexcept override;

private:
    GasMolesBySpecies d_headspace_moles;
    GasMolesBySpecies d_empty_vent;
};

/** Construct a vented or closed headspace from validated options. */
SIMPLEFLUID_EQUATIONS_EXPORT std::unique_ptr<HeadspaceModel> make_headspace_model(const FreeSurfaceOptions& options);

/** Externally owned current gas inventories and exact escaped transfer. */
struct FreeSurfaceGasInventory
{
    GasMolesBySpecies initial_moles;
    GasMolesBySpecies generated_moles; ///< Cumulative gross gas-subset production [mol].
    GasMolesBySpecies consumed_moles;  ///< Cumulative gross gas-subset consumption [mol].
    /** Authoritative signed cumulative gas-subset source, formed directly from
     * accepted event signs before gross report narrowing. If absent, retain the
     * reference equation generated_moles-consumed_moles.
     */
    std::optional<GasMolesBySpecies> net_source_moles;
    GasMolesBySpecies dissolved_moles;
    GasMolesBySpecies submerged_moles;
    GasMolesByPopulation submerged_population_moles;
    /** Exact per-step submerged decrement, transferred once [mol]. */
    GasMolesBySpecies escaped_moles_this_step;
    GasMolesBySpecies other_sink_moles; ///< Cumulative documented sinks [mol].
};

/** Immutable-by-value state snapshot for reporting and tests. */
struct FreeSurfaceDiagnostics
{
    real_t time = 0.0;                       ///< Accepted physical time [s]
    real_t time_step = 0.0;                  ///< Accepted step size [s]
    real_t liquid_volume = 0.0;              ///< [m^3]
    real_t submerged_bubble_volume = 0.0;    ///< [m^3]
    real_t pool_volume = 0.0;                ///< [m^3]
    real_t old_clear_level = 0.0;            ///< [m]
    real_t clear_level = 0.0;                ///< [m]
    real_t old_pool_level = 0.0;             ///< [m]
    real_t pool_level = 0.0;                 ///< [m]
    real_t clear_level_rate = 0.0;           ///< [m/s]
    real_t pool_level_rate = 0.0;            ///< [m/s]
    real_t surface_area = 0.0;               ///< [m^2]
    real_t overflow_volume = 0.0;            ///< [m^3]
    real_t dryout_deficit = 0.0;             ///< [m^3]
    real_t configured_level_underflow = 0.0; ///< [m]
    real_t configured_level_overflow = 0.0;  ///< [m]
    real_t volume_closure_residual = 0.0;    ///< [m^3]
    real_t normalized_volume_closure_residual = 0.0;
    HeadspaceState headspace;
    int nonlinear_iterations = 0;
    real_t nonlinear_residual = 0.0; ///< [Pa]
    real_t relative_level_change = 0.0;
    bool validity_warning = false;
    GasMolesBySpecies generated_gas_moles;
    GasMolesBySpecies consumed_gas_moles;
    std::optional<GasMolesBySpecies> net_source_gas_moles;
    GasMolesBySpecies dissolved_gas_moles;
    GasMolesBySpecies submerged_gas_moles;
    GasMolesByPopulation submerged_population_gas_moles;
    GasMolesBySpecies escaped_gas_moles_this_step;
    GasMolesBySpecies other_sink_gas_moles;
    GasMolesBySpecies headspace_gas_moles;
    GasMolesBySpecies vented_gas_moles;
    GasMolesBySpecies gas_closure_by_species;
    GasMolesBySpecies normalized_gas_closure_by_species;
    real_t gas_closure_residual = 0.0; ///< [mol]
    real_t normalized_gas_closure_residual = 0.0;
};

/** Callback inputs for one accepted free-surface inventory update. */
struct FreeSurfaceUpdate
{
    using VolumeAtPressure = std::function<real_t(real_t)>;

    VolumeAtPressure liquid_volume_at_pressure;
    VolumeAtPressure bubble_volume_at_pressure;
    FreeSurfaceGasInventory gas;
    /** Lowest absolute pressure for which every coupled callback is valid. */
    real_t minimum_valid_absolute_pressure = 0.0; ///< [Pa absolute]
    /** Volume-equivalent unmet liquid demand supplied by the inventory. */
    real_t liquid_volume_deficit = 0.0; ///< [m^3]
    real_t headspace_temperature = std::numeric_limits<real_t>::quiet_NaN();
    real_t time = 0.0;      ///< Accepted physical time [s]
    real_t time_step = 0.0; ///< Accepted step size [s]
};

namespace detail::planar_free_surface
{

struct Trial
{
    real_t liquid_volume = 0.0;
    real_t bubble_volume = 0.0;
    real_t dryout_deficit = 0.0;
    HeadspaceState headspace;
    int iterations = 0;
    real_t residual = 0.0;
};

// The solver supplies the evaluations so distributed callbacks and their
// failure fences retain the same ordering as the pressure iteration.
using VolumeEvaluation =
    std::function<real_t(const FreeSurfaceUpdate::VolumeAtPressure&, real_t, const char*, bool)>;
using HeadspaceEvaluation = std::function<HeadspaceState(std::string_view, real_t)>;

SIMPLEFLUID_EQUATIONS_LOCAL void validate_coupling_options(const FreeSurfaceCouplingOptions& coupling);
SIMPLEFLUID_EQUATIONS_LOCAL void validate_update(const FreeSurfaceUpdate& update, bool initializing,
    const GasMolesBySpecies& initial_gas_moles);

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL real_t sum_moles(const GasMolesBySpecies& moles);
SIMPLEFLUID_EQUATIONS_LOCAL void add_moles(GasMolesBySpecies& destination, const GasMolesBySpecies& source);
SIMPLEFLUID_EQUATIONS_LOCAL void add_compensated_moles(
    GasMolesBySpecies& values, GasMoleSums& sums, const GasMolesBySpecies& events);

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL Trial evaluate_vented(const VesselVolumeMap& volume_map,
    const HeadspaceModel& headspace, const FreeSurfaceUpdate& update, const VolumeEvaluation& evaluate_volume,
    const HeadspaceEvaluation& evaluate_headspace);
[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL Trial evaluate_closed_trial(const VesselVolumeMap& volume_map,
    const HeadspaceModel& headspace, const FreeSurfaceUpdate& update, real_t pressure,
    const VolumeEvaluation& evaluate_volume, const HeadspaceEvaluation& evaluate_headspace);

struct DiagnosticsContext
{
    const VesselVolumeMap& volume_map;
    const HeadspaceModel& headspace;
    const FreeSurfaceCouplingOptions& coupling;
    const FreeSurfaceDiagnostics& accepted;
    const GasMolesBySpecies& initial_gas_moles;
    real_t initial_pool_level;
    real_t validity_warning_relative_level_change;
    real_t configured_level_underflow;
    real_t configured_level_overflow;
};

[[nodiscard]] SIMPLEFLUID_EQUATIONS_LOCAL FreeSurfaceDiagnostics make_diagnostics(
    const Trial& closure, const FreeSurfaceUpdate& update, bool initializing, const DiagnosticsContext& context);

} // namespace detail::planar_free_surface
} // namespace SimpleFluid
