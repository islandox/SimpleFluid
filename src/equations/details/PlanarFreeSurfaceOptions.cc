/**
 * @file PlanarFreeSurfaceOptions.cc
 * @brief Database parsing and setup validation for planar free surfaces.
 */
#include "dataclass/DatabaseOptionReader.hh"
#include "equations/PlanarFreeSurfaceClosure.hh"
#include "equations/details/PlanarFreeSurfaceInternal.hh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace SimpleFluid
{
namespace detail::planar_free_surface
{
void validate_coupling_options(const FreeSurfaceCouplingOptions& coupling)
{
    if (coupling.maximum_correctors <= 0)
    {
        throw std::invalid_argument("free_surface_coupling_max_correctors must be positive.");
    }
    if (!std::isfinite(coupling.absolute_tolerance) || coupling.absolute_tolerance <= 0.0 ||
        !std::isfinite(coupling.relative_tolerance) || coupling.relative_tolerance < 0.0)
    {
        throw std::invalid_argument("Free-surface coupling tolerances must be finite; the absolute tolerance must be "
                                    "positive and the relative tolerance non-negative.");
    }
    if (!std::isfinite(coupling.relaxation) || coupling.relaxation <= 0.0 || coupling.relaxation > 1.0)
    {
        throw std::invalid_argument("free_surface_coupling_relaxation must be in (0, 1].");
    }
    if (!finite_positive(coupling.minimum_absolute_pressure) || !finite_positive(coupling.maximum_absolute_pressure) ||
        coupling.minimum_absolute_pressure >= coupling.maximum_absolute_pressure)
    {
        throw std::invalid_argument(
            "Free-surface absolute-pressure bounds must be finite, positive, and strictly increasing.");
    }
    if (!std::isfinite(coupling.volume_absolute_tolerance) || coupling.volume_absolute_tolerance < 0.0 ||
        !std::isfinite(coupling.volume_relative_tolerance) || coupling.volume_relative_tolerance < 0.0 ||
        !std::isfinite(coupling.gas_absolute_tolerance) || coupling.gas_absolute_tolerance < 0.0 ||
        !std::isfinite(coupling.gas_relative_tolerance) || coupling.gas_relative_tolerance < 0.0)
    {
        throw std::invalid_argument("Free-surface volume and gas closure tolerances must be finite and non-negative.");
    }
}
} // namespace detail::planar_free_surface

namespace
{
using detail::planar_free_surface::finite_positive;
using detail::planar_free_surface::validate_coupling_options;
using detail::planar_free_surface::validate_headspace_options;

[[nodiscard]] FreeSurfaceRangePolicy parse_range_policy(const std::string& value)
{
    if (value == "error")
    {
        return FreeSurfaceRangePolicy::Error;
    }
    if (value == "clampAndReport")
    {
        return FreeSurfaceRangePolicy::ClampAndReport;
    }
    throw std::invalid_argument("free_surface_overflow_policy must be 'error' or 'clampAndReport'.");
}

[[nodiscard]] FreeSurfaceMode parse_free_surface_mode(const std::string& value)
{
    if (value == "fixed")
    {
        return FreeSurfaceMode::Fixed;
    }
    if (value == "planarVolumeBudget")
    {
        return FreeSurfaceMode::PlanarVolumeBudget;
    }
    if (value == "planarALE")
    {
        return FreeSurfaceMode::PlanarALE;
    }
    throw std::invalid_argument("free_surface_model must be 'fixed', 'planarVolumeBudget', or 'planarALE'.");
}

[[nodiscard]] VesselVolumeMapMode parse_vessel_mode(const std::string& value)
{
    if (value == "constantArea")
    {
        return VesselVolumeMapMode::ConstantArea;
    }
    if (value == "tabulated")
    {
        return VesselVolumeMapMode::Tabulated;
    }
    throw std::invalid_argument("free_surface_vessel_model must be 'constantArea' or 'tabulated'.");
}

[[nodiscard]] LiquidVolumeMode parse_liquid_volume_mode(const std::string& value)
{
    if (value == "globalConstantMass")
    {
        return LiquidVolumeMode::GlobalConstantMass;
    }
    if (value == "cellMassInventory")
    {
        return LiquidVolumeMode::CellMassInventory;
    }
    throw std::invalid_argument(
        "free_surface_liquid_volume_model must be 'globalConstantMass' or 'cellMassInventory'.");
}

[[nodiscard]] HeadspaceMode parse_headspace_mode(const std::string& value)
{
    if (value == "vented")
    {
        return HeadspaceMode::Vented;
    }
    if (value == "closed")
    {
        return HeadspaceMode::Closed;
    }
    if (value == "restrictedVent")
    {
        throw std::invalid_argument("free_surface_headspace_model 'restrictedVent' is reserved but not implemented "
                                    "because no validated vent law is available.");
    }
    throw std::invalid_argument("free_surface_headspace_model must be 'vented' or 'closed'.");
}

[[nodiscard]] HeadspaceTemperatureMode parse_temperature_mode(const std::string& value)
{
    if (value == "fixed")
    {
        return HeadspaceTemperatureMode::Fixed;
    }
    if (value == "prescribed")
    {
        return HeadspaceTemperatureMode::Prescribed;
    }
    if (value == "bulkLiquid")
    {
        return HeadspaceTemperatureMode::BulkLiquid;
    }
    if (value == "external")
        return HeadspaceTemperatureMode::External;
    throw std::invalid_argument(
        "free_surface_headspace_temperature_model must be 'fixed', 'prescribed', 'bulkLiquid', or 'external'.");
}

[[nodiscard]] Dimension parse_gravity_axis(const std::string& value)
{
    if (value == "x")
    {
        return Dimension::X;
    }
    if (value == "y")
    {
        return Dimension::Y;
    }
    if (value == "z")
    {
        return Dimension::Z;
    }
    throw std::invalid_argument("free_surface_gravity_axis must be 'x', 'y', or 'z'.");
}

void read_vessel_options(const detail::DatabaseOptionReader& reader, FreeSurfaceOptions& options)
{
    options.vessel.mode = parse_vessel_mode(reader.value_or<std::string>("free_surface_vessel_model", "constantArea"));
    if (options.enabled &&
        (options.mode == FreeSurfaceMode::PlanarVolumeBudget || options.mode == FreeSurfaceMode::PlanarALE) &&
        options.vessel.mode == VesselVolumeMapMode::ConstantArea)
    {
        options.vessel.bottom_elevation = reader.required<real_t>("free_surface_bottom_elevation");
        options.vessel.top_elevation = reader.required<real_t>("free_surface_top_elevation");
        options.vessel.cross_section_area = reader.required<real_t>("free_surface_cross_section_area");
    }
    else
    {
        options.vessel.bottom_elevation =
            reader.value_or<real_t>("free_surface_bottom_elevation", options.vessel.bottom_elevation);
        options.vessel.top_elevation =
            reader.value_or<real_t>("free_surface_top_elevation", options.vessel.top_elevation);
        options.vessel.cross_section_area =
            reader.value_or<real_t>("free_surface_cross_section_area", options.vessel.cross_section_area);
    }
    options.vessel.height_table = reader.value_or<ArrReal>("free_surface_height_table", {});
    options.vessel.volume_table = reader.value_or<ArrReal>("free_surface_volume_table", {});
    options.vessel.total_internal_volume =
        reader.value_or<real_t>("free_surface_total_internal_volume", options.vessel.total_internal_volume);
}

void read_headspace_options(
    const detail::DatabaseOptionReader& reader, real_t total_internal_volume, HeadspaceOptions& headspace)
{
    headspace.mode = parse_headspace_mode(reader.value_or<std::string>("free_surface_headspace_model", "vented"));
    headspace.temperature_mode =
        parse_temperature_mode(reader.value_or<std::string>("free_surface_headspace_temperature_model", "fixed"));
    headspace.ambient_pressure = reader.value_or<real_t>("free_surface_ambient_pressure", headspace.ambient_pressure);
    headspace.initial_pressure = reader.value_or<real_t>("free_surface_initial_pressure", headspace.initial_pressure);
    headspace.initial_temperature =
        reader.value_or<real_t>("free_surface_initial_temperature", headspace.initial_temperature);
    headspace.gas_constant = reader.value_or<real_t>("free_surface_headspace_gas_constant", headspace.gas_constant);
    headspace.compressibility_factor =
        reader.value_or<real_t>("free_surface_headspace_compressibility_factor", headspace.compressibility_factor);
    headspace.prescribed_temperature_times = reader.value_or<ArrReal>("free_surface_headspace_temperature_times", {});
    headspace.prescribed_temperature_values = reader.value_or<ArrReal>("free_surface_headspace_temperature_values", {});
    headspace.total_internal_volume = total_internal_volume;

    const auto has_scalar_moles = reader.contains("free_surface_initial_headspace_moles");
    const auto has_species = reader.contains("free_surface_headspace_species");
    const auto has_species_moles = reader.contains("free_surface_initial_headspace_species_moles");
    if (has_scalar_moles && (has_species || has_species_moles))
    {
        throw std::invalid_argument("Configure either scalar or per-species initial headspace moles, not both.");
    }
    if (has_species != has_species_moles)
    {
        throw std::invalid_argument("free_surface_headspace_species and free_surface_initial_headspace_species_moles "
                                    "must be supplied together.");
    }
    if (has_scalar_moles)
    {
        headspace.initial_moles["gas"] = reader.required<real_t>("free_surface_initial_headspace_moles");
        headspace.infer_initial_moles = false;
    }
    else if (has_species)
    {
        const auto species = reader.required<ArrString>("free_surface_headspace_species");
        const auto moles = reader.required<ArrReal>("free_surface_initial_headspace_species_moles");
        if (species.size() != moles.size() || species.empty())
        {
            throw std::invalid_argument("Initial headspace species and mole arrays must have the same nonzero size.");
        }
        for (size_t index = 0; index < species.size(); ++index)
        {
            if (!headspace.initial_moles.emplace(species[index], moles[index]).second)
            {
                throw std::invalid_argument("Initial headspace species names must be unique.");
            }
        }
        headspace.infer_initial_moles = false;
    }
}

void read_coupling_options(const detail::DatabaseOptionReader& reader, FreeSurfaceCouplingOptions& coupling)
{
    coupling.maximum_correctors =
        reader.value_or<int>("free_surface_coupling_max_correctors", coupling.maximum_correctors);
    coupling.absolute_tolerance =
        reader.value_or<real_t>("free_surface_coupling_absolute_tolerance", coupling.absolute_tolerance);
    coupling.relative_tolerance =
        reader.value_or<real_t>("free_surface_coupling_relative_tolerance", coupling.relative_tolerance);
    coupling.relaxation = reader.value_or<real_t>("free_surface_coupling_relaxation", coupling.relaxation);
    coupling.minimum_absolute_pressure =
        reader.value_or<real_t>("free_surface_minimum_absolute_pressure", coupling.minimum_absolute_pressure);
    coupling.maximum_absolute_pressure =
        reader.value_or<real_t>("free_surface_maximum_absolute_pressure", coupling.maximum_absolute_pressure);
    coupling.volume_absolute_tolerance =
        reader.value_or<real_t>("free_surface_volume_closure_absolute_tolerance", coupling.volume_absolute_tolerance);
    coupling.volume_relative_tolerance =
        reader.value_or<real_t>("free_surface_volume_closure_relative_tolerance", coupling.volume_relative_tolerance);
    coupling.gas_absolute_tolerance =
        reader.value_or<real_t>("free_surface_gas_closure_absolute_tolerance", coupling.gas_absolute_tolerance);
    coupling.gas_relative_tolerance =
        reader.value_or<real_t>("free_surface_gas_closure_relative_tolerance", coupling.gas_relative_tolerance);
}

void read_ale_options(const detail::DatabaseOptionReader& reader, FreeSurfaceALEOptions& ale)
{
    ale.top_boundary = reader.value_or<std::string>("free_surface_ale_top_boundary", ale.top_boundary);
    if (reader.contains("free_surface_ale_deformation_start_elevation"))
    {
        ale.deformation_start_elevation = reader.required<real_t>("free_surface_ale_deformation_start_elevation");
    }
    if (reader.contains("free_surface_ale_maximum_level_change"))
    {
        ale.maximum_level_change = reader.required<real_t>("free_surface_ale_maximum_level_change");
    }
    ale.gcl_absolute_tolerance =
        reader.value_or<real_t>("free_surface_ale_gcl_absolute_tolerance", ale.gcl_absolute_tolerance);
    ale.gcl_relative_tolerance =
        reader.value_or<real_t>("free_surface_ale_gcl_relative_tolerance", ale.gcl_relative_tolerance);
    ale.maximum_correctors = reader.value_or<int>("free_surface_ale_maximum_correctors", ale.maximum_correctors);
    ale.level_tolerance_from_volume =
        reader.value_or<bool>("free_surface_ale_level_tolerance_from_volume", ale.level_tolerance_from_volume);
    ale.level_absolute_tolerance =
        reader.value_or<real_t>("free_surface_ale_level_absolute_tolerance", ale.level_absolute_tolerance);
    ale.level_relative_tolerance =
        reader.value_or<real_t>("free_surface_ale_level_relative_tolerance", ale.level_relative_tolerance);
    ale.relaxation = reader.value_or<real_t>("free_surface_ale_relaxation", ale.relaxation);
    ale.aitken = reader.value_or<bool>("free_surface_ale_aitken", ale.aitken);
    ale.initial_relaxation = reader.value_or<real_t>("free_surface_ale_initial_relaxation", ale.initial_relaxation);
    ale.minimum_relaxation = reader.value_or<real_t>("free_surface_ale_minimum_relaxation", ale.minimum_relaxation);
    ale.maximum_relaxation = reader.value_or<real_t>("free_surface_ale_maximum_relaxation", ale.maximum_relaxation);
    ale.quality_limits.maximum_growth_ratio =
        reader.value_or<real_t>("free_surface_ale_maximum_growth_ratio", *ale.quality_limits.maximum_growth_ratio);
    ale.quality_limits.maximum_non_orthogonality_degrees = reader.value_or<real_t>(
        "free_surface_ale_maximum_non_orthogonality_degrees", *ale.quality_limits.maximum_non_orthogonality_degrees);
    ale.quality_limits.maximum_skewness =
        reader.value_or<real_t>("free_surface_ale_maximum_skewness", *ale.quality_limits.maximum_skewness);
    ale.quality_limits.maximum_aspect_ratio =
        reader.value_or<real_t>("free_surface_ale_maximum_aspect_ratio", *ale.quality_limits.maximum_aspect_ratio);
}

void validate_ale_options(const FreeSurfaceALEOptions& ale, bool enabled)
{
    if (enabled && ale.top_boundary.empty())
    {
        throw std::invalid_argument("free_surface_ale_top_boundary must name the moving planar boundary.");
    }
    if (ale.deformation_start_elevation && !std::isfinite(*ale.deformation_start_elevation))
    {
        throw std::invalid_argument("free_surface_ale_deformation_start_elevation must be finite [m].");
    }
    if (ale.maximum_level_change && (!std::isfinite(*ale.maximum_level_change) || *ale.maximum_level_change <= 0.0))
    {
        throw std::invalid_argument("free_surface_ale_maximum_level_change must be finite and positive [m].");
    }
    if (!std::isfinite(ale.gcl_absolute_tolerance) || ale.gcl_absolute_tolerance < 0.0 ||
        !std::isfinite(ale.gcl_relative_tolerance) || ale.gcl_relative_tolerance < 0.0)
    {
        throw std::invalid_argument("Planar ALE GCL tolerances must be finite and non-negative.");
    }
    if (ale.maximum_correctors <= 0)
    {
        throw std::invalid_argument("free_surface_ale_maximum_correctors must be positive.");
    }
    if (!std::isfinite(ale.level_absolute_tolerance) || ale.level_absolute_tolerance < 0.0 ||
        !std::isfinite(ale.level_relative_tolerance) || ale.level_relative_tolerance < 0.0)
    {
        throw std::invalid_argument("Planar ALE level tolerances must be finite and non-negative.");
    }
    if (!std::isfinite(ale.relaxation) || ale.relaxation <= 0.0 || ale.relaxation > 1.0)
    {
        throw std::invalid_argument("free_surface_ale_relaxation must be in (0, 1].");
    }
    if (!std::isfinite(ale.minimum_relaxation) || !std::isfinite(ale.maximum_relaxation) ||
        !std::isfinite(ale.initial_relaxation) || ale.minimum_relaxation <= 0.0 || ale.maximum_relaxation > 1.0 ||
        ale.minimum_relaxation > ale.maximum_relaxation || ale.initial_relaxation <= 0.0 ||
        ale.initial_relaxation > 1.0 ||
        (ale.aitken &&
            (ale.initial_relaxation < ale.minimum_relaxation || ale.initial_relaxation > ale.maximum_relaxation ||
                ale.relaxation < ale.minimum_relaxation || ale.relaxation > ale.maximum_relaxation)))
    {
        throw std::invalid_argument("Planar ALE Aitken factors must be finite in (0, 1], with minimum <= maximum; "
                                    "enabled initial and fallback relaxation must lie within these bounds.");
    }
    static_cast<void>(MeshQualityGate(ale.quality_limits));
}

void validate_planar_ale_selection(const FreeSurfaceOptions& options)
{
    if (options.vessel.mode != VesselVolumeMapMode::ConstantArea)
    {
        throw std::invalid_argument("planarALE initially requires free_surface_vessel_model='constantArea'.");
    }
    if (options.range_policy != FreeSurfaceRangePolicy::Error)
    {
        throw std::invalid_argument("planarALE initially requires free_surface_overflow_policy='error'.");
    }
    if (options.liquid_mass.mode != LiquidVolumeMode::CellMassInventory)
    {
        throw std::invalid_argument(
            "planarALE initially requires free_surface_liquid_volume_model='cellMassInventory'.");
    }
}

void validate_liquid_mass_options(const LiquidMassInventoryOptions& liquid_mass)
{
    if (liquid_mass.mode != LiquidVolumeMode::GlobalConstantMass &&
        liquid_mass.mode != LiquidVolumeMode::CellMassInventory)
    {
        throw std::invalid_argument("free_surface_liquid_volume_model is invalid.");
    }
    if (liquid_mass.mode == LiquidVolumeMode::CellMassInventory &&
        liquid_mass.depletion_policy != FreeSurfaceRangePolicy::Error)
    {
        throw std::invalid_argument("free_surface_liquid_volume_model 'cellMassInventory' currently requires "
                                    "free_surface_overflow_policy='error'; local phase acceptance cannot be "
                                    "conservatively clamped after boiling has accepted vapor.");
    }
    if (liquid_mass.initial_liquid_mass &&
        (!std::isfinite(*liquid_mass.initial_liquid_mass) || *liquid_mass.initial_liquid_mass < 0.0))
    {
        throw std::invalid_argument("free_surface_initial_liquid_mass must be finite and non-negative [kg].");
    }
}

void validate_initial_fill(const FreeSurfaceOptions& options, const VesselVolumeMap& volume_map)
{
    if (options.initial_liquid_volume &&
        (!std::isfinite(*options.initial_liquid_volume) || *options.initial_liquid_volume < 0.0))
    {
        throw std::invalid_argument("free_surface_initial_liquid_volume must be finite and non-negative [m^3].");
    }
    if (options.initial_clear_level && !std::isfinite(*options.initial_clear_level))
    {
        throw std::invalid_argument("free_surface_initial_clear_level must be finite [m].");
    }
    if (!options.liquid_mass.initial_liquid_mass && !options.initial_liquid_volume && !options.initial_clear_level)
    {
        throw std::invalid_argument("Configure free_surface_initial_liquid_mass, free_surface_initial_liquid_volume, "
                                    "or free_surface_initial_clear_level; Milestone A does not assume a full vessel.");
    }
    if (options.initial_liquid_volume)
    {
        static_cast<void>(volume_map.evaluateLevelForVolume(*options.initial_liquid_volume));
    }
    if (options.initial_clear_level)
    {
        static_cast<void>(volume_map.evaluateVolumeBelow(*options.initial_clear_level));
    }
    if (options.initial_liquid_volume && options.initial_clear_level)
    {
        const auto volume_from_level = volume_map.volumeBelow(*options.initial_clear_level);
        const auto scale =
            std::max(1.0, std::max(std::abs(volume_from_level), std::abs(*options.initial_liquid_volume)));
        if (std::abs(volume_from_level - *options.initial_liquid_volume) > 1.0e-12 * scale)
        {
            throw std::invalid_argument(
                "Configured initial liquid volume and clear level are inconsistent with the vessel map.");
        }
    }
}

void validate_vessel_headspace_capacity(const FreeSurfaceOptions& options, const VesselVolumeMap& volume_map)
{
    const auto usable_volume = volume_map.totalUsableVolume();
    const auto total_internal_volume =
        std::isfinite(options.vessel.total_internal_volume) ? options.vessel.total_internal_volume : usable_volume;
    if (!finite_positive(total_internal_volume) || total_internal_volume < usable_volume)
    {
        throw std::invalid_argument("free_surface_total_internal_volume must be finite, positive, and no smaller than "
                                    "the mapped usable volume [m^3].");
    }

    auto headspace = options.headspace;
    if (std::isfinite(headspace.total_internal_volume))
    {
        const auto scale = std::max({1.0, std::abs(headspace.total_internal_volume), std::abs(total_internal_volume)});
        if (std::abs(headspace.total_internal_volume - total_internal_volume) >
            64.0 * std::numeric_limits<real_t>::epsilon() * scale)
        {
            throw std::invalid_argument("Headspace and vessel total internal volumes must agree when both are set.");
        }
    }
    headspace.total_internal_volume = total_internal_volume;
    validate_headspace_options(headspace);
}
} // namespace

FreeSurfaceOptions free_surface_options_from_database(const Database& database)
{
    const detail::DatabaseOptionReader reader(database, "Planar free-surface model");
    FreeSurfaceOptions options;
    options.enabled = reader.value_or<bool>("free_surface_enabled", options.enabled);
    options.mode = parse_free_surface_mode(reader.value_or<std::string>("free_surface_model", "fixed"));
    options.gravity_axis = parse_gravity_axis(reader.value_or<std::string>("free_surface_gravity_axis", "z"));
    options.validity_warning_relative_level_change = reader.value_or<real_t>(
        "free_surface_validity_warning_relative_level_change", options.validity_warning_relative_level_change);
    options.range_policy = parse_range_policy(reader.value_or<std::string>("free_surface_overflow_policy", "error"));
    if (reader.contains("free_surface_initial_liquid_volume"))
    {
        options.initial_liquid_volume = reader.required<real_t>("free_surface_initial_liquid_volume");
    }
    if (reader.contains("free_surface_initial_clear_level"))
    {
        options.initial_clear_level = reader.required<real_t>("free_surface_initial_clear_level");
    }

    read_vessel_options(reader, options);

    options.liquid_mass.mode = parse_liquid_volume_mode(
        reader.value_or<std::string>("free_surface_liquid_volume_model", "globalConstantMass"));
    options.liquid_mass.depletion_policy = options.range_policy;
    if (reader.contains("free_surface_initial_liquid_mass"))
    {
        options.liquid_mass.initial_liquid_mass = reader.required<real_t>("free_surface_initial_liquid_mass");
    }

    read_headspace_options(reader, options.vessel.total_internal_volume, options.headspace);
    read_coupling_options(reader, options.coupling);
    read_ale_options(reader, options.ale);

    validate_free_surface_options(options);
    return options;
}

void validate_free_surface_options(const FreeSurfaceOptions& options)
{
    validate_ale_options(options.ale, options.enabled && options.mode == FreeSurfaceMode::PlanarALE);
    if (!std::isfinite(options.validity_warning_relative_level_change) ||
        options.validity_warning_relative_level_change < 0.0)
    {
        throw std::invalid_argument("Free-surface validity warning threshold must be finite and non-negative.");
    }
    validate_coupling_options(options.coupling);
    if (!options.enabled)
    {
        return;
    }
    if (options.mode != FreeSurfaceMode::PlanarVolumeBudget && options.mode != FreeSurfaceMode::PlanarALE)
    {
        throw std::invalid_argument(
            "free_surface_enabled=true requires free_surface_model='planarVolumeBudget' or 'planarALE'.");
    }
    if (options.mode == FreeSurfaceMode::PlanarALE)
        validate_planar_ale_selection(options);
    validate_liquid_mass_options(options.liquid_mass);

    const auto volume_map = make_vessel_volume_map(options);
    validate_initial_fill(options, *volume_map);
    validate_vessel_headspace_capacity(options, *volume_map);
}
} // namespace SimpleFluid
