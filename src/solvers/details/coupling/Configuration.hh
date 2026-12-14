/**
 * @file Configuration.hh
 * @brief Rank agreement and checkpoint identity for the coupled solver.
 */
#pragma once

#include "utils/export_helper.hh"

#include <string>
#include <utility>
#include <vector>

namespace SimpleFluid
{
struct BoundaryConditionSet;
struct BoussinesqModelOptions;
struct FreeSurfaceOptions;
struct HeadspaceMetadata;
struct LinearSolverOptions;
struct MaterialFeedbackOptions;
struct ReactingGasOptions;
struct TimeStepperOptions;

namespace coupling_detail
{
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL std::string encode_headspace_metadata(const HeadspaceMetadata& metadata);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL std::string encode_free_surface_options(const FreeSurfaceOptions& options);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL std::string encode_planar_ale_runtime_options(const TimeStepperOptions& time,
    const LinearSolverOptions& linear, const LinearSolverOptions& pressure_linear,
    const LinearSolverOptions& momentum_linear, const BoussinesqModelOptions& model,
    const MaterialFeedbackOptions* feedback, const ReactingGasOptions* gas, const BoundaryConditionSet& boundaries,
    const std::vector<std::pair<std::string, bool>>& temperature_sources, bool mutable_mesh, bool physical_transport,
    bool turbulence_enabled, bool boiling_enabled, bool scalar_void_explicit, bool material_updater,
    bool dynamic_temperature_sources);
} // namespace coupling_detail
} // namespace SimpleFluid
