/** @file SurfaceTensionLaw.hh
 * @brief Supplied temperature-dependent surface tension and restart identity.
 */
#pragma once

#include "utils/export_helper.hh"

#include <cstdint>
#include <functional>
#include <string>

namespace SimpleFluid::Reacting
{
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
} // namespace SimpleFluid::Reacting
