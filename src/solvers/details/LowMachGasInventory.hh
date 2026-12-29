/** @file LowMachGasInventory.hh
 * @brief Frozen common-temperature gas stock for local pressure prediction.
 */
#pragma once

#include "MoM/EqmomCapillaryThermodynamics.hh"
#include "utils/export_helper.hh"
#include <cstddef>
#include <limits>
#include <span>
#include <vector>

namespace SimpleFluid::Reacting::vented_detail
{
struct SIMPLEFLUID_SOLVERS_LOCAL GasInventory
{
    struct Node
    {
        double volume;  ///< Extensive volume, m³.
        double bulk;    ///< Isothermal bulk modulus, Pa.
        double laplace; ///< Internal pressure above carrier pressure, Pa.
    };
    struct Segment
    {
        double mass = 0., volume = 0.;
        std::vector<Node> nodes;
    };
    struct Response
    {
        double compression = 0., tangent = 0.;
        bool valid = false;
    };
    struct Specific
    {
        double volume = 0., derivative = 0.; ///< m³/kg and its signed derivative per Pa.
        bool valid = false;
    };

    double pressure = 0., minimum_pressure = 0., maximum_pressure = std::numeric_limits<double>::max();
    std::vector<Segment> segments;

    static GasInventory capture(const EqmomPopulationSchema& schema, const EqmomCapillaryFamilyState& state,
        const MixtureThermodynamics& gas, double pressure, double temperature, QbmmCapillaryBranchOptions branch = {},
        EqmomCapillaryDomainPolicy domain = {});

    void inherit_empty_temperature(const GasInventory& previous) noexcept;
    [[nodiscard]] Response evaluate(double dp) const noexcept;
    /** An empty segment requires the mass per receiving bubble. */
    [[nodiscard]] Specific specific(std::size_t segment, double dp, double fallback_mass = 0.) const noexcept;
    /** Integral of segment specific volume over the signed pressure increment. */
    [[nodiscard]] double integral(std::size_t segment, double dp, double fallback_mass = 0.) const noexcept;

private:
    double ideal_pv = 0., tension = 0., lower = 0., upper = 0.;
    [[nodiscard]] bool receiving_node(double mass, double dp, Node& node) const noexcept;
    [[nodiscard]] bool admissible(double dp) const noexcept;
};
} // namespace SimpleFluid::Reacting::vented_detail
