/** @file PressureConditionedThermalReplay.hh
 * @brief Private state and kernels for pressure-conditioned thermal replay.
 */
#pragma once

#include "MoM/QbmmCapillaryThermodynamics.hh"
#include "equations/details/PressureConditionedThermalResolution.hh"
#include "materials/details/ThermalArithmetic.hh"

#include <array>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace SimpleFluid::Reacting::conditioned_thermal_detail
{
using Acc = thermal_arithmetic::Sum;

SIMPLEFLUID_SOLVERS_LOCAL double narrow(double value);
SIMPLEFLUID_SOLVERS_LOCAL double narrow_bound(double value);
SIMPLEFLUID_SOLVERS_LOCAL void endpoint_matches(double applied, double raw);
SIMPLEFLUID_SOLVERS_LOCAL const FrozenCapillaryFamily* capillary_family(const FrozenInterphasePlan& plan, size_t phase);
SIMPLEFLUID_SOLVERS_LOCAL void validate_capillary_layout(
    const FrozenInterphasePlan& plan, std::span<const PhaseThermalState> phases);
SIMPLEFLUID_SOLVERS_LOCAL void validate_tail_layout(const FrozenInterphasePlan& plan);
SIMPLEFLUID_SOLVERS_LOCAL const ConfiguredInterphaseStage* paired_substep_stage(const FrozenInterphasePlan& plan);

struct PreparedStock
{
    std::vector<double> x;
    Acc mass;
};

struct Point
{
    Acc H, V;
    double Ht = 0., Hp = 0., Vt = 0., Vp = 0., U = 0., caloric = 0., viscosity = 0.;
};

struct SIMPLEFLUID_SOLVERS_LOCAL CapillaryAnchor
{
    const FrozenCapillaryFamily* binding = nullptr;
    double count = 0, molar_mass = 0;
    QbmmShapeState shape;
    std::vector<double> fractions;
    QbmmQuadrature atoms;
    std::array<QbmmCapillaryBranchOptions, 2> seeds;

    explicit CapillaryAnchor(const FrozenCapillaryFamily* family);
    void prepare(std::span<const double> moles);
};

struct CapillarySample
{
    std::array<QbmmCapillaryNodeState, 2> nodes;
};

SIMPLEFLUID_SOLVERS_LOCAL QbmmCapillaryNodeState capillary_node(const CapillaryAnchor& anchor,
    const MixtureThermodynamics& eos, const QbmmAtom& atom, double temperature, double pressure,
    QbmmCapillaryBranchOptions seed = {});

struct MaterialPackets
{
    std::span<const std::vector<double>> paired_amounts;
    std::span<const FrozenMaterialSourceTail::ReservoirExchange> reservoirs;
};

SIMPLEFLUID_SOLVERS_LOCAL MaterialPackets material_packets(const FrozenMaterialSourceTail& tail);
SIMPLEFLUID_SOLVERS_LOCAL MaterialPackets material_packets(const FrozenMaterialSourceTail::Substep& step);

/** Persistent predecessor stock for every configured material stage. Rounded
 * phase/EOS views never seed a later donor reservation.
 */
class SIMPLEFLUID_SOLVERS_LOCAL ThermalMaterialStocks
{
public:
    ThermalMaterialStocks(const SpeciesCatalog& schema, const FrozenInterphasePlan& plan);
    std::vector<std::vector<double>> project() const;
    std::vector<std::vector<double>> apply(
        const ConfiguredInterphaseStage* stage, std::span<const double> events, std::optional<MaterialPackets> packets);

private:
    static void add(Acc& stock, double value);

    const SpeciesCatalog& catalog;
    std::vector<std::vector<Acc>> amounts;
};

/** State owned by one pressure trial. Raw stocks and energy channels persist
 * across stages. Caloric scratch and receipts are indexed in physical phase order.
 */
class SIMPLEFLUID_SOLVERS_LOCAL ThermalReplay
{
public:
    ThermalReplay(const FrozenInterphasePlan& plan, std::span<const PhaseThermalState> final_templates,
        std::span<const double> advected_energy, std::span<const double> advected_volumes, double pressure,
        PhaseThermalMode mode, ThermalEvaluationControls controls, std::span<double> temperature_resolution,
        std::span<const EqmomEquilibriumPhaseClosure> frozen_phases);

    PressureConditionedThermalEvaluation evaluate();

private:
    class CaloricInversion;
    class MaterialStage;

    void prepare_predecessor_energy();
    bool frozen(size_t phase) const;
    bool capillary_phase(size_t phase) const;
    std::pair<double, double> temperature_bounds(size_t phase) const;
    Point sample_phase(size_t phase, double temperature, CapillarySample& sample);
    void clear_empty_phase(size_t phase);
    std::pair<double, double> prepare_anchor();
    double invert(size_t selected, double lower, double upper);
    void recover_phase_energies(double common_temperature);
    void record_anchor();
    void recover();

    void replay_stages();
    Point heat_boundary(size_t phase, double temperature, CapillarySample& scratch);
    void apply_heat(const ConfiguredInterphaseStage& stage, std::span<const double> amounts);
    void apply_material(size_t stage_index, const ConfiguredInterphaseStage* stage, std::span<const double> amounts,
        std::optional<MaterialPackets> packets, std::optional<size_t> substep);
    void add_reservoir_energy(std::span<const FrozenMaterialSourceTail::ReservoirExchange> reservoirs);
    void project_final_moles();
    void audit_products();
    void certify();

    const FrozenInterphasePlan& plan;
    const std::span<const PhaseThermalState> final_templates;
    const std::span<const double> advected_energy, advected_volumes;
    const double pressure;
    const PhaseThermalMode mode;
    const ThermalEvaluationControls controls;
    const std::span<double> temperature_resolution;
    const std::span<const EqmomEquilibriumPhaseClosure> frozen_phases;
    const size_t np;
    const SpeciesCatalog& catalog;

    PressureConditionedThermalEvaluation result;
    std::vector<Acc> sources, targets, material, heat, equilibrium, empty_roundoff, target_derivative;
    std::vector<double> last_caloric, temperature_derivative;
    ThermalMaterialStocks stocks;
    std::vector<std::vector<double>> moles;
    std::vector<CapillaryAnchor> capillary;
    bool capillary_enabled = false;
    std::vector<PreparedStock> prepared;
    std::vector<Point> points;
    std::vector<std::array<Point, 3>> trial_points;
    std::vector<CapillarySample> capillary_points;
    std::vector<std::array<CapillarySample, 3>> trial_capillary;
    std::vector<int> occupied;
    std::vector<bool> external_depletion;

    struct ProductAudit
    {
        size_t phase, atom, species;
        std::optional<size_t> receipt;
        const QbmmAtom* product; ///< A frozen event product before endpoint compression.
    };
    std::vector<ProductAudit> products;
    size_t next_capillary_step = 0;
    std::vector<Acc> capillary_redistribution;
};
} // namespace SimpleFluid::Reacting::conditioned_thermal_detail
