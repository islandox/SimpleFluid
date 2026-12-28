/** @file LowMachEqmomState.hh
 * @brief Private EQMOM cell, channel, thermodynamic and planar geometry adapters.
 */
#pragma once

#include "MoM/EqmomCapillaryThermodynamics.hh"
#include "solvers/LowMachMixtureSolver.hh"
#include "utils/CompensatedSum.hh"

#include <cfenv>
#include <cstdint>
#include <optional>
#include <span>

namespace SimpleFluid::Reacting
{
struct EqmomBetaReductionPolicy;
}

namespace SimpleFluid::Reacting::eqmom_transport_detail
{
using Flow = LowMachMixtureSolver;
using Mesh = Flow::Mesh;
using Face = Flow::Traits::scalar_face_type;
using Vector = Flow::Vector;
using LO = Flow::Pack::local_ordinal_type;
using MultiVector = Flow::Pack::multi_vector_type;
using Import = Flow::Pack::import_type;

struct SIMPLEFLUID_SOLVERS_LOCAL EqmomPlanarFaceGeometry
{
    Mesh::Vec3 owner_to_neighbor{}, owner_to_face{}, neighbor_to_face{}, area{};
};

struct SIMPLEFLUID_SOLVERS_LOCAL EqmomPlanarContext
{
    const FVM::ALEControlVolumeState& ale;
    std::span<const EqmomPlanarFaceGeometry> old_faces;
    /** Physical work origin of this step, in owned-cell order. */
    std::span<const double> accepted_material_volumes{};
    /** Certified upper cap in local face order, engaged on every rank in escape mode. */
    std::optional<std::span<const unsigned char>> escape_faces{};
    /** Preserve the absolute carrier operand when projecting supplied drift. */
    const Face* absolute_carrier = nullptr;
    bool split_carrier_material_volume = false;
    bool allow_cylindrical_azimuthal_periodicity = false;
    EqmomEscapePolicy escape_policy = EqmomEscapePolicy::CapillaryFree;
};

/** Affine control-volume and face metrics evaluated at one explicit transport stage. */
class SIMPLEFLUID_SOLVERS_LOCAL EqmomStageGeometry
{
public:
    EqmomStageGeometry(const Mesh& mesh, const EqmomPlanarContext* planar, double duration, double remaining);
    [[nodiscard]] bool moving() const noexcept { return d_planar != nullptr; }
    [[nodiscard]] bool escape(LO face) const noexcept;
    [[nodiscard]] EqmomEscapePolicy escape_policy() const noexcept
    {
        return d_planar ? d_planar->escape_policy : EqmomEscapePolicy::CapillaryFree;
    }
    [[nodiscard]] double volume(LO cell) const;
    [[nodiscard]] Mesh::Vec3 area(LO face) const;
    [[nodiscard]] Mesh::Vec3 displacement(LO face, LO cell) const;
    [[nodiscard]] Mesh::Vec3 face_offset(LO face, LO cell) const;
    [[nodiscard]] double face_distance(LO face, LO cell) const;

private:
    [[nodiscard]] double interpolate(double old_value, double new_value) const;
    [[nodiscard]] Mesh::Vec3 interpolate(const Mesh::Vec3& old_value, const Mesh::Vec3& new_value) const;

    const Mesh& d_mesh;
    const EqmomPlanarContext* d_planar;
    bool d_from_old;
    double d_fraction;
};

struct SIMPLEFLUID_SOLVERS_LOCAL EqmomExpandedLayout
{
    explicit EqmomExpandedLayout(const EqmomPopulationSchema& schema);

    std::size_t species_count, total_moment_width, internal_energy, total_channels, max_quadrature_points;
    std::vector<std::size_t> moment_offsets; ///< Relative to the first moment channel, includes terminal offset.

    [[nodiscard]] std::size_t moment(std::size_t segment, std::size_t order) const
    {
        return species_count + moment_offsets.at(segment) + order;
    }
};

struct SIMPLEFLUID_SOLVERS_LOCAL EqmomFamilyCellState
{
    std::vector<double> species_moles;
    double number = 0, internal_energy_J = 0;
    EqmomCompactShapeState shape;
    double advected_material_volume_m3 = 0; ///< Carried independently from current EOS volume.
    Vector velocity{};
    std::optional<Vector> drift_velocity;
    double temperature_seed_K = 0, carrier_pressure_pa = 0;
    double prescribed_surface_tension_N_per_m = 0; ///< Finite-rule geometry at the supplied carrier temperature.
};

struct SIMPLEFLUID_SOLVERS_LOCAL EqmomTransportFieldState
{
    std::shared_ptr<const EqmomPopulationSchema> schema;
    std::shared_ptr<const MixtureThermodynamics> gas;
    std::vector<EqmomFamilyCellState> cells; ///< Owned local-cell order.
    std::shared_ptr<const SurfaceTensionLaw> surface_tension;
    EqmomCapillaryDomainPolicy domain;
    QbmmCapillaryBranchOptions branch;
    bool native_pressure_receipts = false;
};

struct SIMPLEFLUID_SOLVERS_LOCAL EqmomTransportSample
{
    EqmomSecondaryPoint point;
    double radius_m = 0, volume_m3 = 0, internal_energy_J = 0, absolute_pressure_pa = 0; ///< Per bubble.
    double temperature_K = 0;
    double gas_volume_fraction = 0;
};

struct SIMPLEFLUID_SOLVERS_LOCAL EqmomRecoveredCell
{
    double temperature_K = 0, volume_m3 = 0, mass_kg = 0;
    std::vector<EqmomTransportSample> samples;
    double prescribed_eos_internal_energy_J = 0; ///< Initializes the passive energy channel.
};

struct SIMPLEFLUID_SOLVERS_LOCAL EqmomMassCertificate
{
    double native_kg, moment_kg, relative_error;
};

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EqmomMassCertificate certify_eqmom_mass(const EqmomPopulationSchema& schema,
    std::span<const double> species, std::span<const double> moments, std::optional<double> physical_kg = {},
    double tolerance = 4096 * std::numeric_limits<double>::epsilon());

[[nodiscard]] inline EqmomMassCertificate certify_eqmom_channels(const EqmomPopulationSchema& schema,
    const EqmomExpandedLayout& layout, std::span<const double> channels, std::optional<double> physical_kg = {},
    double tolerance = 4096 * std::numeric_limits<double>::epsilon())
{
    return certify_eqmom_mass(schema, channels.first(layout.species_count),
        channels.subspan(layout.species_count, layout.total_moment_width), physical_kg, tolerance);
}

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL std::vector<double> expand_eqmom_cell(
    const EqmomTransportFieldState& fields, const EqmomFamilyCellState& cell);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EqmomFamilyCellState commit_eqmom_cell(const EqmomTransportFieldState& fields,
    const EqmomFamilyCellState& reference, std::span<const double> expanded, double work_volume,
    const EqmomBetaReductionPolicy* beta_reduction = nullptr,
    std::span<detail::CompensatedSum<double>> reduction_changes = {}, double* recovered_volume_m3 = nullptr);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL EqmomRecoveredCell recover_eqmom_cell(
    const EqmomTransportFieldState& fields, const EqmomFamilyCellState& cell);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL double eqmom_gas_volume_fraction(double eos_volume, double bulk_volume);

/** Certified owned-cell rows of extensive channels, including the work-volume origin. */
class SIMPLEFLUID_SOLVERS_LOCAL EqmomBudgetSnapshot
{
public:
    void capture(const EqmomTransportFieldState& fields, std::span<const double> accepted_material_volumes = {});
    [[nodiscard]] std::size_t num_cells() const noexcept { return d_num_cells; }
    [[nodiscard]] std::size_t width() const noexcept { return d_width; }
    [[nodiscard]] std::uint64_t schema_fingerprint() const noexcept { return d_schema_fingerprint; }
    [[nodiscard]] std::span<const double> cell(std::size_t c) const
    {
        return std::span<const double>(d_channels).subspan(c * d_width, d_width);
    }

private:
    std::size_t d_num_cells = 0, d_width = 0;
    std::uint64_t d_schema_fingerprint = 0;
    std::vector<double> d_channels;
};

// Rows belong to the represented compact stock. Reuse them only at the
// rounding mode used for the callback-free unpack and inversion.
struct SIMPLEFLUID_SOLVERS_LOCAL EqmomStockRows
{
    EqmomBudgetSnapshot stocks;
    int rounding = -1;

    [[nodiscard]] bool usable_at(int mode) const noexcept { return mode >= 0 && mode == rounding; }

    void capture(const EqmomTransportFieldState& fields, std::span<const double> work_origin = {})
    {
        stocks.capture(fields, work_origin);
        rounding = std::fegetround();
    }

    void refresh(const EqmomTransportFieldState& fields, std::span<const double> work_origin = {})
    {
        if (!usable_at(std::fegetround()))
            capture(fields, work_origin);
    }
};

[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL int checked_eqmom_count(std::size_t size);
SIMPLEFLUID_SOLVERS_LOCAL void sum_eqmom_budget(
    const Teuchos::Comm<int>& comm, std::span<const double> local, std::span<double> global);
SIMPLEFLUID_SOLVERS_LOCAL void validate_eqmom_transport(const Mesh& mesh, const Face& carrier,
    const EqmomTransportFieldState& fields, double duration_s, const EqmomPlanarContext* planar = nullptr,
    bool allow_surface_escape = false, EqmomBudgetSnapshot* initial_budget = nullptr);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL std::vector<EqmomPlanarFaceGeometry> capture_eqmom_planar_faces(
    const Mesh& mesh);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL Mesh::Vec3 eqmom_planar_face_offset(const Mesh& mesh, LO face, LO cell);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL double eqmom_normal_drift(const Mesh::Vec3& area, const Vector& drift);
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL double eqmom_family_face_rate(const Face& carrier, LO face,
    const EqmomPlanarContext* planar, const Mesh::Vec3& area, const Vector& owner, const Vector& neighbor,
    double owner_distance, double neighbor_distance);

/** Escaped packets contain expanded channels followed by the transported material volume.
 * Signed reduction changes account for certified shape changes in the expanded channels.
 */
SIMPLEFLUID_SOLVERS_LOCAL void check_eqmom_budget(const Mesh& mesh, const EqmomBudgetSnapshot& before,
    const EqmomBudgetSnapshot& after, std::span<const std::vector<double>> escaped,
    std::span<const detail::CompensatedSum<double>> reduction_changes);
/** Given an agreed interval and global limit, return the common duration and residual interval. */
[[nodiscard]] SIMPLEFLUID_SOLVERS_LOCAL std::array<double, 2> select_eqmom_substep(
    const Teuchos::Comm<int>& comm, double remaining, double limit);
} // namespace SimpleFluid::Reacting::eqmom_transport_detail
